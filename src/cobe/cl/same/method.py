"""SAME as a CL method: training one task at a time, the saved state, and inference with the task prior."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from cobe.cl.base import CLMethod, TaskSchedule
from cobe.cl.same.config import BENCHMARK_TASKS, SAMEConfig
from cobe.cl.same.layers import COUNTERS, TARGETS, SameLinear
from cobe.cl.same.prototypes import Prototypes, write_mix
from cobe.cl.same.state import EVENTS_PREFIX, SameSnapshot, apply_snapshot, read_snapshot, snapshot, write_snapshot
from cobe.data.rows import Row
from cobe.models.base import MLLM, Encoding
from cobe.registry import cl_method
from cobe.train import distributed
from cobe.train.checkpointing import enable_gradient_checkpointing, get_use_cache, set_use_cache
from cobe.train.data import RowDataset, TrainItem, batch_loader, read_image, rows_digest
from cobe.train.events import EventLog, LossWindow, attempt_id
from cobe.train.loss import batch_to_device, gradient_norm, supervised_cross_entropy, update_or_skip
from cobe.train.precision import cast_floating_buffers, enable_tf32, model_dtype
from cobe.train.resume import Resume, rng_state, set_rng_state
from cobe.train.sampler import modality_lengths, rank_batches
from cobe.train.schedule import cosine_lr, warmup_steps

logger = logging.getLogger(__name__)


def probe_checks(
    counts: Mapping[str, Mapping[str, int]], steps: int, task: int, expert_num: int, start_step: int = 10
) -> tuple[dict[str, int], dict[str, dict[str, tuple[int, int]]]]:
    """The hooks' and statistics' counts every layer must show after ``steps`` training forwards / backwards."""
    want = {
        "router_hook": steps,
        "router_projected": max(0, steps - (start_step - 1)),
        "covariance_refresh": 1 + (steps - 1) // 20,
        "curvature_scaled": steps * expert_num if task >= 1 else 0,
    }
    bad: dict[str, dict[str, tuple[int, int]]] = {}
    for name, seen in counts.items():
        diff = {k: (seen[k], v) for k, v in want.items() if seen[k] != v}
        if diff:
            bad[name] = diff
    return want, bad


def task_steps(rows: int, per_device_batch: int, world: int, epochs: float, max_steps: int | None = None) -> int:
    """Optimizer steps of a task: ``ceil(ceil(rows / (batch x world)) x epochs)`` (fractional epochs allowed)."""
    steps_per_epoch = math.ceil(rows / (per_device_batch * world))
    return max_steps or max(1, math.ceil(steps_per_epoch * epochs))


def _weights_sha(weights: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(weights):
        h.update(key.encode())
        h.update(weights[key].view(torch.uint8).numpy().tobytes() if weights[key].numel() else b"")
    return h.hexdigest()[:16]


@cl_method("same")
class SAME(CLMethod):
    """SAME (Stabilized Mixture-of-Experts, arXiv 2602.01990) on an MLLM's FFN projections."""

    Config = SAMEConfig

    def __init__(self, config: SAMEConfig, model: MLLM, schedule: TaskSchedule) -> None:
        super().__init__(config, model, schedule)
        self.cfg = config
        self.layers: dict[str, SameLinear] = {}
        self._slots: dict[str, tuple[nn.Module, str]] = {}
        self.prototypes: Prototypes | None = None
        self.state: SameSnapshot | None = None
        self._clip: dict[str, Any] | None = None
        self._step_rows: Sequence[Row] = ()
        self.last_counts: dict[str, dict[str, int]] = {}
        expected = BENCHMARK_TASKS[config.preset]
        if schedule.num_tasks != expected:
            logger.warning(
                "SAME preset %r was made for %d tasks; this sequence has %d (one expert per task)",
                config.preset,
                expected,
                schedule.num_tasks,
            )

    @property
    def expert_num(self) -> int:
        """One expert per task of the whole sequence (the authors' ``expert_num=self.task_num``)."""
        return self.schedule.num_tasks

    @property
    def same_dict(self) -> dict[str, Any]:
        """The adapter's shape and hyper-parameters as ``same_config.json`` stores them."""
        return self.cfg.same_dict(self.expert_num)

    def _detach(self) -> None:
        for name, m in self.layers.items():
            parent, attr = self._slots[name]
            setattr(parent, attr, m.base)
        self.layers, self._slots = {}, {}

    def _attach(self, cur_task: int) -> None:
        """Wrap every decoder block's ``mlp.gate_proj / up_proj / down_proj``; freeze everything else."""
        self._detach()
        r, alpha = self.cfg.rank_alpha()
        for p in self.model.model.parameters():
            p.requires_grad = False
        for handle in self.model.decoder_layers():
            mlp = getattr(handle.module, "mlp", None)
            if mlp is None:
                msg = f"decoder block {handle.index} has no mlp"
                raise ValueError(msg)
            for target in TARGETS:
                base = getattr(mlp, target, None)
                if isinstance(base, SameLinear):
                    base = base.base
                if not isinstance(base, nn.Linear):
                    msg = f"layer {handle.index} mlp.{target} is {type(base).__name__}, not nn.Linear"
                    raise TypeError(msg)
                m = SameLinear(
                    base,
                    handle.index,
                    r=r,
                    alpha=alpha,
                    expert_num=self.expert_num,
                    cur_task=cur_task,
                    tau_score=self.cfg.tau_score,
                    curvature_mu=self.cfg.curvature_mu,
                    window_size=self.cfg.window_size,
                    max_components=self.cfg.max_components,
                    cumulative_energy_ratio=self.cfg.cumulative_energy_ratio,
                )
                setattr(mlp, target, m)
                key = f"layers.{handle.index}.mlp.{target}"
                self.layers[key] = m
                self._slots[key] = (mlp, target)
        for m in self.layers.values():
            for p in m.trainable():
                p.requires_grad = True

    def _new_prototypes(self) -> Prototypes:
        protos = Prototypes(self.expert_num, self.model.device, self.cfg.clip_feature_dim, seed=self.cfg.seed)
        if self._clip is not None:
            protos.clip = self._clip
        return protos

    def _ensure_clip(self, prototypes: Prototypes) -> None:
        if self._clip is None:
            prototypes.load_clip(self.cfg.clip_checkpoint, dtype=self.cfg.torch_clip_dtype)
            self._clip = prototypes.clip
            assert self._clip is not None
            width = int(self._clip["vision"].config.projection_dim)
            if width != self.cfg.clip_feature_dim:
                msg = f"CLIP gives {width}-wide features; clip_feature_dim is {self.cfg.clip_feature_dim}"
                raise ValueError(msg)
        prototypes.clip = self._clip

    def set_clip(self, vision: Any, text: Any, processor: Any, tokenizer: Any) -> None:
        """Use already-loaded CLIP towers instead of loading ``clip_checkpoint`` (shared towers, tests)."""
        self._clip = {"vision": vision.eval(), "text": text.eval(), "processor": processor, "tokenizer": tokenizer}
        if self.prototypes is not None:
            self.prototypes.clip = self._clip

    def _install(self, snap: SameSnapshot) -> None:
        self._attach(snap.task)
        self.prototypes = self._new_prototypes()
        apply_snapshot(self.layers, self.prototypes, snap)
        for p in self.model.model.parameters():
            p.requires_grad = False

    def setup(self) -> None:
        """Attach fresh SAME layers (``cur_task`` 0) and fresh prototypes; no previous state."""
        torch.manual_seed(self.cfg.seed)
        self._attach(0)
        self.prototypes = self._new_prototypes()
        self.state = None

    def load_state(self, path: Path) -> None:
        """Load a task directory and install it for inference / the next task."""
        snap = read_snapshot(path)
        self._check_compatible(snap)
        self.state = snap
        self._install(snap)
        logger.info("SAME state of task %d loaded from %s (%d layers)", snap.task, path, len(self.layers))

    def _check_compatible(self, snap: SameSnapshot) -> None:
        mine = self.same_dict
        diff = {k: (snap.same.get(k), v) for k, v in mine.items() if k != "dropout" and snap.same.get(k) != v}
        if diff:
            msg = f"SAME state has another configuration ({{key: (saved, ours)}}: {diff})"
            raise ValueError(msg)
        saved_model = str(snap.info.get("model", ""))
        own = Path(self.model.config.checkpoint.rstrip("/")).name
        if saved_model and Path(saved_model.rstrip("/")).name.split(":")[-1] != own:
            logger.warning("SAME state was trained on %s, loading onto %s", saved_model, own)

    def save_state(self, path: Path) -> None:
        """Write the state after the last learned (or loaded) task as a task directory (rank 0 only)."""
        if self.state is None:
            msg = "SAME: nothing to save (no task learned or loaded yet)"
            raise RuntimeError(msg)
        if distributed.rank() != 0:
            return
        write_snapshot(path, self.state)

    def sync_state(self) -> None:
        """Make every rank continue from rank 0's end-of-task state (broadcast of the snapshot)."""
        if self.state is not None:
            self.state = distributed.broadcast_object(self.state)

    @property
    def generation_batch_size(self) -> int | None:
        """One row per generation call (the routing averages over the call's tokens; the prior is the row's)."""
        return 1

    @contextlib.contextmanager
    def inference(self, task_index: int | None) -> Iterator[None]:
        """The model answers as the current state; each ``generate`` call first writes its row's task prior."""
        del task_index
        if not self.layers or self.prototypes is None:
            msg = "SAME: no state attached (call setup or load_state first)"
            raise RuntimeError(msg)
        if self.state is None:
            logger.info("SAME: no task learned yet; the base model answers")
            for m in self.layers.values():
                m.active = False
            try:
                yield
            finally:
                for m in self.layers.values():
                    m.active = True
            return
        self._ensure_clip(self.prototypes)
        self.model.model.eval()
        for m in self.layers.values():
            m.router = None

        def hook(rows: Sequence[Row], batch: Encoding) -> None:
            del batch
            if len(rows) != 1:
                msg = f"SAME answers one row per generation call (got {len(rows)})"
                raise ValueError(msg)
            self.prepare(rows[0])

        remove = self.model.add_generate_hook(hook)
        try:
            yield
        finally:
            remove()

    @torch.no_grad()
    def prepare(self, row: Row) -> torch.Tensor:
        """Compute ``row``'s task prior and write it into every SAME layer (PRISM's ``pre_generate_hook``)."""
        if self.prototypes is None:
            msg = "SAME: no prototypes"
            raise RuntimeError(msg)
        self._ensure_clip(self.prototypes)
        image = read_image(str(row.image)) if row.image is not None else None
        img_feat, txt_feat = self.prototypes.features([image], [row.question.strip()])
        mix = self.prototypes.mixture(img_feat, txt_feat)
        write_mix(self.layers.values(), mix)
        return mix

    def learn_task(self, task_index: int, rows: Sequence[Row], out_dir: Path) -> None:
        """Train task ``task_index`` on ``rows`` from the previous task's state (every rank under torchrun)."""
        cfg = self.cfg
        if not rows:
            msg = f"SAME task {task_index}: no training rows"
            raise ValueError(msg)
        previous = self.state
        fresh = previous is None and self.fresh_start_task == task_index - 1
        if task_index > 0 and not fresh and (previous is None or previous.task != task_index - 1):
            have = None if previous is None else previous.task
            msg = f"SAME task {task_index} continues from task {task_index - 1}'s state; the current state is {have}"
            raise ValueError(msg)
        if task_index == 0 and previous is not None:
            msg = "SAME task 0 starts from a fresh state (call setup)"
            raise ValueError(msg)
        distributed.init_from_env()
        world, rank_id = distributed.world_size(), distributed.rank()
        device = self.model.device
        net = self.model.model
        if cfg.tf32:
            enable_tf32()
        float_dtype = model_dtype(net)
        use_cache = get_use_cache(net)
        if cfg.gradient_checkpointing:
            enable_gradient_checkpointing(net)

        prototypes = self._new_prototypes()
        self._ensure_clip(prototypes)
        torch.manual_seed(cfg.seed)
        self._attach(task_index)
        prototypes = self._new_prototypes()
        if previous is not None:
            apply_snapshot(self.layers, prototypes, previous)
        for m in self.layers.values():
            cast_floating_buffers(m, cfg.torch_buffer_dtype)
        prototypes.to(cfg.torch_buffer_dtype)
        self.prototypes = prototypes
        params = [q for m in self.layers.values() for q in m.trainable()]
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

        plan = (
            self.training_plan if self.training_plan is not None and self.training_plan.applies_to(task_index) else None
        )
        passes = plan.passes_for(task_index) if plan is not None else None
        epochs = cfg.epochs if passes is None else float(passes)
        pdb = cfg.batch_for(task_index)
        dataset = RowDataset(self.model, rows, with_images=True)
        self._step_rows = dataset.rows
        total = task_steps(len(dataset), pdb, world, epochs, cfg.max_steps)
        warmup = warmup_steps(total, cfg.warmup_ratio)
        if world != 2 and rank_id == 0:
            logger.warning("SAME's recipe runs on 2 GPUs; this run has %d (global batch %d)", world, pdb * world)
        if rank_id == 0:
            logger.info(
                "task %d: %d SAME layers (%s parameters), %d rows, per-device batch %d x %d ranks (global %d, one "
                "forward), %d steps (warm-up %d), lr %s, clip %s; previous %s; SAME %s",
                task_index,
                len(self.layers),
                f"{sum(q.numel() for q in params):,}",
                len(dataset),
                pdb,
                world,
                pdb * world,
                total,
                warmup,
                cfg.lr,
                "off" if cfg.max_grad_norm <= 0 else cfg.max_grad_norm,
                "none" if previous is None else f"task {previous.task}",
                self.same_dict,
            )
        events = EventLog(out_dir / f"{EVENTS_PREFIX}_{attempt_id()}.jsonl", enabled=rank_id == 0)
        generator = torch.Generator().manual_seed(cfg.seed)
        lengths = modality_lengths(rows)
        stamp = {
            "trainer": "same",
            "rows_sha": rows_digest(rows),
            "rows": len(dataset),
            "model": self.model.name,
            "task": task_index,
            "same": self.same_dict,
            "config": cfg.model_dump(mode="json"),
            "per_device_batch": pdb,
            "world_size": world,
            "epochs": epochs,
            "steps": total,
            "previous_weights_sha": _weights_sha(previous.weights) if previous is not None else None,
        }
        resume = Resume(out_dir, stamp, device)

        def epoch_loader(skip: int = 0) -> Iterator[list[TrainItem]]:
            local = rank_batches(lengths, pdb, world, rank_id, generator)
            return batch_loader(dataset, local[skip:], cfg.num_workers)

        net.train()
        started, step, epoch, seen, peak = time.time(), 0, 0, 0, 0.0
        window = LossWindow()
        skipped: list[int] = []
        saved = resume.load()
        if saved is not None:
            self._resume_restore(saved, prototypes, optimizer)
            step, epoch, seen, peak = int(saved["step"]), int(saved["epoch"]), int(saved["seen"]), float(saved["peak"])
            window, skipped = LossWindow(list(saved["window"])), list(saved["skipped"])
            started = time.time() - float(saved["elapsed"])
            for _ in range(epoch):
                rank_batches(lengths, pdb, world, rank_id, generator)
        batches = epoch_loader(seen)
        if saved is not None:
            set_rng_state(saved["rng"], device)
            resume.continuing(step, total)
        while step < total and (cfg.stop_after is None or step < cfg.stop_after):
            try:
                items = next(batches)
            except StopIteration:
                epoch += 1
                seen = 0
                batches = epoch_loader()
                items = next(batches)
            seen += 1
            for g in optimizer.param_groups:
                g["lr"] = cfg.lr * cosine_lr(step - len(skipped), total, warmup)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            st = self._train_step(items, prototypes, task_index, device, float_dtype)
            distributed.all_reduce_gradients(params)
            norm = gradient_norm(params, cfg.max_grad_norm)
            if not torch.isfinite(norm) and rank_id == 0:
                logger.warning("step %d: non-finite gradients in %s", step + 1, self._nonfinite_where())
            if not update_or_skip(optimizer, norm, step + 1, skipped, cfg.max_skipped):
                if rank_id == 0:
                    logger.warning(
                        "step %d: non-finite gradient norm (%s), update skipped as DeepSpeed's ZeRO-2 does (%d so far)",
                        step + 1,
                        float(norm),
                        len(skipped),
                    )
                events.write(step=step + 1, skipped=True)
            optimizer.zero_grad(set_to_none=True)
            step += 1
            step_peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            peak = max(peak, step_peak)
            window.append(st["loss"])
            if step % cfg.log_every == 0 or step == total:
                masked = sum(int((m.expert_masks == 0).sum()) for m in self.layers.values())
                mean = window.mean()
                if rank_id == 0:
                    m0 = next(iter(self.layers.values()))
                    routing = [] if m0.last_routing is None else [round(float(v), 3) for v in m0.last_routing.tolist()]
                    logger.info(
                        "step %d/%d epoch %d loss %.4f grad-norm %.3f lr %.2e rows %d tokens %d peak %.1f GiB masked "
                        "experts %d/%d layer0 routing %s %.1f min",
                        step,
                        total,
                        epoch,
                        mean,
                        float(norm),
                        float(optimizer.param_groups[0]["lr"]),
                        st["rows"],
                        st["tokens"],
                        step_peak,
                        masked,
                        len(self.layers) * self.expert_num,
                        routing,
                        (time.time() - started) / 60,
                    )
                events.write(step=step, loss=mean, grad_norm=float(norm), masked_experts=masked, peak_gib=step_peak)
                window.reset()
            todo = resume.due(step, total)
            if todo:
                payload = self._resume_payload(prototypes, optimizer)
                payload.update(
                    epoch=epoch,
                    seen=seen,
                    window=window.values,
                    skipped=skipped,
                    peak=peak,
                    elapsed=time.time() - started,
                    rng=rng_state(device),
                )
                resume.save(step, total, payload)
                if todo == 2:
                    resume.stop(step, total)

        peak = distributed.max_over_ranks(peak, device)
        counts = {k: sum(m.counts[k] for m in self.layers.values()) for k in COUNTERS}
        if rank_id == 0:
            logger.info(
                "hooks and statistics over %d layers: %s; peak %.1f GiB (max over ranks)",
                len(self.layers),
                counts,
                peak,
            )
        info = {
            "method": f"SAME ({cfg.preset})",
            "model": self.model.name,
            "rows": len(dataset),
            "previous": None if previous is None else previous.task,
            "epochs": epochs,
            "steps": total,
            "warmup_steps": warmup,
            "per_device_batch": pdb,
            "global_batch": pdb * world,
            "lr": cfg.lr,
            "max_grad_norm": cfg.max_grad_norm,
            "seed": cfg.seed,
            "clip": cfg.clip_checkpoint,
            "skipped_updates": skipped,
            "seconds": round(time.time() - started, 1),
            "peak_gib": round(peak, 1),
            "hook_counts": counts,
            "stamp": stamp,
        }
        self.state = snapshot(
            self.layers, prototypes, task_index, self.same_dict, weights_dtype=cfg.torch_weights_dtype, info=info
        )
        self.last_counts = {name: dict(m.counts) for name, m in self.layers.items()}
        self.sync_state()
        assert self.state is not None
        self._install(self.state)
        resume.finish()
        distributed.barrier()
        net.eval()
        set_use_cache(net, use_cache)

    def _train_step(
        self, items: list[TrainItem], prototypes: Prototypes, task: int, device: torch.device, float_dtype: torch.dtype
    ) -> dict[str, Any]:
        """One per-device batch in one forward (no accumulation)."""
        batch = self.model.collate([it.encoding for it in items])
        img_feat, txt_feat = prototypes.features([it.image for it in items], [it.question for it in items], "zeros")
        prototypes.update(img_feat, txt_feat, task)
        inputs = batch_to_device(batch, device, float_dtype)
        labels = batch["labels"].to(device)
        loss, n_tokens = supervised_cross_entropy(self.model.model, inputs, labels)
        torch.autograd.backward(loss)
        return {"loss": float(loss.detach()), "tokens": n_tokens, "rows": len(items)}

    def _nonfinite_where(self, show: int = 6) -> str:
        bad = []
        for name, m in self.layers.items():
            parts = [f"A{j}" for j in range(len(m.lora_A))] + [f"B{j}" for j in range(len(m.lora_B))] + ["router"]
            hit = [
                part
                for part, q in zip(parts, m.trainable(), strict=True)
                if q.grad is not None and not torch.isfinite(q.grad).all()
            ]
            if hit:
                bad.append(f"{name} {'/'.join(hit)}")
        return f"{len(bad)} layers: " + "; ".join(bad[:show]) + (" ..." if len(bad) > show else "")

    def _resume_payload(self, prototypes: Prototypes, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
        """What THIS rank needs to continue the task: fp32 masters, every buffer, counters, prototypes, optimizer."""
        return {
            "layers": {
                name: {
                    "params": [q.detach().cpu() for q in m.trainable()],
                    "buffers": {n: b.detach().cpu() for n, b in m.named_buffers(recurse=False)},
                    "current_step": int(m.current_step),
                    "all_frozen": bool(m.all_frozen),
                    "counts": dict(m.counts),
                }
                for name, m in self.layers.items()
            },
            "prototypes": prototypes.state(),
            "optimizer": optimizer.state_dict(),
        }

    @torch.no_grad()
    def _resume_restore(self, saved: dict[str, Any], prototypes: Prototypes, optimizer: torch.optim.Optimizer) -> None:
        if set(saved["layers"]) != set(self.layers):
            msg = "[resume] refusing: the checkpoint's SAME layers are not this model's"
            raise RuntimeError(msg)
        for name, m in self.layers.items():
            st = saved["layers"][name]
            for q, v in zip(m.trainable(), st["params"], strict=True):
                q.copy_(v.to(device=q.device, dtype=q.dtype))
            for n, v in st["buffers"].items():
                setattr(m, n, v.to(device=getattr(m, n).device).clone())
            m.current_step, m.all_frozen = int(st["current_step"]), bool(st["all_frozen"])
            m.counts = dict(st["counts"])
        prototypes.restore_exact(cast(dict[str, list[torch.Tensor]], saved["prototypes"]))
        optimizer.load_state_dict(saved["optimizer"])
