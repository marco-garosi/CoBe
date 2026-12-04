from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from jaxtyping import Float
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.utils.data import DistributedSampler

from cobe.data.rows import Row
from cobe.models.base import MLLM
from cobe.train import distributed
from cobe.train.checkpointing import enable_gradient_checkpointing, get_use_cache, set_use_cache
from cobe.train.data import RowDataset, TrainItem, batch_loader, rows_digest
from cobe.train.events import EventLog, LossWindow
from cobe.train.loss import batch_to_device, gradient_norm
from cobe.train.precision import model_dtype
from cobe.train.resume import Resume, rng_state, set_rng_state
from cobe.train.sampler import grouped_rank_batches, modality_lengths
from cobe.train.schedule import cosine_lr, warmup_steps

logger = logging.getLogger(__name__)

WEIGHTS_FILE, CONFIG_FILE, EVENTS_FILE = "lora_weights.safetensors", "lora_config.json", "lora_events.jsonl"
PROJECTOR_PATHS: dict[str, tuple[str, ...]] = {
    "gemma3": ("model.multi_modal_projector",),
    "gemma4": ("model.embed_vision",),
    "gemma4_unified": ("model.embed_vision.multimodal_embedder",),
}
PROJECTOR_NAMES = ("multi_modal_projector", "mm_projector")
_FP32_FLAG = "_cobe_fp32_projector"
_LOADED_DTYPES = "_cobe_projector_loaded_dtypes"
_MASTERS = "_cobe_projector_masters"
_CASTING = "_cobe_projector_casting"


class LoRAConfig(BaseModel):
    """LoRA recipe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    r: int = Field(default=16, ge=1)
    alpha: float = 32.0
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_names: tuple[str, ...] | None = None
    train_projector: bool = True
    lr: float = 2e-4
    projector_lr: float = 2e-5
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    per_device_batch: int = Field(default=4, ge=1)
    global_batch: int = Field(default=64, ge=1)
    epochs: float = 1.0
    max_steps: int | None = Field(default=None, ge=1)
    order: Literal["random", "modality_length_grouped"] = "random"
    seed: int = 42
    num_workers: int = Field(default=4, ge=0)
    log_every: int = Field(default=10, ge=1)
    gradient_checkpointing: bool = True


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a LoRA update ``scaling * B A dropout(x)`` (peft's default maths)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.base = base
        self.r = int(r)
        self.scaling = float(alpha) / int(r)
        self.enabled = True
        self.dropout: nn.Module = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: Float[Tensor, "*batch d_in"]) -> Float[Tensor, "*batch d_out"]:
        """Base output plus the LoRA update, computed in ``x``'s dtype."""
        out: Tensor = self.base(x)
        if not self.enabled:
            return out
        a, b = self.lora_A.to(x.dtype), self.lora_B.to(x.dtype)
        update: Tensor = (self.dropout(x) @ a.t() @ b.t()) * self.scaling
        return out + update


@dataclass
class LoRAParts:
    """The LoRA layers on a model (``layers.<i>.<path in block>`` -> layer) and the trained projector modules."""

    lora: dict[str, LoRALinear] = field(default_factory=dict)
    projector: dict[str, nn.Module] = field(default_factory=dict)

    def lora_parameters(self) -> list[nn.Parameter]:
        """A and B of every LoRA layer, in key order."""
        return [q for m in self.lora.values() for q in (m.lora_A, m.lora_B)]

    def projector_parameters(self) -> list[nn.Parameter]:
        """Every projector parameter."""
        return [q for m in self.projector.values() for q in m.parameters()]


def block_linears(block: nn.Module, names: tuple[str, ...] | None = None) -> list[str]:
    """The ``nn.Linear`` modules inside one decoder block, by path relative to the block, in module order."""
    out = []
    for name, module in block.named_modules():
        if isinstance(module, nn.Linear) and name and (names is None or name.split(".")[-1] in names):
            out.append(name)
    return out


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parent_path, _, leaf = path.rpartition(".")
    setattr(root.get_submodule(parent_path) if parent_path else root, leaf, module)


def projector_modules(model: MLLM) -> dict[str, nn.Module]:
    """The image projector of a model, by module path inside ``model.model``."""
    custom = getattr(model, "projector_modules", None)
    if callable(custom):
        return dict(custom())
    net = model.model
    model_type = getattr(getattr(net, "config", None), "model_type", None)
    paths = PROJECTOR_PATHS.get(str(model_type))
    if paths:
        return {path: net.get_submodule(path) for path in paths}
    out: dict[str, nn.Module] = {}
    for name, module in net.named_modules():
        parts = name.split(".")
        if not name or any(name.startswith(p + ".") for p in out):
            continue
        merger = "visual" in parts and (
            parts[-1] == "merger" or (len(parts) > 1 and parts[-2] == "deepstack_merger_list" and parts[-1].isdigit())
        )
        if parts[-1] in PROJECTOR_NAMES or merger:
            out[name] = module
    if not out:
        msg = f"no image projector found on {type(net).__name__}"
        raise ValueError(msg)
    return out


def _fp32_projector(module: nn.Module, dtype: torch.dtype) -> None:
    """Keep the projector's weights in fp32; its inputs are cast up and its output back to the model's dtype."""
    if not getattr(module, _FP32_FLAG, False):
        setattr(module, _LOADED_DTYPES, {name: t.dtype for name, t in _named_tensors(module)})

        def up(a: Any) -> Any:
            return a.float() if isinstance(a, Tensor) and a.is_floating_point() else a

        def pre(
            m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
            if not getattr(m, _CASTING, True):
                return None
            return tuple(up(a) for a in args), {k: up(v) for k, v in kwargs.items()}

        def post(m: nn.Module, __: tuple[Any, ...], out: Any) -> Any:
            if not getattr(m, _CASTING, True):
                return None
            return out.to(dtype) if isinstance(out, Tensor) else out

        module.register_forward_pre_hook(pre, with_kwargs=True)
        module.register_forward_hook(post)
        setattr(module, _FP32_FLAG, True)
    _projector_fp32(module)


def _named_tensors(module: nn.Module) -> list[tuple[str, Tensor]]:
    return [*module.named_parameters(), *module.named_buffers()]


@torch.no_grad()
def _projector_fp32(module: nn.Module) -> None:
    """Training precision: fp32 weights (the masters put back when they were set aside), the cast hooks on."""
    masters: dict[str, Tensor] | None = getattr(module, _MASTERS, None)
    module.float()
    if masters is not None:
        for name, p in module.named_parameters():
            p.copy_(masters[name])
        setattr(module, _MASTERS, None)
    setattr(module, _CASTING, True)


@torch.no_grad()
def _projector_loaded_dtype(module: nn.Module) -> None:
    """Inference precision: the fp32 masters set aside, every tensor back in its loaded dtype, the cast hooks off."""
    if getattr(module, _MASTERS, None) is None:
        masters = {name: p.detach().to("cpu", torch.float32, copy=True) for name, p in module.named_parameters()}
        setattr(module, _MASTERS, masters)
    loaded: dict[str, torch.dtype] = getattr(module, _LOADED_DTYPES)
    for name, p in module.named_parameters():
        if name in loaded and p.dtype != loaded[name]:
            p.data = p.data.to(loaded[name])
    for name, b in list(module.named_buffers()):
        if name in loaded and b.dtype != loaded[name]:
            owner, _, leaf = name.rpartition(".")
            setattr(module.get_submodule(owner) if owner else module, leaf, b.to(loaded[name]))
    setattr(module, _CASTING, False)


def _trained_projectors(model: MLLM) -> list[nn.Module]:
    return [m for m in model.model.modules() if getattr(m, _FP32_FLAG, False)]


def use_for_inference(model: MLLM, *, fp32_projector: bool = False) -> None:
    """Put the trained projector in inference precision: the model's dtype, or fp32 with ``fp32_projector``."""
    for module in _trained_projectors(model):
        if fp32_projector:
            _projector_fp32(module)
        else:
            _projector_loaded_dtype(module)


def use_for_training(model: MLLM) -> None:
    """Put the trained projector in training precision: its fp32 masters back in place, the cast hooks on."""
    for module in _trained_projectors(model):
        _projector_fp32(module)


def lora_parts(model: MLLM) -> LoRAParts | None:
    """The LoRA layers already on ``model`` (and its projector, if trained), or None when it has none."""
    lora: dict[str, LoRALinear] = {}
    for handle in model.decoder_layers():
        for name, module in handle.module.named_modules():
            if isinstance(module, LoRALinear):
                lora[f"layers.{handle.index}.{name}"] = module
    if not lora:
        return None
    try:
        proj = {k: m for k, m in projector_modules(model).items() if getattr(m, _FP32_FLAG, False)}
    except ValueError:
        proj = {}
    return LoRAParts(lora=lora, projector=proj)


def detach(model: MLLM) -> None:
    """Put every LoRA layer's base ``nn.Linear`` back in place (the projector keeps its weights, hooks, precision)."""
    for handle in model.decoder_layers():
        for name, module in list(handle.module.named_modules()):
            if isinstance(module, LoRALinear):
                _set_submodule(handle.module, name, module.base)


def attach(
    model: MLLM,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    train_projector: bool = True,
    target_names: tuple[str, ...] | None = None,
) -> LoRAParts:
    """Wrap the linear layers of every decoder block in :class:`LoRALinear`; freeze everything else but the projector.
    """
    if lora_parts(model) is not None:
        msg = "the model already carries LoRA layers (detach them first)"
        raise ValueError(msg)
    net = model.model
    dtype = model_dtype(net)
    for p in net.parameters():
        p.requires_grad = False
    lora: dict[str, LoRALinear] = {}
    for handle in model.decoder_layers():
        for rel in block_linears(handle.module, target_names):
            base = handle.module.get_submodule(rel)
            assert isinstance(base, nn.Linear)
            module = LoRALinear(base, r, alpha, dropout)
            _set_submodule(handle.module, rel, module)
            lora[f"layers.{handle.index}.{rel}"] = module
    if not lora:
        msg = f"no linear layer named {target_names} in the decoder blocks of {type(net).__name__}"
        raise ValueError(msg)
    proj = projector_modules(model) if train_projector else {}
    for proj_module in proj.values():
        _fp32_projector(proj_module, dtype)
        for p in proj_module.parameters():
            p.requires_grad = True
    return LoRAParts(lora=lora, projector=proj)


def state(parts: LoRAParts) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for name, m in parts.lora.items():
        out[f"{name}.lora_A"] = m.lora_A.detach().float().cpu().contiguous()
        out[f"{name}.lora_B"] = m.lora_B.detach().float().cpu().contiguous()
    for pname, module in parts.projector.items():
        masters: dict[str, Tensor] | None = getattr(module, _MASTERS, None)
        for n, p in module.named_parameters():
            weight = masters[n].clone() if masters is not None else p.detach().float().cpu().contiguous()
            out[f"proj.{pname}.{n}"] = weight
    return out


@torch.no_grad()
def restore(parts: LoRAParts, tensors: dict[str, Tensor]) -> None:
    """Copy :func:`state`'s tensors back into the adapter and the projector (left in training precision)."""
    expected = set(state_keys(parts))
    if set(tensors) != expected:
        missing, extra = sorted(expected - set(tensors))[:3], sorted(set(tensors) - expected)[:3]
        msg = f"LoRA state does not match this model (missing {missing}, unexpected {extra})"
        raise ValueError(msg)
    for name, m in parts.lora.items():
        m.lora_A.copy_(tensors[f"{name}.lora_A"])
        m.lora_B.copy_(tensors[f"{name}.lora_B"])
    for pname, module in parts.projector.items():
        _projector_fp32(module)
        for n, p in module.named_parameters():
            p.copy_(tensors[f"proj.{pname}.{n}"].to(p.dtype))


def state_keys(parts: LoRAParts) -> list[str]:
    """The key names :func:`state` writes."""
    keys = [f"{name}.lora_{x}" for name in parts.lora for x in ("A", "B")]
    keys += [f"proj.{pname}.{n}" for pname, module in parts.projector.items() for n, _ in module.named_parameters()]
    return keys


def _tensors_sha(tensors: dict[str, Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(tensors):
        h.update(key.encode())
        h.update(tensors[key].numpy().tobytes())
    return h.hexdigest()[:16]


def save_lora(parts: LoRAParts, out_dir: Path, info: dict[str, Any]) -> None:
    """Write ``lora_weights.safetensors`` and ``lora_config.json`` (via temporary files; the weights renamed last)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_tmp, config_tmp = out_dir / (WEIGHTS_FILE + ".tmp"), out_dir / (CONFIG_FILE + ".tmp")
    save_file(state(parts), str(weights_tmp))
    config_tmp.write_text(json.dumps(info, indent=2) + "\n")
    config_tmp.replace(out_dir / CONFIG_FILE)
    weights_tmp.replace(out_dir / WEIGHTS_FILE)


def load_lora(model: MLLM, path: Path, *, fp32_projector: bool = False) -> None:
    """Load an adapter saved by :func:`finetune_lora` onto ``model`` (attaching the LoRA layers if needed)."""
    cfg = json.loads((path / CONFIG_FILE).read_text())
    parts = lora_parts(model)
    if parts is None:
        names = cfg.get("target_names")
        parts = attach(
            model,
            r=int(cfg["r"]),
            alpha=float(cfg["alpha"]),
            dropout=float(cfg.get("dropout", 0.0)),
            train_projector=bool(cfg["projector"]),
            target_names=tuple(names) if names else None,
        )
    restore(parts, load_file(str(path / WEIGHTS_FILE)))
    for p in model.model.parameters():
        p.requires_grad = False
    use_for_inference(model, fp32_projector=fp32_projector)
    logger.info(
        "LoRA %s on %s: %d layers, projector %s",
        path.name,
        model.name,
        len(parts.lora),
        ("restored, fp32" if fp32_projector else "restored, model dtype") if parts.projector else "base",
    )


def _accumulation(config: LoRAConfig, world: int) -> int:
    per_step = config.per_device_batch * world
    if config.global_batch % per_step:
        msg = (
            f"global batch {config.global_batch} is not a multiple of per-device batch {config.per_device_batch} x "
            f"{world} ranks"
        )
        raise ValueError(msg)
    return config.global_batch // per_step


@dataclass
class _Order:
    """The data order of one training run: each call gives this rank's micro-batches of the next epoch."""

    dataset: RowDataset
    config: LoRAConfig
    world: int
    rank_id: int
    grad_acc: int
    lengths: list[int]
    generator: torch.Generator

    def epoch(self, epoch: int) -> list[list[int]]:
        """This rank's micro-batches of epoch ``epoch`` (the grouped order draws from the generator on each call)."""
        pdb = self.config.per_device_batch
        if self.config.order == "random":
            sampler: DistributedSampler[int] = DistributedSampler(
                self.dataset, num_replicas=self.world, rank=self.rank_id, shuffle=True, seed=self.config.seed
            )
            sampler.set_epoch(epoch)
            order = list(sampler)
            return [order[i : i + pdb] for i in range(0, len(order), pdb)]
        return grouped_rank_batches(
            self.lengths, pdb, self.world, self.rank_id, self.generator, group_size=self.world * self.grad_acc
        )


def finetune_lora(
    model: MLLM,
    rows: Sequence[Row],
    config: LoRAConfig,
    out_dir: Path,
) -> None:
    """Train a LoRA adapter (and the projector) on ``rows``; save them into ``out_dir`` (rank 0)."""
    distributed.init_from_env()
    world, rank_id = distributed.world_size(), distributed.rank()
    device = model.device
    net = model.model
    grad_acc = _accumulation(config, world)
    use_cache = get_use_cache(net)
    if config.gradient_checkpointing:
        enable_gradient_checkpointing(net)

    previous_parts = lora_parts(model)
    previous = state(previous_parts) if previous_parts is not None else None
    detach(model)
    torch.manual_seed(config.seed)
    parts = attach(
        model,
        r=config.r,
        alpha=config.alpha,
        dropout=config.dropout,
        train_projector=config.train_projector,
        target_names=config.target_names,
    )
    if previous is not None:
        restore(parts, previous)
    lora_params, proj_params = parts.lora_parameters(), parts.projector_parameters()
    groups: list[dict[str, Any]] = [{"params": lora_params, "lr": config.lr}]
    if proj_params:
        groups.append({"params": proj_params, "lr": config.projector_lr})
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    base_lrs = [float(g["lr"]) for g in groups]
    params = lora_params + proj_params

    dataset = RowDataset(model, rows)
    if not len(dataset):
        msg = "finetune_lora: no training rows"
        raise ValueError(msg)
    micro_per_epoch = math.ceil(len(dataset) / (config.per_device_batch * world))
    steps_per_epoch = max(1, micro_per_epoch // grad_acc)
    total = config.max_steps or max(1, math.ceil(steps_per_epoch * config.epochs))
    warmup = warmup_steps(total, config.warmup_ratio)
    float_dtype = model_dtype(net)
    lengths = modality_lengths(rows) if config.order != "random" else []
    generator = torch.Generator().manual_seed(config.seed)
    if rank_id == 0:
        logger.info(
            "LoRA r %d alpha %s on %d layers (%s parameters), projector %d module(s) (%s parameters, lr %s); "
            "previous %s; %d rows, global batch %d (%d x %d ranks x %d), %d optimizer steps (warm-up %d), lr %s",
            config.r,
            config.alpha,
            len(parts.lora),
            f"{sum(q.numel() for q in lora_params):,}",
            len(parts.projector),
            f"{sum(q.numel() for q in proj_params):,}",
            config.projector_lr,
            "continued" if previous is not None else "none",
            len(dataset),
            config.global_batch,
            config.per_device_batch,
            world,
            grad_acc,
            total,
            warmup,
            config.lr,
        )
    events = EventLog(out_dir / EVENTS_FILE, enabled=rank_id == 0)
    stamp = {
        "trainer": "lora",
        "rows_sha": rows_digest(rows),
        "rows": len(dataset),
        "model": model.name,
        "config": config.model_dump(mode="json"),
        "world_size": world,
        "steps": total,
        "previous_sha": _tensors_sha(previous) if previous is not None else None,
    }
    resume = Resume(out_dir, stamp, device)

    order = _Order(dataset, config, world, rank_id, grad_acc, lengths, generator)

    def loader(epoch: int, skip: int = 0) -> Iterator[list[TrainItem]]:
        return batch_loader(dataset, order.epoch(epoch)[skip:], config.num_workers)

    net.train()
    started, step, epoch, micro, seen = time.time(), 0, 0, 0, 0
    window = LossWindow()
    saved = resume.load()
    if saved is not None:
        restore(parts, saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        step, epoch, micro, seen = int(saved["step"]), int(saved["epoch"]), int(saved["micro"]), int(saved["seen"])
        window = LossWindow(list(saved["window"]))
        started = time.time() - float(saved["elapsed"])
        if config.order != "random":
            for e in range(epoch):
                order.epoch(e)
    iterator = loader(epoch, seen)
    if saved is not None:
        set_rng_state(saved["rng"], device)
        resume.continuing(step, total)
    norm = torch.zeros(())
    while step < total:
        for g, lr in zip(optimizer.param_groups, base_lrs, strict=True):
            g["lr"] = lr * cosine_lr(step, total, warmup)
        for _ in range(grad_acc):
            try:
                items = next(iterator)
            except StopIteration:
                epoch += 1
                seen = 0
                iterator = loader(epoch)
                items = next(iterator)
            seen += 1
            collated = model.collate([it.encoding for it in items])
            batch = batch_to_device(collated, device, float_dtype, skip=())
            loss = net(**batch).loss
            (loss / grad_acc).backward()
            window.append(float(loss.detach()))
            micro += 1
        distributed.all_reduce_gradients(params)
        with_grad = [q for q in params if q.grad is not None]
        if config.max_grad_norm > 0:
            norm = torch.nn.utils.clip_grad_norm_(with_grad, config.max_grad_norm)
        else:
            norm = gradient_norm(with_grad, 0.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if step % config.log_every == 0 or step == total:
            mean = window.mean()
            lr_now = float(optimizer.param_groups[0]["lr"])
            if rank_id == 0:
                logger.info(
                    "step %d/%d epoch %d loss %.4f grad-norm %.3f lr %.2e %.1f min",
                    step,
                    total,
                    epoch,
                    mean,
                    float(norm),
                    lr_now,
                    (time.time() - started) / 60,
                )
            events.write(step=step, loss=mean, grad_norm=float(norm), lr=lr_now, epoch=epoch)
            window.reset()
        todo = resume.due(step, total)
        if todo:
            payload = {
                "weights": state(parts),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "micro": micro,
                "seen": seen,
                "window": window.values,
                "elapsed": time.time() - started,
                "rng": rng_state(device),
            }
            resume.save(step, total, payload)
            if todo == 2:
                resume.stop(step, total)
    if rank_id == 0:
        seconds = round(time.time() - started, 1)
        info = {
            "method": "lora",
            "r": config.r,
            "alpha": config.alpha,
            "dropout": config.dropout,
            "targets": "every linear layer of every decoder block" if config.target_names is None else "named",
            "target_names": list(config.target_names) if config.target_names else None,
            "lora_modules": len(parts.lora),
            "lora_module_names": sorted({n.split(".", 2)[2] for n in parts.lora}),
            "projector": bool(parts.projector),
            "projector_modules": sorted(parts.projector),
            "model": model.name,
            "rows": len(dataset),
            "continued": previous is not None,
            "steps": total,
            "warmup_steps": warmup,
            "per_device_batch": config.per_device_batch,
            "grad_acc": grad_acc,
            "world_size": world,
            "global_batch": config.global_batch,
            "micro_batches": micro,
            "epochs_seen": round(micro * config.per_device_batch * world / len(dataset), 3),
            "lr": config.lr,
            "projector_lr": config.projector_lr,
            "max_grad_norm": config.max_grad_norm,
            "order": config.order,
            "seed": config.seed,
            "seconds": seconds,
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1) if device.type == "cuda" else 0.0,
        }
        save_lora(parts, out_dir, info)
        logger.info("adapter saved to %s (%.1f min, %s epochs of the rows)", out_dir, seconds / 60, info["epochs_seen"])
    resume.finish()
    distributed.barrier()
    net.eval()
    set_use_cache(net, use_cache)
    use_for_inference(model)
