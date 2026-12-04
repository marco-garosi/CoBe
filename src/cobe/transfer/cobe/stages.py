"""Stage bodies of the CoBe transfer method (referenced by import path from the stages ``CoBe`` declares)."""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from cobe.benchmarks.base import Split
from cobe.cl.base import TaskSchedule
from cobe.data.rows import Row, Turn, load_rows, read_jsonl, save_rows, write_jsonl
from cobe.models.base import GenerationConfig
from cobe.runner.build import build_cl_method, build_model, get_task
from cobe.runner.stage import StageContext
from cobe.runner.states import state_dir
from cobe.transfer.cobe.answers import collect_answers
from cobe.transfer.cobe.retrieval.embed import (
    ImageEncoder,
    embed_items,
    extract_images,
    iter_tar_images,
    load_pool_layout,
    pool_shards,
    tar_members,
    write_pool_part,
)
from cobe.transfer.cobe.retrieval.search import brute_force_check, exact_search, nearest_other
from cobe.transfer.cobe.rows import TaskBequest, TaskMemorySource, build_training_list
from cobe.transfer.cobe.selection import Coverage, TaskData, closed_set_share, image_candidates, select_task
from cobe.transfer.cobe.writer import check_questions, prompt_rows, questions_from_written, writer_rows
from cobe.transfer.common.memory import DRAWS, by_task, eligible_rows, ordered
from cobe.transfer.common.token_weights import SwapTraining, write_training

logger = logging.getLogger(__name__)

POOLS_ENV = "COBE_POOLS"


def _write_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _device(ctx: StageContext) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    local = int(os.environ.get("LOCAL_RANK", ctx.rank))
    return torch.device(f"cuda:{local % torch.cuda.device_count()}")


def pool_root(spec: Mapping[str, Any]) -> Path:
    """Directory of a pool's shards (explicit ``root``, else ``$COBE_POOLS/<name>``)."""
    if spec.get("root"):
        return Path(str(spec["root"]))
    base = os.environ.get(POOLS_ENV)
    if not base:
        msg = f"pool {spec['name']!r} has no root and ${POOLS_ENV} is not set"
        raise FileNotFoundError(msg)
    return Path(base) / str(spec["name"])


def _pool_dirs(ctx: StageContext, n: int) -> list[Path]:
    return [ctx.input_dir(f"pool_{i}") for i in range(n)]


def _merge_ranked(directory: Path, prefix: str) -> list[dict[str, Any]]:
    """Concatenate ``<prefix>_<rank>.jsonl`` files and sort by selection order."""
    rows = [r for f in sorted(directory.glob(f"{prefix}_*.jsonl")) for r in read_jsonl(f)]
    rows.sort(key=lambda r: int(r["order"]))
    return rows


def _done_ids(path: Path) -> dict[str, dict[str, Any]]:
    return {str(r["id"]): r for r in read_jsonl(path)} if path.exists() else {}


def _append(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _gen_row(rec: Mapping[str, Any], task_id: str) -> Row:
    return Row(uid=str(rec["id"]), task=task_id, image=Path(str(rec["image"])), turns=(Turn(str(rec["question"]), ""),))


def _task_rows(task_id: str) -> Sequence[Row]:
    return get_task(task_id).rows(Split.TRAIN)


def pool_embed(ctx: StageContext) -> None:
    """Embed every image of one pool (shards split across ranks; one output part per shard)."""
    p = ctx.params
    cfg = cast(Mapping[str, Any], p["retrieval"])
    root = pool_root(cast(Mapping[str, Any], p["pool"]))
    shards = pool_shards(root)[ctx.rank :: ctx.world_size]
    encoder = ImageEncoder(str(cfg["model"]), _device(ctx))
    for shard in shards:
        part = int(shard.stem)
        if (ctx.out_dir / "img_emb" / f"img_emb_{part}.npy").exists():
            continue
        members = list(iter_tar_images(shard))
        emb, ok = embed_items(encoder, members, batch_size=int(cfg["pool_batch_size"]), workers=int(cfg["workers"]))
        keys = np.array([k for (k, _), o in zip(members, ok, strict=True) if o], np.int64)
        write_pool_part(ctx.out_dir, part, emb[ok], keys)
        logger.info("pool %s shard %05d: %d images", p["pool"], part, len(keys))
    if ctx.rank == 0:
        _write_json(ctx.out_dir / "summary.json", {"pool": p["pool"], "model": cfg["model"], "shards": len(shards)})


def task_info(ctx: StageContext) -> None:
    """Record what the bequest needs from the task's training data while it exists (labels, closed set, images)."""
    p = ctx.params
    task = get_task(str(p["task_id"]))
    rows = task.rows(Split.TRAIN)
    answers = [r.turns[0].assistant.strip() for r in rows]
    share, distinct = closed_set_share(answers)
    closed = share < float(cast(Mapping[str, Any], p["selection"])["closed_set_new_share"])
    info: dict[str, Any] = {
        "task_id": task.id,
        "task_index": int(cast(int, p["task_index"])),
        "name": task.title,
        "rows": len(rows),
        "closed_set": closed,
        "second_half_new_share": round(share, 5),
        "distinct_answers": distinct,
    }
    if closed:
        label_rows: dict[str, int] = {}
        label_images: dict[str, set[str]] = defaultdict(set)
        for row, answer in zip(rows, answers, strict=True):
            label_rows[answer] = label_rows.get(answer, 0) + 1
            if row.image is not None:
                label_images[answer].add(str(row.image))
        info["label_rows"] = label_rows
        info["label_images"] = {lab: sorted(v) for lab, v in label_images.items()}
    _write_json(ctx.out_dir / "task.json", info)
    _write_json(ctx.out_dir / "images.json", sorted({str(r.image) for r in rows if r.image is not None}))


def task_embed(ctx: StageContext) -> None:
    """Embed the task's distinct training images exactly as the pools were embedded."""
    cfg = cast(Mapping[str, Any], ctx.params["retrieval"])
    paths = [str(x) for x in _read_json(ctx.input_dir("task_info") / "images.json")]
    encoder = ImageEncoder(str(cfg["model"]), _device(ctx))
    emb, ok = embed_items(
        encoder, [Path(x) for x in paths], batch_size=int(cfg["task_batch_size"]), workers=int(cfg["workers"])
    )
    np.save(ctx.out_dir / "emb.npy", emb[ok])
    _write_json(ctx.out_dir / "paths.json", [x for x, o in zip(paths, ok, strict=True) if o])
    _write_json(ctx.out_dir / "summary.json", {"images": len(paths), "unreadable": int((~ok).sum())})


def _self_retrieval_check(
    encoder: ImageEncoder, layout_mats: Sequence[np.ndarray], keys: np.ndarray, roots: Sequence[Path], workers: int
) -> dict[str, Any]:
    """Pool images re-embedded here must retrieve themselves (query and pool preprocessing agree)."""
    n = 32
    probe = [int(x) for x in keys[:: max(1, len(keys) // n)][:n]]
    blobs = tar_members(roots, probe)
    items: list[tuple[object, bytes]] = [(k, blobs[k]) for k in probe if k in blobs]
    q, ok = embed_items(encoder, cast(Sequence[Path | tuple[object, bytes]], items), batch_size=32, workers=workers)
    sims, rows = exact_search(q[ok], layout_mats, 1, device=encoder.device)
    want = np.array([k for (k, _), o in zip(items, ok, strict=True) if o])
    hits = keys[rows[:, 0]] == want
    logger.info("self-retrieval check: %d/%d find themselves, min cosine %.4f", hits.sum(), len(hits), sims[:, 0].min())
    if hits.mean() < 0.95 or np.median(sims[:, 0]) <= 0.99:
        msg = "query embeddings do not match the pool embeddings"
        raise RuntimeError(msg)
    return {"probes": len(hits), "self_top1": float(hits.mean()), "min_cos": float(sims[:, 0].min())}


def coverage(ctx: StageContext) -> None:
    """Exact top-K pool neighbours of every training image of the task (and the plumbing checks)."""
    p = ctx.params
    cfg = cast(Mapping[str, Any], p["retrieval"])
    pools = cast(Sequence[Mapping[str, Any]], cfg["pools"])
    emb = np.load(ctx.input_dir("task_embed") / "emb.npy")
    paths = [str(x) for x in _read_json(ctx.input_dir("task_embed") / "paths.json")]
    layout = load_pool_layout(_pool_dirs(ctx, len(pools)))
    k = int(cfg["neighbours"])
    if len(layout.keys) < k:
        msg = f"the pool holds {len(layout.keys)} images, fewer than the {k} neighbours to keep"
        raise ValueError(msg)
    device = _device(ctx)
    summary: dict[str, Any] = {"pool_images": len(layout.keys), "images": len(paths)}
    if cfg["checks"]:
        encoder = ImageEncoder(str(cfg["model"]), device)
        summary["self_retrieval_check"] = _self_retrieval_check(
            encoder, layout.mats, layout.keys, [pool_root(s) for s in pools], int(cfg["workers"])
        )
        del encoder
    t = float(cfg["near_copy"])
    s_raw, s_self = nearest_other(emb, t, device=device)
    sims, rows = exact_search(emb, layout.mats, k, device=device)
    if cfg["checks"]:
        summary["brute_force_check"] = brute_force_check(emb, layout.mats, sims, rows, device=device)
    np.savez_compressed(
        ctx.out_dir / "coverage.npz",
        paths=np.array(paths),
        s_self=s_self,
        s_self_raw=s_raw,
        pool_keys=layout.keys[rows],
        cos=sims.astype(np.float16),
    )
    summary["top1_cos_median"] = float(np.median(sims[:, 0])) if len(sims) else None
    _write_json(ctx.out_dir / "summary.json", summary)


def align_paths(paths: Sequence[str], images: Sequence[str]) -> list[str]:
    """Express coverage paths like the task's image paths."""
    known = set(images)
    if all(p in known for p in paths):
        return list(paths)
    first = paths[0]
    match = next((im for im in images if im.endswith("/" + first.lstrip("/"))), None)
    if match is None:
        msg = f"coverage path {first!r} is not one of the task's training images"
        raise ValueError(msg)
    root = match[: len(match) - len(first.lstrip("/"))]
    out = [root + p.lstrip("/") for p in paths]
    missing = sum(p not in known for p in out)
    if missing:
        msg = f"{missing} coverage paths are not training images of the task (root {root!r})"
        raise ValueError(msg)
    return out


def task_data(info: Mapping[str, Any]) -> TaskData:
    """The selection's view of a task (``task_info``'s record)."""
    return TaskData(
        name=reference_task_name(str(info["task_id"])),
        closed_set=bool(info["closed_set"]),
        label_rows=info.get("label_rows", {}),
        label_images=info.get("label_images", {}),
    )


def select(ctx: StageContext) -> None:
    """Select the task's bequest images and extract them from the pool shards."""
    p = ctx.params
    sel = cast(Mapping[str, Any], p["selection"])
    cfg = cast(Mapping[str, Any], p["retrieval"])
    pools = cast(Sequence[Mapping[str, Any]], cfg["pools"])
    info = _read_json(ctx.input_dir("task_info") / "task.json")
    z = np.load(ctx.input_dir("coverage") / "coverage.npz")
    images = [str(x) for x in _read_json(ctx.input_dir("task_info") / "images.json")]
    cov = Coverage(
        paths=align_paths([str(x) for x in z["paths"]], images),
        pool_keys=z["pool_keys"],
        cos=z["cos"],
        s_self=z["s_self"],
    )
    task = task_data(info)
    roots = [pool_root(s) for s in pools]
    items, summary = select_task(
        task,
        cov,
        t=float(cfg["near_copy"]),
        per_image=int(sel["per_image"]),
        rule=sel["rule"],
        k_min=int(sel["k_min"]),
        max_images=int(sel["max_images"]),
        seed=int(sel["seed"]),
    )
    _write_json(ctx.out_dir / "selection.json", items)
    summary["extracted"] = extract_images(roots, [int(it["key"]) for it in items], ctx.out_dir / "images")
    _write_json(ctx.out_dir / "summary.json", summary)
    logger.info("%s: %s", info["task_id"], summary)


def writer_rows_stage(ctx: StageContext) -> None:
    """The writer's (image -> question) training rows of the task."""
    p = ctx.params
    w = cast(Mapping[str, Any], p["writer"])
    task_id, k = str(p["task_id"]), int(cast(int, p["task_index"]))
    rows = writer_rows(_task_rows(task_id), int(w["rows"]), f"writer:{k}", task_id, str(w["prompt"]))
    save_rows(ctx.out_dir / "rows.jsonl", rows)
    logger.info("writer rows %s: %d rows, %d distinct questions", task_id, len(rows), len({r.answer for r in rows}))


def writer_train(ctx: StageContext) -> None:
    """Train the task's writer LoRA on the old model's vanilla weights."""
    from cobe.train.lora import LoRAConfig, finetune_lora

    p = ctx.params
    w = cast(Mapping[str, Any], p["writer"])
    model = build_model(cast(Mapping[str, Any], p["old_model"]), device=_device(ctx))
    model.load()
    rows = load_rows(ctx.input_dir("writer_rows") / "rows.jsonl")
    finetune_lora(model, rows, LoRAConfig(**cast(Mapping[str, Any], w["lora"])), ctx.out_dir)


def write(ctx: StageContext) -> None:
    """The writer samples one question per selected image (this rank's share: prompts[rank::world_size])."""
    from cobe.train.lora import load_lora

    p = ctx.params
    w = cast(Mapping[str, Any], p["writer"])
    task_id, k = str(p["task_id"]), int(cast(int, p["task_index"]))
    selection = _read_json(ctx.input_dir("select") / "selection.json")
    prompts = prompt_rows(selection, k, ctx.input_dir("select") / "images")
    for r in prompts:
        r["question"] = str(w["prompt"])
    mine = prompts[ctx.rank :: ctx.world_size]
    out = ctx.out_dir / f"written_{ctx.rank}.jsonl"
    done = _done_ids(out)
    todo = [r for r in mine if r["id"] not in done]
    seed = int(w["seed"]) + ctx.rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build_model(cast(Mapping[str, Any], p["old_model"]), device=_device(ctx))
    model.load()
    load_lora(model, ctx.input_dir("writer_train"))
    config = GenerationConfig(
        max_new_tokens=int(w["max_new_tokens"]),
        do_sample=True,
        temperature=float(w["temperature"]),
        top_p=float(w["top_p"]),
        top_k=int(w["top_k"]),
        seed=None,
    )
    bs = int(w["batch_size"])
    for b in range(0, len(todo), bs):
        batch = todo[b : b + bs]
        preds = model.generate([_gen_row(r, task_id) for r in batch], config)
        records = []
        for r, pred in zip(batch, preds, strict=True):
            closed = not pred.truncated
            n_tok = None if pred.num_tokens is None else pred.num_tokens - (1 if closed else 0)
            records.append(
                dict(r, answer=pred.text.strip(), answer_tokens=n_tok, closed=closed, truncated=pred.truncated)
                | {"sampled": True, "batch_size": bs}
            )
        _append(out, records)
        logger.info("write %s rank %d: %d/%d", task_id, ctx.rank, b + len(batch), len(todo))


def questions(ctx: StageContext) -> None:
    """Merge the written questions, drop empty / cut ones, run the question gate (raise if it fails)."""
    p = ctx.params
    g = cast(Mapping[str, Any], p["gate"])
    selection = _read_json(ctx.input_dir("select") / "selection.json")
    written = _merge_ranked(ctx.input_dir("write"), "written")
    if len(written) != len(selection):
        msg = f"{len(written)} written questions for {len(selection)} selected images"
        raise RuntimeError(msg)
    kept, dropped = questions_from_written(written)
    train_questions = [r.answer for r in load_rows(ctx.input_dir("writer_rows") / "rows.jsonl")]
    gate = check_questions(
        len(selection),
        [q["question"] for q in kept],
        train_questions,
        min_kept=float(g["min_kept"]),
        min_fixed=float(g["min_fixed"]),
        min_options_ratio=float(g["min_options_ratio"]),
        options_task_share=float(g["options_task_share"]),
        min_distinct=float(g["min_distinct"]),
    )
    gate["dropped_empty_or_cut"] = dropped
    write_jsonl(ctx.out_dir / "questions.jsonl", kept)
    _write_json(ctx.out_dir / "gate.json", gate)
    if gate["fails"]:
        msg = f"question gate failed for {p['task_id']}: {gate['fails']}"
        raise RuntimeError(msg)


def answer(ctx: StageContext) -> None:
    """The old model, as it was right after the task, answers the written questions (greedy, with confidences)."""
    p = ctx.params
    a = cast(Mapping[str, Any], p["answer"])
    task_id, k = str(p["task_id"]), int(cast(int, p["task_index"]))
    rows = list(read_jsonl(ctx.input_dir("questions") / "questions.jsonl"))
    mine = rows[ctx.rank :: ctx.world_size]
    out = ctx.out_dir / f"answers_{ctx.rank}.jsonl"
    done = _done_ids(out)
    todo = [r for r in mine if r["id"] not in done]
    model = build_model(cast(Mapping[str, Any], p["old_model"]), device=_device(ctx))
    model.load()
    schedule = TaskSchedule(
        task_ids=tuple(str(t) for t in cast(Sequence[str], p["task_ids"])), first_index=int(cast(int, p["first_index"]))
    )
    method = build_cl_method(cast(Mapping[str, Any], p["cl_method"]), model, schedule)
    old = ctx.input_dir("old_state")
    method.load_state(state_dir(old) if state_dir(old).is_dir() else old)
    limit = method.generation_batch_size
    bs = int(a["batch_size"]) if limit is None else min(int(a["batch_size"]), limit)
    config = GenerationConfig(max_new_tokens=int(a["max_new_tokens"]), return_logprobs=True)
    with method.inference(k if a["give_task_id"] else None):
        for b in range(0, len(todo), bs):
            batch = todo[b : b + bs]
            preds = model.generate([_gen_row(r, task_id) for r in batch], config)
            records = []
            for r, pred in zip(batch, preds, strict=True):
                closed = not pred.truncated
                n_tok = None if pred.num_tokens is None else pred.num_tokens - (1 if closed else 0)
                records.append(
                    dict(r)
                    | {
                        "answer": pred.text.strip(),
                        "answer_logprob": pred.mean_logprob,
                        "answer_tokens": n_tok,
                        "closed": closed,
                        "truncated": pred.truncated,
                    }
                )
            _append(out, records)
            if (b // bs) % 100 == 0:
                logger.info("answer %s rank %d: %d/%d", task_id, ctx.rank, b + len(batch), len(todo))


def collect(ctx: StageContext) -> None:
    """Check the answers (options, labels, cut answers); the task's bequest."""
    info = _read_json(ctx.input_dir("task_info") / "task.json")
    expected = sum(1 for _ in read_jsonl(ctx.input_dir("questions") / "questions.jsonl"))
    answers = _merge_ranked(ctx.input_dir("answer"), "answers")
    if len(answers) != expected:
        msg = f"{len(answers)} answers for {expected} questions"
        raise RuntimeError(msg)
    labels = set(info["label_rows"]) if info["closed_set"] else None
    kept, summary = collect_answers(answers, labels)
    write_jsonl(ctx.out_dir / "collected.jsonl", kept)
    _write_json(ctx.out_dir / "summary.json", summary)
    _write_json(ctx.out_dir / "task.json", {k: v for k, v in info.items() if k != "label_images"})
    logger.info("collect %s: %s", info["task_id"], summary)


def reference_task_name(task_id: str) -> str:
    task = get_task(task_id)
    folder = getattr(getattr(task, "spec", None), "folder", None)
    return str(folder) if folder else task.title


def memory_source(ctx: StageContext, i: int, task: TaskBequest, sel: Mapping[str, Any], m0: int) -> TaskMemorySource:
    """Old task ``i``'s data for its stored rows: its rows, its training images and their pool candidates."""
    data = get_task(task.task_id)
    train, test = data.rows(Split.TRAIN), data.rows(Split.TEST)
    images = [str(x) for x in _read_json(ctx.input_dir(f"task_info_{i}") / "images.json")]
    z = np.load(ctx.input_dir(f"coverage_{i}") / "coverage.npz")
    paths = align_paths([str(x) for x in z["paths"]], images)
    candidates, _ = image_candidates(
        paths,
        z["pool_keys"],
        z["cos"],
        t=float(sel["near_copy"]),
        cap=int(sel["per_image"]),
        rule=sel["rule"],
        s_self=z["s_self"],
    )
    stored = by_task(_read_json(ctx.input_dir(f"memory_{i}") / "stored.json"), task.index)
    anchors = ordered(eligible_rows(train, test), DRAWS["A"], task.index, m0)
    want = [(str(train[j].image), train[j].question) for j in anchors]
    have = [(str(r["image"]), str(r["question"])) for r in stored[: len(anchors)]]
    if want != have:
        msg = f"{task.task_id}: the anchors are not the first rows of the draw-A stage"
        raise RuntimeError(msg)
    return TaskMemorySource(train=train, test=test, paths=paths, candidates=candidates)


def swap_rows(ctx: StageContext) -> None:
    """The new model's training rows for the old tasks, from their bequests (and stored real rows, when asked)."""
    p = ctx.params
    r = cast(Mapping[str, Any], p["rows"])
    sel = cast(Mapping[str, Any], p["selection"])
    n_old = int(cast(int, p["old_tasks"]))
    with_memory = bool(r["budget"] or r["m0"] or r["real_share"])
    tasks = []
    for i in range(n_old):
        d = ctx.input_dir(f"bequest_{i}")
        info = _read_json(d / "task.json")
        tasks.append(
            TaskBequest(
                index=int(info["task_index"]),
                task_id=str(info["task_id"]),
                answers=list(read_jsonl(d / "collected.jsonl")),
                closed_set=bool(info["closed_set"]),
                label_rows=info.get("label_rows", {}),
                name=reference_task_name(str(info["task_id"])) if with_memory else "",
            )
        )
    memory = [memory_source(ctx, i, task, sel, int(r["m0"])) for i, task in enumerate(tasks)] if with_memory else None
    stored: list[list[Row]] = []
    rows, summary = build_training_list(
        tasks,
        total=int(cast(int, p["total_rows"])),
        k_min=int(sel["k_min"]),
        seed=int(r["seed"]),
        confidence_filter=bool(r["confidence_filter"]),
        label_balance=bool(r["label_balance"]),
        max_real_repeats=int(r["max_real_repeats"]),
        memory=memory,
        budget=int(r["budget"]),
        m0=int(r["m0"]),
        real_share=float(r["real_share"]),
        stored_out=stored,
    )
    for task, mine in zip(tasks, stored or [[] for _ in tasks], strict=True):
        save_rows(ctx.out_dir / "rows" / f"{task.index}.jsonl", [x for x in rows if x.task == task.task_id])
        if memory is not None:
            save_rows(ctx.out_dir / "memory" / f"{task.index}.jsonl", mine)
    save_rows(ctx.out_dir / "rows" / "all.jsonl", rows)
    plan = cast(Mapping[str, Any] | None, p.get("swap_plan"))
    if plan is not None:
        steps = plan.get("lora_steps")
        if steps == "one_pass":
            steps = -(-len(rows) // int(plan["lora_batch"]))
        training = SwapTraining(
            passes_per_row=None if plan.get("passes") is None else float(plan["passes"]),
            lora_steps=None if steps is None else int(steps),
            rows=len(rows),
        )
        write_training(ctx.out_dir, training)
        summary["training"] = training.model_dump(mode="json", exclude_none=True)
    _write_json(ctx.out_dir / "summary.json", summary)
    logger.info("swap rows: %d rows, unfilled %d", summary["rows"], summary["rows_unfilled"])
