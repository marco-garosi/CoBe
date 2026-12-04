"""Prepare MMBench dev EN from the Hub's parquet file (run once; the benchmark then reads the prepared folder)."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cobe.benchmarks.scoring.heldout import TRAINING_BENCHMARKS, canonical, overlaps

logger = logging.getLogger(__name__)

LETTERS = "ABCD"
SUFFIX = "Answer with the option's letter from the given choices directly."
SOURCE = "HuggingFaceM4/MMBench"
REVISION = "215b79e126bea0777a489683f239edd0a6012a8a"


def present(value: object) -> bool:
    """True if a parquet cell holds a value (not missing, empty, ``"nan"`` or ``"None"``)."""
    return value is not None and str(value).strip() not in ("", "nan", "None")


def mmbench_prompt(row: Mapping[str, Any]) -> str:
    """LLaVA-1.5's official MMBench prompt (``--single-pred-prompt``)."""
    parts = []
    if present(row.get("hint")):
        parts.append(str(row["hint"]))
    parts.append(str(row["question"]))
    parts.extend(f"{c}. {row[c]}" for c in LETTERS if present(row.get(c)))
    parts.append(SUFFIX)
    return "\n".join(parts)


def image_ext(data: bytes) -> str:
    """File extension from an image's magic bytes (jpg, png, gif, webp)."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"GIF8":
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    msg = f"unknown image format, magic {data[:12]!r}"
    raise ValueError(msg)


def read_table(path: Path, columns: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Rows of a parquet file (``pyarrow``) or of a JSON list of row objects."""
    if path.suffix == ".json":
        rows: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        return rows
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=list(columns) if columns is not None else None)
    out: list[dict[str, Any]] = table.to_pylist()
    return out


def group_sources(rows: Sequence[Mapping[str, Any]]) -> dict[int, str]:
    """Question group -> source dataset (the first row of each group in file order)."""
    by_group: dict[int, str] = {}
    for row in rows:
        by_group.setdefault(int(row["index"]) % 1_000_000, str(row["source"]))
    return by_group


def exclusions(sources: Mapping[int, str]) -> dict[str, list[int]]:
    """Training benchmark -> sorted question groups whose source dataset overlaps it."""
    return {
        bench: sorted(g for g, s in sources.items() if overlaps({canonical(s)})[bench]) for bench in TRAINING_BENCHMARKS
    }


def _dump(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def prepare_mmbench(parquet: Path, out: Path) -> dict[str, Any]:
    """Write the prepared MMBench folder."""
    rows = read_table(parquet)
    (out / "images").mkdir(parents=True, exist_ok=True)
    questions: list[dict[str, str]] = []
    gt: dict[str, dict[str, Any]] = {}
    image_of: dict[int, str] = {}
    image_hash: dict[int, str] = {}
    for row in sorted(rows, key=lambda r: int(r["index"])):
        idx = int(row["index"])
        group, rotation = idx % 1_000_000, idx // 1_000_000
        data = base64.b64decode(row["image"])
        digest = hashlib.sha256(data).hexdigest()
        if group not in image_of:
            name = f"images/{group}.{image_ext(data)}"
            (out / name).write_bytes(data)
            image_of[group], image_hash[group] = name, digest
        elif image_hash[group] != digest:
            name = f"images/{idx}.{image_ext(data)}"
            (out / name).write_bytes(data)
            image_of[idx] = name
        n_options = sum(present(row.get(c)) for c in LETTERS)
        if row["answer"] not in LETTERS[:n_options]:
            msg = f"row {idx}: answer {row['answer']!r} outside its {n_options} options"
            raise ValueError(msg)
        questions.append(
            {"question_id": str(idx), "image": image_of.get(idx, image_of[group]), "text": mmbench_prompt(row)}
        )
        gt[str(idx)] = {
            "answer": row["answer"],
            "group": group,
            "rotation": rotation,
            "n_options": n_options,
            "options": {c: str(row[c]) for c in LETTERS[:n_options]},
            "category": row["category"],
            "l2_category": row["l2-category"],
            "source": row["source"],
        }
    excluded = exclusions(group_sources(rows))
    _dump(out / "mmbench_dev_en.json", questions)
    _dump(out / "mmbench_dev_en_gt.json", gt)
    (out / "mmbench_exclude.json").write_text(json.dumps(excluded) + "\n", encoding="utf-8")
    info = {
        "source": SOURCE,
        "revision": REVISION,
        "split": "validation (dev EN)",
        "parquet_sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
        "rows": len(questions),
        "questions": len({v["group"] for v in gt.values()}),
        "rows_per_question": dict(Counter(Counter(v["group"] for v in gt.values()).values())),
        "images": len(list((out / "images").iterdir())),
        "prompt_suffix": SUFFIX,
        "excluded_groups": {b: len(v) for b, v in excluded.items()},
    }
    (out / "prep.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    logger.info("prepared MMBench: %d rows, %d questions -> %s", info["rows"], info["questions"], out)
    return info


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Prepare MMBench dev EN (question file, ground truth, images)")
    parser.add_argument("--parquet", type=Path, required=True, help="validation parquet of HuggingFaceM4/MMBench")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prepare_mmbench(args.parquet, args.out)


if __name__ == "__main__":
    main()
