"""Prepare MMStar from the Hub's parquet file, with each question's datasets of origin for the clean subsets."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cobe.benchmarks.mmbench.prepare import image_ext, read_table
from cobe.benchmarks.scoring.heldout import TRAINING_BENCHMARKS, canonical, overlaps

logger = logging.getLogger(__name__)

LETTERS = "ABCD"
SUFFIX = "Answer with the option's letter from the given choices directly."

TextKey = tuple[str, tuple[str, ...] | None]


def norm_words(text: object) -> str:
    """Lower-case, every run of non-word characters replaced by one space, stripped (text matching)."""
    return re.sub(r"\W+", " ", str(text or "").lower()).strip()


def mmstar_options(question: str) -> dict[str, str]:
    """Letter -> option text, from MMStar's two layouts."""
    match = re.search(r"\nChoices:\s*\n(.*)$", question, re.DOTALL)
    if match:
        return {a: t.strip() for a, t in re.findall(r"^\(([A-D])\)\s*(.*)$", match.group(1), re.MULTILINE)}
    match = re.search(r"Options:\s*(.*)$", question, re.DOTALL)
    if match:
        parts = re.split(r"(?:^|,\s*)([A-D]):\s*", match.group(1).strip())
        return {parts[i]: parts[i + 1].strip().rstrip(".").rstrip(",").strip() for i in range(1, len(parts) - 1, 2)}
    return {}


def mmstar_prompt(question: str, options: Mapping[str, str]) -> str:
    """MMStar's question in the MMBench layout: stem, one ``"X. option"`` line per option, then the instruction."""
    if not options:
        return f"{question}\n{SUFFIX}"
    stem = question.split("Question:", 1)[1] if "Question:" in question else question
    stem = re.split(r"\n(?:Choices|Options):", stem)[0].strip()
    return "\n".join([stem] + [f"{c}. {options[c]}" for c in LETTERS if c in options] + [SUFFIX])


def mmbench_text_sources(rows: Sequence[Mapping[str, Any]]) -> dict[TextKey, set[str]]:
    """``(normalised question, sorted normalised options | None)`` -> MMBench sources with that text."""
    by_text: dict[TextKey, set[str]] = defaultdict(set)
    for row in rows:
        opts = tuple(sorted(norm_words(row.get(c)) for c in LETTERS if row.get(c) not in (None, "", "nan")))
        by_text[(norm_words(row["question"]), opts)].add(str(row["source"]))
        by_text[(norm_words(row["question"]), None)].add(str(row["source"]))
    return by_text


def mathvista_sources(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
    """Normalised MathVista question -> its ``metadata.source`` values."""
    out: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        meta = row["metadata"] if isinstance(row["metadata"], dict) else json.loads(row["metadata"])
        out[norm_words(row["question"])].add(str(meta["source"]))
    return out


def mmstar_origins(
    row: Mapping[str, Any], mathvista: Mapping[str, set[str]], mmbench: Mapping[TextKey, set[str]]
) -> set[str]:
    """Canonical datasets of origin of one MMStar question (``"MathVista?"`` / ``"MMBench?"`` when unmatched)."""
    source = str(row["meta_info"]["source"])
    question = str(row["question"])
    if source == "MathVista":
        body = question.split("Question:", 1)[1] if "Question:" in question else question
        key = norm_words(re.split(r"\n(?:Choices|Options):", body)[0])
        hits = mathvista.get(key) or {
            s for k, v in mathvista.items() if k.startswith(key[:60]) or key.startswith(k[:60]) for s in v
        }
        return {canonical(s) for s in hits} or {"MathVista?"}
    if source == "MMBench":
        stem = re.split(r"\nOptions:", question)[0]
        opts = tuple(sorted(norm_words(t) for t in mmstar_options(question).values()))
        found = mmbench.get((norm_words(stem), opts)) or mmbench.get((norm_words(stem), None))
        if not found:
            found = {s for (k, o), v in mmbench.items() if o is None and k and norm_words(stem).endswith(k) for s in v}
        return {canonical(s) for s in found} or {"MMBench?"}
    return {canonical(source)}


def _dump(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_mmstar(mmstar: Path, mathvista: Path, mmbench: Path, out: Path) -> dict[str, Any]:
    """Write the prepared MMStar folder."""
    mv = mathvista_sources(read_table(mathvista, ["question", "metadata"]))
    mb = mmbench_text_sources(read_table(mmbench, ["index", "question", "hint", "A", "B", "C", "D", "source"]))
    (out / "images").mkdir(parents=True, exist_ok=True)
    questions: list[dict[str, str]] = []
    gt: dict[str, dict[str, Any]] = {}
    for row in read_table(mmstar):
        image = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
        name = f"images/{row['index']}.{image_ext(image)}"
        (out / name).write_bytes(image)
        qid = str(row["index"])
        origins = mmstar_origins(row, mv, mb)
        gt[qid] = {
            "answer": row["answer"],
            "options": mmstar_options(row["question"]),
            "category": row["category"],
            "l2_category": row["l2_category"],
            "source": row["meta_info"]["source"],
            "origin": sorted(origins),
            "overlaps": overlaps(origins),
        }
        questions.append(
            {"question_id": qid, "image": name, "text": mmstar_prompt(row["question"], gt[qid]["options"])}
        )
    _dump(out / "gt.json", gt)
    for bench in (*TRAINING_BENCHMARKS, "all"):
        keep = [q for q in questions if bench == "all" or not gt[q["question_id"]]["overlaps"][bench]]
        _dump(out / f"questions_{bench}.json", keep)
    info = {
        "questions": len(questions),
        "unmatched": dict(Counter(o for g in gt.values() for o in g["origin"] if o in ("MathVista?", "MMBench?"))),
        "no_options_parsed": sum(not g["options"] for g in gt.values()),
        "kept": {b: sum(not g["overlaps"][b] for g in gt.values()) for b in TRAINING_BENCHMARKS},
        "sha256": {"mmstar": _sha(mmstar), "mathvista": _sha(mathvista), "mmbench": _sha(mmbench)},
    }
    (out / "prep.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    logger.info("prepared MMStar: %d questions, kept %s -> %s", info["questions"], info["kept"], out)
    return info


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Prepare MMStar (questions, ground truth with origins, images)")
    parser.add_argument("--mmstar", type=Path, required=True)
    parser.add_argument("--mathvista", type=Path, required=True)
    parser.add_argument("--mmbench", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prepare_mmstar(args.mmstar, args.mathvista, args.mmbench, args.out)


if __name__ == "__main__":
    main()
