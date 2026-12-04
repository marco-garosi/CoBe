"""Caption metrics as PRISM scores UCIT's captioning tasks (VizWiz captions, Flickr30k)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import ClassVar

from cobe.benchmarks.base import Scorer, ScoreResult
from cobe.benchmarks.scoring.matching import align, meta_int, meta_str_list
from cobe.data.rows import Prediction, Row

logger = logging.getLogger(__name__)

CAPTION_METRICS = ("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr")


def caption_metrics(references: Mapping[int, Sequence[str]], candidates: Mapping[int, str]) -> dict[str, float]:
    """Corpus-level caption metrics, each on the 0-100 scale."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    if set(references) != set(candidates):
        msg = "references and candidates must cover the same images"
        raise ValueError(msg)
    if not references:
        msg = "no captions to score"
        raise ValueError(msg)
    empty = [k for k, refs in references.items() if not refs]
    if empty:
        msg = f"{len(empty)} images have no reference caption, e.g. {empty[:3]}"
        raise ValueError(msg)
    gts = {k: [{"caption": c} for c in refs] for k, refs in references.items()}
    res = {k: [{"caption": candidates[k]}] for k in references}
    tokenizer = PTBTokenizer()
    gts_tok = tokenizer.tokenize(gts)
    res_tok = tokenizer.tokenize(res)
    logger.debug("tokenized %d images", len(gts_tok))
    bleu, _ = Bleu(4).compute_score(gts_tok, res_tok, verbose=0)
    meteor_scorer = Meteor()
    try:
        meteor, _ = meteor_scorer.compute_score(gts_tok, res_tok)
    finally:
        del meteor_scorer
    rouge, _ = Rouge().compute_score(gts_tok, res_tok)
    cider, _ = Cider().compute_score(gts_tok, res_tok)
    raw = [*bleu, meteor, rouge, cider]
    return {name: float(value * 100.0) for name, value in zip(CAPTION_METRICS, raw, strict=True)}


def caption_average(metrics: Mapping[str, float]) -> float:
    """The plain mean of the seven caption metrics (0-100 scale), summed in ``CAPTION_METRICS`` order."""
    values = [metrics[name] for name in CAPTION_METRICS]
    return sum(values) / len(values)


class CaptionScorer(Scorer):
    """UCIT caption score: mean of BLEU-1..4, METEOR, ROUGE-L and CIDEr against every reference caption."""

    version: ClassVar[str] = "1"

    def score(self, predictions: Sequence[Prediction], rows: Sequence[Row]) -> ScoreResult:
        """Score ``predictions`` against the rows' reference captions."""
        pairs = align(predictions, rows)
        references: dict[int, list[str]] = {}
        candidates: dict[int, str] = {}
        for row, pred in pairs:
            image_id = meta_int(row, "coco_image_id")
            if image_id in references:
                msg = f"rows of {row.task!r} share the caption image id {image_id}"
                raise ValueError(msg)
            references[image_id] = meta_str_list(row, "references")
            candidates[image_id] = pred.text
        metrics = caption_metrics(references, candidates)
        return ScoreResult(
            value=caption_average(metrics), metric="caption-average", details=metrics, num_rows=len(pairs)
        )
