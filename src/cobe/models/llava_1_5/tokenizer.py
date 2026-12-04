from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

from sentencepiece import SentencePieceProcessor
from tokenizers import AddedToken, Tokenizer, decoders, normalizers
from tokenizers.models import BPE

SPIECE_UNDERLINE = "▁"
SPECIAL_TOKENS = ("<unk>", "<s>", "</s>")


def legacy_merges(pieces: Sequence[str], scores: Sequence[float]) -> list[tuple[str, str]]:
    """BPE merges of a SentencePiece vocabulary, in transformers 4.31's order (``SentencePieceExtractor.extract``)."""
    vocab = {piece: i for i, piece in enumerate(pieces)}
    merges: list[tuple[str, str, float]] = []
    for piece, score in zip(pieces, scores, strict=True):
        local = [
            (piece[:k], piece[k:], score) for k in range(1, len(piece)) if piece[:k] in vocab and piece[k:] in vocab
        ]
        local.sort(key=lambda m: (vocab[m[0]], vocab[m[1]]))
        merges.extend(local)
    merges.sort(key=lambda m: m[2], reverse=True)
    return [(left, right) for left, right, _ in merges]


class LlavaTokenizer:
    unk_id = 0
    bos_id = 1
    eos_id = 2

    def __init__(self, model_file: str | Path) -> None:
        self.model_file = Path(model_file)
        self.sp = SentencePieceProcessor(model_file=str(self.model_file))
        self.vocab_size = int(self.sp.get_piece_size())

    @property
    def pad_id(self) -> int:
        return self.unk_id

    @cached_property
    def fast(self) -> Tokenizer:
        """The training tokenizer (transformers 4.31 ``LlamaConverter`` output), without the BOS post-processor."""
        pieces = [self.sp.id_to_piece(i) for i in range(self.vocab_size)]
        scores = [0.0, 0.0, 0.0] + [float(self.sp.get_score(i)) for i in range(3, self.vocab_size)]
        names = list(SPECIAL_TOKENS) + pieces[3:]
        vocab = {piece: i for i, piece in enumerate(names)}
        tok = Tokenizer(BPE(vocab, legacy_merges(names, scores), unk_token="<unk>", fuse_unk=True, byte_fallback=True))
        tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIAL_TOKENS])
        tok.normalizer = normalizers.Sequence(
            [normalizers.Prepend(prepend=SPIECE_UNDERLINE), normalizers.Replace(pattern=" ", content=SPIECE_UNDERLINE)]
        )
        steps = [decoders.Replace(SPIECE_UNDERLINE, " "), decoders.ByteFallback(), decoders.Fuse()]
        tok.decoder = decoders.Sequence([*steps, decoders.Strip(" ", 1, 0)])
        return tok

    def encode_train(self, text: str, add_bos: bool = True) -> list[int]:
        ids = list(self.fast.encode(text, add_special_tokens=False).ids)
        return [self.bos_id, *ids] if add_bos else ids

    def encode_infer(self, text: str, add_bos: bool = True) -> list[int]:
        text = SPIECE_UNDERLINE + text.replace(SPIECE_UNDERLINE, " ")
        ids = [self.bos_id] if add_bos else []
        for segment, special in self._split_special(text):
            if special:
                ids.append(SPECIAL_TOKENS.index(segment))
                continue
            for piece in self._sp_pieces(segment):
                ids.append(int(self.sp.piece_to_id(piece)))
        return ids

    @staticmethod
    def _split_special(text: str) -> list[tuple[str, bool]]:
        """Split on the special tokens (leftmost, longest match first), dropping empty pieces."""
        out: list[tuple[str, bool]] = []
        start = i = 0
        while i < len(text):
            match = next((t for t in sorted(SPECIAL_TOKENS, key=len, reverse=True) if text.startswith(t, i)), None)
            if match is None:
                i += 1
                continue
            if i > start:
                out.append((text[start:i], False))
            out.append((match, True))
            i += len(match)
            start = i
        if start < len(text):
            out.append((text[start:], False))
        return out

    def _sp_pieces(self, text: str) -> list[str]:
        """``LlamaTokenizer._tokenize`` with ``legacy=False`` (transformers 4.31)."""
        is_first = text.startswith(SPIECE_UNDERLINE)
        if is_first:
            text = text[1:]
        pieces: list[str] = list(self.sp.encode(text, out_type=str))
        if not is_first and not text.startswith(" ") and pieces and pieces[0].startswith(SPIECE_UNDERLINE):
            pieces = ([pieces[0][1:]] if len(pieces[0]) > 1 else []) + pieces[1:]
        return pieces

    def decode(self, ids: Sequence[int]) -> str:
        keep = [int(i) for i in ids if 3 <= int(i) < self.vocab_size]
        text: str = self.sp.decode([self.sp.id_to_piece(i) for i in keep])
        return text
