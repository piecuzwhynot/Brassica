"""Tokenizers.

Phase 1 uses a character-level tokenizer: zero dependencies, and every
failure is easy to see (you can literally read the token list).

Phase 2 uses a BPE tokenizer trained on OUR OWN corpus. It is not a
pretrained artifact from somebody else -- the merges are learned from the
TinyStories text we download.
"""
from __future__ import annotations

import json


class CharTokenizer:
    """One character = one integer. Vocab = sorted set of characters in the text."""

    kind = "char"

    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        out = []
        for ch in s:
            idx = self.stoi.get(ch)
            if idx is not None:
                out.append(idx)
        return out

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "char", "chars": self.chars}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        assert obj["type"] == "char", obj.get("type")
        return cls(obj["chars"])


class BPETokenizer:
    """Byte-level BPE trained on our corpus with the tokenizers library.

    Byte-level means any UTF-8 text can be encoded (no <unk>), which matters
    when we later switch to Chinese data.
    """

    kind = "bpe"

    def __init__(self, path: str):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(path)
        self.path = path
        self._vocab_size = self.tok.get_vocab_size()
        self.eot_id = self.tok.token_to_id("<|endoftext|>")

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, s: str) -> list[int]:
        return self.tok.encode(s).ids

    def decode(self, ids) -> str:
        return self.tok.decode([int(i) for i in ids])


def load_tokenizer(path: str):
    """Load either tokenizer type from disk.

    Char tokenizers are plain JSON with a top-level "type": "char".
    BPE tokenizers are HuggingFace tokenizers files and have no such key.
    We inspect the content instead of trusting the file extension, because
    both are saved as .json.
    """
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and obj.get("type") == "char":
            return CharTokenizer.load(path)
    return BPETokenizer(path)
