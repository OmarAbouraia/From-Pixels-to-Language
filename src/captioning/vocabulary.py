"""Caption text processing and word-level vocabulary for Milestone 2 captioning.

This module turns raw CUB caption text into token IDs and back. It has no
PyTorch dependency so that it can be used by the dataset, the decoder,
inference, and evaluation alike.

Conventions (proposed, pending team confirmation; change them here only):

* Special tokens and fixed IDs: ``<PAD>=0``, ``<UNK>=1``, ``<START>=2``,
  ``<END>=3``.
* Tokenizer "Candidate A" from
  ``Notebooks/Experiments/phase2_caption_preprocessing.ipynb``: lowercase,
  trim and collapse whitespace, map the curly apostrophe (U+2019) to a
  straight apostrophe, keep apostrophe contractions together, split
  hyphenated words at the hyphen, and emit every punctuation mark as its own
  token.
* ``min_freq=5`` and ``max_len=40``. ``max_len`` counts ``<START>`` and
  ``<END>``, so at most 38 word tokens are kept.
* The vocabulary must be built from training-split captions only.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Special tokens. Their position in SPECIAL_TOKENS is their ID.
# ---------------------------------------------------------------------------

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
START_TOKEN = "<START>"
END_TOKEN = "<END>"

PAD_ID = 0
UNK_ID = 1
START_ID = 2
END_ID = 3

SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, UNK_TOKEN, START_TOKEN, END_TOKEN)

# ---------------------------------------------------------------------------
# Defaults and versioning.
# ---------------------------------------------------------------------------

DEFAULT_MIN_FREQ = 5
DEFAULT_MAX_LEN = 40  # includes <START> and <END>

# Bump this whenever normalize_caption() or tokenize() changes behaviour, so a
# vocabulary saved with the old rules cannot be loaded silently.
# v1: notebook Candidate A as-is (curly and straight apostrophes distinct).
# v2: curly apostrophe normalized to a straight apostrophe.
TOKENIZER_VERSION = "candidate_a_v2"
VOCAB_FORMAT_VERSION = 1

_WHITESPACE_PATTERN = re.compile(r"\s+")
_CURLY_APOSTROPHE = "’"
# Notebook Candidate A: a word (letters, digits, underscore) optionally joined
# to more word characters by an apostrophe, or any single character that is
# neither a word character nor whitespace (punctuation). Curly apostrophes are
# already mapped to "'" by normalize_caption().
_TOKEN_PATTERN = re.compile(r"\w+(?:'\w+)*|[^\w\s]")


# ---------------------------------------------------------------------------
# Text processing.
# ---------------------------------------------------------------------------


def split_captions(description: str) -> list[str]:
    """Split a CUB ``description`` field into its individual captions.

    Each caption is on its own line. Empty and whitespace-only lines are
    dropped. The kept lines are otherwise returned unchanged, so they can also
    serve as raw evaluation references.

    Args:
        description: Newline-separated caption text for one image.

    Returns:
        The non-empty caption lines, in their original order.

    Raises:
        TypeError: If ``description`` is not a string.
    """
    if not isinstance(description, str):
        raise TypeError(
            f"description must be a str, got {type(description).__name__}."
        )
    return [line for line in description.splitlines() if line.strip()]


def normalize_caption(text: str) -> str:
    """Lowercase a caption, trim it, and collapse internal whitespace.

    The curly apostrophe (U+2019) is replaced with a straight apostrophe so
    that, for example, ``bird’s`` and ``bird's`` become the same token. Other
    punctuation is kept unchanged.

    Args:
        text: One raw caption.

    Returns:
        The normalized caption.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}.")
    text = text.replace(_CURLY_APOSTROPHE, "'")
    return _WHITESPACE_PATTERN.sub(" ", text.strip()).lower()


def tokenize(text: str) -> list[str]:
    """Normalize a caption and split it into Candidate A tokens.

    Example:
        >>> tokenize("A bird's red-blue beak!")
        ['a', "bird's", 'red', '-', 'blue', 'beak', '!']

    Args:
        text: One raw caption.

    Returns:
        The list of word and punctuation tokens. An empty caption gives ``[]``.
    """
    return _TOKEN_PATTERN.findall(normalize_caption(text))


# ---------------------------------------------------------------------------
# Vocabulary.
# ---------------------------------------------------------------------------


def _validate_max_len(max_len: int) -> None:
    if isinstance(max_len, bool) or not isinstance(max_len, int):
        raise TypeError("max_len must be an int.")
    if max_len < 2:
        raise ValueError("max_len must be at least 2 to hold <START> and <END>.")


def _validate_min_freq(min_freq: int) -> None:
    if isinstance(min_freq, bool) or not isinstance(min_freq, int):
        raise TypeError("min_freq must be an int.")
    if min_freq < 1:
        raise ValueError("min_freq must be at least 1.")


class Vocabulary:
    """Word-level mapping between caption tokens and integer IDs.

    IDs ``0..3`` are always the special tokens in ``SPECIAL_TOKENS``. Regular
    tokens follow in a deterministic order: frequency descending, then
    alphabetical. Use :meth:`build` to create a vocabulary from captions and
    :meth:`load` to restore a saved one.

    Attributes:
        min_freq: Minimum count a token needed to be included.
        max_len: Default total sequence length for :meth:`encode`, including
            ``<START>`` and ``<END>``.
        tokenizer_version: Version of the text rules the vocabulary was built
            with.
    """

    def __init__(
        self,
        tokens: Sequence[str] = (),
        min_freq: int = DEFAULT_MIN_FREQ,
        max_len: int = DEFAULT_MAX_LEN,
        tokenizer_version: str = TOKENIZER_VERSION,
    ) -> None:
        """Create a vocabulary from an already ordered list of regular tokens.

        Args:
            tokens: Regular (non-special) tokens in ID order. They receive IDs
                starting at ``len(SPECIAL_TOKENS)``.
            min_freq: Recorded as metadata.
            max_len: Default maximum sequence length for :meth:`encode`.
            tokenizer_version: Recorded as metadata.

        Raises:
            ValueError: If ``tokens`` contains duplicates or special tokens.
        """
        _validate_min_freq(min_freq)
        _validate_max_len(max_len)

        tokens = list(tokens)
        if any(not isinstance(token, str) or not token for token in tokens):
            raise ValueError("Every token must be a non-empty string.")
        if len(tokens) != len(set(tokens)):
            raise ValueError("Tokens must be unique.")
        reserved = set(SPECIAL_TOKENS).intersection(tokens)
        if reserved:
            raise ValueError(f"Tokens must not include special tokens: {sorted(reserved)}")

        self.min_freq = min_freq
        self.max_len = max_len
        self.tokenizer_version = tokenizer_version

        self._itos: tuple[str, ...] = SPECIAL_TOKENS + tuple(tokens)
        self._stoi: dict[str, int] = {token: index for index, token in enumerate(self._itos)}

    # -- construction -------------------------------------------------------

    @classmethod
    def build(
        cls,
        captions: Iterable[str],
        min_freq: int = DEFAULT_MIN_FREQ,
        max_len: int = DEFAULT_MAX_LEN,
    ) -> "Vocabulary":
        """Build a vocabulary by counting tokens in ``captions``.

        Pass training-split captions only, so that validation and test
        captions do not influence the vocabulary.

        Args:
            captions: Raw caption strings (one caption each, not whole
                ``description`` fields).
            min_freq: Tokens seen fewer times than this map to ``<UNK>``.
            max_len: Default maximum sequence length stored with the vocabulary.

        Returns:
            A new :class:`Vocabulary`. The result does not depend on the
            order of ``captions``.
        """
        _validate_min_freq(min_freq)
        _validate_max_len(max_len)

        counts: Counter[str] = Counter()
        for caption in captions:
            counts.update(tokenize(caption))

        kept = [token for token, count in counts.items() if count >= min_freq]
        kept.sort(key=lambda token: (-counts[token], token))
        return cls(kept, min_freq=min_freq, max_len=max_len)

    # -- lookups ------------------------------------------------------------

    @property
    def stoi(self) -> Mapping[str, int]:
        """Read-only token-to-ID mapping."""
        return MappingProxyType(self._stoi)

    @property
    def itos(self) -> tuple[str, ...]:
        """Tokens indexed by ID (``itos[i]`` is the token with ID ``i``)."""
        return self._itos

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    @property
    def start_id(self) -> int:
        return START_ID

    @property
    def end_id(self) -> int:
        return END_ID

    def __len__(self) -> int:
        """Total number of IDs, special tokens included."""
        return len(self._itos)

    def __contains__(self, token: object) -> bool:
        return token in self._stoi

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vocabulary):
            return NotImplemented
        return (
            self._itos == other._itos
            and self.min_freq == other.min_freq
            and self.max_len == other.max_len
            and self.tokenizer_version == other.tokenizer_version
        )

    __hash__ = None  # mutable metadata; not hashable

    def __repr__(self) -> str:
        return (
            f"Vocabulary(size={len(self)}, min_freq={self.min_freq}, "
            f"max_len={self.max_len}, tokenizer_version={self.tokenizer_version!r})"
        )

    # -- encoding and decoding ---------------------------------------------

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        """Convert a raw caption into token IDs framed by ``<START>``/``<END>``.

        Unknown tokens become ``<UNK>``. If the caption is too long, word
        tokens are truncated from the end, and ``<END>`` is always kept as the
        last ID. No padding is added; padding happens when batches are
        collated.

        Args:
            text: One raw caption.
            max_len: Maximum total length including ``<START>`` and ``<END>``.
                Defaults to ``self.max_len``.

        Returns:
            ``[START_ID, ...word IDs..., END_ID]`` with at most ``max_len``
            elements.
        """
        if max_len is None:
            max_len = self.max_len
        _validate_max_len(max_len)

        word_ids = [self._stoi.get(token, UNK_ID) for token in tokenize(text)]
        word_ids = word_ids[: max_len - 2]
        return [START_ID, *word_ids, END_ID]

    def decode(self, ids: Iterable[int], strip_special: bool = True) -> str:
        """Convert token IDs back into a space-separated caption.

        Decoding stops at the first ``<END>``. Tokens are joined with single
        spaces, so punctuation appears as separate tokens (for example
        ``"a bird flies ."``).

        Args:
            ids: Token IDs. Any integer-like values are accepted, including
                elements of a tensor.
            strip_special: If true, ``<PAD>``, ``<START>``, and ``<END>`` are
                omitted. ``<UNK>`` is kept, because it stands for a real word.
                If false, every token up to and including ``<END>`` is kept.

        Returns:
            The decoded caption.

        Raises:
            ValueError: If an ID is outside ``0..len(self) - 1``.
        """
        hidden = {PAD_ID, START_ID, END_ID} if strip_special else set()
        tokens: list[str] = []
        for raw_id in ids:
            token_id = int(raw_id)
            if not 0 <= token_id < len(self._itos):
                raise ValueError(
                    f"Token ID {token_id} is outside the vocabulary range "
                    f"[0, {len(self._itos) - 1}]."
                )
            if token_id not in hidden:
                tokens.append(self._itos[token_id])
            if token_id == END_ID:
                break
        return " ".join(tokens)

    # -- persistence --------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation including metadata."""
        return {
            "format_version": VOCAB_FORMAT_VERSION,
            "tokenizer_version": self.tokenizer_version,
            "min_freq": self.min_freq,
            "max_len": self.max_len,
            "vocab_size": len(self),
            "special_tokens": {token: index for index, token in enumerate(SPECIAL_TOKENS)},
            "itos": list(self._itos),
        }

    def save(self, path: str | Path) -> None:
        """Save the vocabulary and its metadata as UTF-8 JSON.

        Parent directories are created if needed.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Vocabulary":
        """Rebuild a vocabulary from :meth:`to_dict` output, validating it.

        Raises:
            ValueError: If the format or tokenizer version differs from this
                code, the special tokens do not match, or ``vocab_size`` does
                not equal the number of tokens.
        """
        required = {
            "format_version", "tokenizer_version", "min_freq",
            "max_len", "vocab_size", "special_tokens", "itos",
        }
        missing = required.difference(data)
        if missing:
            raise ValueError(f"Vocabulary data is missing key(s): {', '.join(sorted(missing))}")

        if data["format_version"] != VOCAB_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported vocabulary format_version {data['format_version']!r}; "
                f"expected {VOCAB_FORMAT_VERSION}."
            )
        if data["tokenizer_version"] != TOKENIZER_VERSION:
            raise ValueError(
                f"Vocabulary was built with tokenizer {data['tokenizer_version']!r}, "
                f"but this code uses {TOKENIZER_VERSION!r}. Rebuild the vocabulary."
            )

        expected_specials = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        if dict(data["special_tokens"]) != expected_specials:
            raise ValueError(
                f"Special tokens {data['special_tokens']!r} do not match {expected_specials!r}."
            )

        itos = list(data["itos"])
        if tuple(itos[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError("The first itos entries must be the special tokens in ID order.")
        if data["vocab_size"] != len(itos):
            raise ValueError(
                f"vocab_size {data['vocab_size']} does not match {len(itos)} itos entries."
            )

        return cls(
            itos[len(SPECIAL_TOKENS):],
            min_freq=data["min_freq"],
            max_len=data["max_len"],
            tokenizer_version=data["tokenizer_version"],
        )

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        """Load a vocabulary saved with :meth:`save`."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Vocabulary file must contain a JSON object: {path}")
        return cls.from_dict(data)
