"""Opt-in ``[[phrase]]`` marker parser, escape handling, punctuation splice, and span remapper.

Precedence contract inside ``encode_semantic``:
1. Resolve ``dynamicPrompts`` and upstream ``wildcard_provenance``.
2. Run ``parse_inline`` (with upstream wildcard spans protected as literal data).
3. Parse ``[[phrase]]`` markers on clean text while protecting upstream wildcard spans so
   a wildcard expanding to ``[[...]]`` stays literal text.
4. Expand markers left-to-right, splicing ``, <candidate>`` (omitting a trailing comma before
   ``,.;:!?``) and marking inserted candidate spans literal so ``(``, ``)``, ``:`` inside a
   candidate can never trigger inline weight syntax.
5. Remap existing ``inline`` and target spans monotonically, exposing separate ``phrase_span``
   and ``candidate_span`` offsets for ``Krea2TokenGuidance``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

OPEN_MARK = "[["
CLOSE_MARK = "]]"
ESC_OPEN = r"\[["
ESC_CLOSE = r"\]]"
STOP_PUNCT = (",", ".", ";", ":", "!", "?")


@dataclass(frozen=True)
class MarkerSpan:
    """One valid ``[[phrase]]`` marker in the stripped clean text."""

    index: int
    phrase: str
    start: int  # start offset in MarkerParseResult.clean_text
    end: int    # end offset in MarkerParseResult.clean_text (exclusive)


@dataclass(frozen=True)
class MarkerParseResult:
    clean_text: str
    markers: tuple[MarkerSpan, ...]
    warnings: tuple[str, ...]
    # Maps original input boundary -> clean_text boundary (for aligning upstream spans).
    boundary_map: tuple[int, ...]


@dataclass(frozen=True)
class AppliedExpansion:
    index: int
    phrase: str
    candidate: str
    phrase_span: tuple[int, int]     # in final expanded text
    candidate_span: tuple[int, int]  # inserted candidate characters only (excludes ", " prefix)
    inserted_span: tuple[int, int]   # full inserted text including ", " and optional trailing ","
    falls_back: bool


def _inside_protected(pos: int, protected: Sequence[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in protected)


def _overlaps_protected(start: int, end: int, protected: Sequence[tuple[int, int]]) -> bool:
    return any(start < pe and end > ps for ps, pe in protected)


def parse_markers(
    text: str,
    *,
    protected: Sequence[tuple[int, int]] = (),
    max_marked_phrases: int = 4,
    on_malformed: str = "warn_passthrough",
) -> MarkerParseResult:
    """Parse ``[[phrase]]`` markers and ``\\[[`` / ``\\]]`` escapes without mutating unmarked text.

    When ``text`` contains no marker or escape sequence, returns ``text`` unchanged with an
    identity boundary map and zero warnings (byte-exact pass-through).
    """
    if on_malformed not in ("warn_passthrough", "error"):
        raise ValueError(f"unsupported on_malformed={on_malformed!r}")
    if OPEN_MARK not in text and CLOSE_MARK not in text:
        return MarkerParseResult(
            clean_text=text,
            markers=(),
            warnings=(),
            boundary_map=tuple(range(len(text) + 1)),
        )

    out: list[str] = []
    markers: list[MarkerSpan] = []
    warnings: list[str] = []
    bmap: list[int] = [0] * (len(text) + 1)

    i = 0
    out_len = 0
    n = len(text)

    def emit(ch: str, src_start: int, src_end: int) -> None:
        nonlocal out_len
        if len(ch) == src_end - src_start:
            for offset, k in enumerate(range(src_start, src_end)):
                bmap[k] = out_len + offset
        else:
            for k in range(src_start, src_end):
                bmap[k] = out_len
        out.append(ch)
        out_len += len(ch)
        bmap[src_end] = out_len

    def handle_malformed(msg: str) -> None:
        if on_malformed == "error":
            raise ValueError(msg)
        warnings.append(msg)

    while i < n:
        bmap[i] = out_len
        # Escaped delimiters outside protected wildcard spans emit literal brackets.
        if not _inside_protected(i, protected):
            if text.startswith(ESC_OPEN, i):
                emit(OPEN_MARK, i, i + len(ESC_OPEN))
                i += len(ESC_OPEN)
                continue
            if text.startswith(ESC_CLOSE, i):
                emit(CLOSE_MARK, i, i + len(ESC_CLOSE))
                i += len(ESC_CLOSE)
                continue
            if text.startswith(OPEN_MARK, i):
                close_pos = text.find(CLOSE_MARK, i + 2)
                nested_pos = text.find(OPEN_MARK, i + 2)
                if close_pos == -1:
                    handle_malformed(f"unbalanced '{OPEN_MARK}' at offset {i}; passed through")
                    emit(OPEN_MARK, i, i + 2)
                    i += 2
                    continue
                if nested_pos != -1 and nested_pos < close_pos:
                    handle_malformed(f"nested '{OPEN_MARK}' at offset {nested_pos}; passed through")
                    emit(OPEN_MARK, i, i + 2)
                    i += 2
                    continue
                inner = text[i + 2 : close_pos]
                if _overlaps_protected(i, close_pos + 2, protected):
                    handle_malformed(f"marker at offset {i} overlaps protected wildcard span; passed through")
                    emit(text[i : close_pos + 2], i, close_pos + 2)
                    i = close_pos + 2
                    continue
                if not inner.strip():
                    handle_malformed(f"empty marker '{OPEN_MARK}{inner}{CLOSE_MARK}' at offset {i}; passed through")
                    emit(text[i : close_pos + 2], i, close_pos + 2)
                    i = close_pos + 2
                    continue
                if len(markers) >= max_marked_phrases:
                    handle_malformed(
                        f"exceeded max_marked_phrases={max_marked_phrases} at offset {i}; passed through"
                    )
                    emit(inner, i + 2, close_pos)
                    bmap[i] = out_len - len(inner)
                    bmap[i + 1] = bmap[i]
                    bmap[close_pos] = out_len
                    bmap[close_pos + 1] = out_len
                    bmap[close_pos + 2] = out_len
                    i = close_pos + 2
                    continue
                m_start = out_len
                bmap[i] = out_len
                bmap[i + 1] = out_len
                emit(inner, i + 2, close_pos)
                m_end = out_len
                bmap[close_pos] = out_len
                bmap[close_pos + 1] = out_len
                bmap[close_pos + 2] = out_len
                markers.append(MarkerSpan(index=len(markers), phrase=inner, start=m_start, end=m_end))
                i = close_pos + 2
                continue
            if text.startswith(CLOSE_MARK, i):
                handle_malformed(f"unmatched '{CLOSE_MARK}' at offset {i}; passed through")
                emit(CLOSE_MARK, i, i + 2)
                i += 2
                continue
        emit(text[i], i, i + 1)
        i += 1
    bmap[n] = out_len
    return MarkerParseResult(
        clean_text="".join(out),
        markers=tuple(markers),
        warnings=tuple(warnings),
        boundary_map=tuple(bmap),
    )


def splice_candidate(before: str, phrase: str, candidate: str, after: str) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """Exact punctuation rule from ``phrase_images.expanded``: ``… phrase, candidate, …``.

    Omits the trailing comma when ``after`` starts with ``,.;:!?``. Returns
    ``(new_text, candidate_span, inserted_span)`` where offsets index ``new_text``.
    """
    trailing = "" if after[:1] in STOP_PUNCT else ","
    prefix = ", "
    inserted = f"{prefix}{candidate}{trailing}"
    ins_start = len(before) + len(phrase)
    cand_start = ins_start + len(prefix)
    cand_end = cand_start + len(candidate)
    ins_end = ins_start + len(inserted)
    return f"{before}{phrase}{inserted}{after}", (cand_start, cand_end), (ins_start, ins_end)


def remap_spans(
    spans: Sequence[tuple[int, int]],
    insertions: Sequence[tuple[int, int]],
    *,
    expand_containing: bool = True,
) -> list[tuple[int, int]]:
    """Shift ``(start, end)`` spans across left-to-right ``(insert_at, length)`` edits.

    ``insertions`` must be sorted in ascending order of ``insert_at`` in the original
    clean-text coordinate frame.
    """
    out: list[tuple[int, int]] = []
    for s, e in spans:
        ns, ne = s, e
        for pos, length in insertions:
            if pos < s:
                ns += length
                ne += length
            elif pos == s:
                # Insertion at phrase end cannot equal start for non-empty spans;
                # keep empty spans anchored before the insertion.
                if expand_containing and s < e:
                    ne += length
                elif s < e:
                    ns += length
                    ne += length
            elif s < pos < e:
                ne += length
            elif pos == e and expand_containing:
                ne += length
        out.append((ns, ne))
    return out


def apply_expansions(
    clean_text: str,
    markers: Sequence[MarkerSpan],
    candidates: Sequence[str | None],
) -> tuple[str, tuple[AppliedExpansion, ...], tuple[tuple[int, int], ...]]:
    """Apply left-to-right marker expansions, returning text, metadata, and clean insertions."""
    if len(markers) != len(candidates):
        raise ValueError("markers and candidates length mismatch")
    parts: list[str] = []
    cursor = 0
    delta = 0
    applied: list[AppliedExpansion] = []
    insertions: list[tuple[int, int]] = []

    for m, cand in zip(markers, candidates):
        parts.append(clean_text[cursor : m.start])
        p_start = m.start + delta
        p_end = m.end + delta
        parts.append(m.phrase)
        if cand is None or not cand:
            applied.append(
                AppliedExpansion(
                    index=m.index,
                    phrase=m.phrase,
                    candidate="",
                    phrase_span=(p_start, p_end),
                    candidate_span=(p_end, p_end),
                    inserted_span=(p_end, p_end),
                    falls_back=True,
                )
            )
            cursor = m.end
            continue
        after_head = clean_text[m.end : m.end + 1]
        trailing = "" if after_head in STOP_PUNCT else ","
        prefix = ", "
        inserted = f"{prefix}{cand}{trailing}"
        parts.append(inserted)
        ins_start = p_end
        cand_start = ins_start + len(prefix)
        cand_end = cand_start + len(cand)
        ins_end = ins_start + len(inserted)
        insertions.append((m.end, len(inserted)))
        delta += len(inserted)
        applied.append(
            AppliedExpansion(
                index=m.index,
                phrase=m.phrase,
                candidate=cand,
                phrase_span=(p_start, p_end),
                candidate_span=(cand_start, cand_end),
                inserted_span=(ins_start, ins_end),
                falls_back=False,
            )
        )
        cursor = m.end

    parts.append(clean_text[cursor:])
    return "".join(parts), tuple(applied), tuple(insertions)
