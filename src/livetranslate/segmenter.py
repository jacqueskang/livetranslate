from __future__ import annotations

import re
from dataclasses import dataclass

from .asr import AsrSegment

# Short standalone utterances that are complete even without terminal punctuation
_COMPLETE_SHORT_REPLIES = {
    "yes", "no", "yeah", "yep", "nope", "okay", "ok", "sure", "right", "wait",
    "stop", "sorry", "thanks", "thank you", "please", "hello", "hi", "hey", "bye",
    "peace", "fine", "good", "great", "what", "why", "who", "where", "really", "wow",
    "oui", "non", "ouais", "merci", "pardon", "salut", "bonjour", "bonsoir",
    "attends", "d'accord", "voilà", "voila", "exact", "hein", "quoi", "super", "bien",
}

# Common abbreviations whose trailing dot does NOT end a sentence
_ABBREV_RE = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|st|jr|sr|vs|etc|fig|no|vol|mm|cm|km|kg|ml|m|mme|mlle|ste|av|bd|env|approx)"
    r"|\b[a-z]\.[a-z]"
    r"|\b[A-Z])\.$",
    re.IGNORECASE,
)

# Real sentence terminator (single '.' or '?' or '!', NOT '...' / '…' which ASR uses for cut-off clauses)
_SENT_END_RE = re.compile(r"((?<!\.)\.(?!\.)|[?!]+)(?=\s+|$)")
_TRAILING_ELLIPSIS_RE = re.compile(r"(?:\.\.\.+|…+)\s*$")
_WORD_NORM_RE = re.compile(r"[^\w']+", re.UNICODE)
_SUBTOKEN_RE = re.compile(r"[\w']+", re.UNICODE)


def _norm_word(word: str) -> str:
    return _WORD_NORM_RE.sub("", word.lower())


def _subtokens(text: str) -> list[str]:
    """Split text into normalized subtokens across both spaces and hyphens (e.g. ubérisation-là -> ['ubérisation', 'là'])."""
    return [m.group(0).lower() for m in _SUBTOKEN_RE.finditer(text)]


def strip_emitted_overlap(prev_tail: list[str], nxt: str) -> str:
    """Strip duplicated 0.35s audio-overlap prefix echoed from the end of the previous emitted sentence."""
    s = nxt.strip()
    if not prev_tail or not s:
        return s

    words = s.split()
    if not words:
        return s

    # Case 1: Leading 2-4 words match the tail subtokens of the previous emitted sentence
    # e.g. prev '...et de nous' -> nxt 'de nous suivre...' => 'suivre...'
    norm_words = [_norm_word(w) for w in words]
    max_k = min(4, len(prev_tail), len(words) - 1)
    for k in range(max_k, 1, -1):
        if prev_tail[-k:] == norm_words[:k] and all(norm_words[:k]):
            rest = " ".join(words[k:]).strip(" ,;:-")
            if rest:
                return rest

    # Case 2: Single dangling overlap word ending with sentence punctuation (e.g. prev '...ubérisation-là.' -> nxt 'là. Airbnb...')
    if len(words) >= 2 and words[0][-1] in ".?!…," and norm_words[0] and norm_words[0] == prev_tail[-1]:
        rest = " ".join(words[1:]).strip()
        if rest:
            return rest

    return s


def dedup_join(prev: str, nxt: str) -> str:
    """Join two consecutive ASR chunks while removing 1-5 duplicated boundary overlap words."""
    a = prev.strip()
    b = nxt.strip()
    if not a:
        return b
    if not b:
        return a

    w1 = a.split()
    w2 = b.split()
    n1 = [_norm_word(w) for w in w1]
    n2 = [_norm_word(w) for w in w2]

    max_k = min(5, len(w1), len(w2))
    overlap = 0
    for k in range(max_k, 0, -1):
        tail = n1[-k:]
        head = n2[:k]
        if not all(tail) or tail != head:
            continue
        # For a 1-word overlap, require length >= 4 so short function words ('de', 'le', 'to') aren't dropped wrongly
        if k == 1 and len(tail[0]) < 4:
            continue
        overlap = k
        break

    if overlap > 0:
        b = " ".join(w2[overlap:]).strip()
        if not b:
            return a
    return f"{a} {b}"


def split_complete_sentences(text: str) -> tuple[list[str], str]:
    """Split text into (complete_sentences, incomplete_trailing_clause)."""
    s = text.strip()
    if not s:
        return [], ""

    # Standalone complete short reply without punctuation (e.g. 'No', 'Merci', 'Okay')
    words = s.split()
    if len(words) <= 2 and s[-1] not in ".?!…":
        norm = " ".join(_norm_word(w) for w in words).strip()
        if norm in _COMPLETE_SHORT_REPLIES:
            return [s], ""

    complete: list[str] = []
    start = 0
    for m in _SENT_END_RE.finditer(s):
        end = m.end()
        punct = m.group(1)
        # Skip decimals like 3.5 or 7.30
        if punct == "." and m.start() > 0 and end < len(s):
            if s[m.start() - 1].isdigit() and s[end].isdigit():
                continue
        candidate = s[start:end].strip()
        if not candidate:
            continue
        # Skip abbreviations like 'M.' / 'Dr.' / 'Mr.' / 'U.S.'
        if punct == "." and _ABBREV_RE.search(candidate):
            continue
        complete.append(candidate)
        start = end

    remainder = s[start:].strip()
    if remainder:
        # Strip ASR cut-off ellipsis ('...') so the clause joins cleanly with the next chunk
        remainder = _TRAILING_ELLIPSIS_RE.sub("", remainder).strip()
    return complete, remainder


def resegment_queue_tail(
    prev_src: str, next_src: str, max_merge_chars: int = 220
) -> tuple[str, str] | None:
    """When a new STT chunk starts lowercase, check if the last pending queued item had a fake trailing '.'.

    Returns (updated_prev_src, updated_next_src):
    - If prev_src had an earlier complete sentence + dangling clause ('A. But B.' + 'c d.'),
      shifts the dangling clause onto next_src -> ('A.', 'But B c d.').
    - If prev_src was a single half-sentence ('A b.' + 'c d.') and fits within max_merge_chars,
      merges them into one item -> ('A b c d.', '').
    - Otherwise returns None.
    """
    p = prev_src.strip()
    n = next_src.strip()
    if not p or not n:
        return None
    # Only trigger when next chunk clearly continues mid-sentence (starts with lowercase letter)
    if not n[0].islower():
        return None
    # Only strip a single trailing period '.' (keep '?' / '!' which are genuine sentence ends)
    if not p.endswith(".") or p.endswith(".."):
        return None

    p_no_dot = p[:-1].rstrip()
    if not p_no_dot:
        return None

    prev_complete, prev_tail = split_complete_sentences(p_no_dot)
    if prev_complete and prev_tail:
        shifted_next = dedup_join(prev_tail, n)
        return " ".join(prev_complete), shifted_next

    if not prev_complete:
        merged = dedup_join(p_no_dot, n)
        if len(merged) <= max_merge_chars:
            return merged, ""

    return None


@dataclass
class _CarryBuffer:
    text: str
    lang: str
    lang_label: str
    audio_s: float
    lid_ms: float
    asr_ms: float


class SentenceAssembler:
    """Zero-CPU pre-MT text re-segmenter: deduplicates overlap and stitches broken clauses."""

    MAX_EMIT_CHARS = 185    # Combine consecutive tiny sentences up to this size for efficient MT
    MAX_CARRY_CHARS = 140   # Force-flush unpunctuated run-on carry-over past this length

    def __init__(self) -> None:
        self._carry: _CarryBuffer | None = None
        self._last_emitted_tail: list[str] = []

    @property
    def has_pending(self) -> bool:
        return self._carry is not None

    def clear(self) -> None:
        self._carry = None
        self._last_emitted_tail = []

    def _record_emitted(self, text: str) -> None:
        toks = _subtokens(text)
        if toks:
            self._last_emitted_tail = toks[-5:]

    def flush(self) -> AsrSegment | None:
        """Force-emit any held trailing clause (e.g. on silence timeout or stream end)."""
        c = self._carry
        self._carry = None
        if c is None or not c.text.strip():
            return None
        txt = c.text.strip()
        self._record_emitted(txt)
        return AsrSegment(
            text=txt,
            lang=c.lang,
            lang_label=c.lang_label,
            audio_duration_s=c.audio_s,
            lid_ms=c.lid_ms,
            infer_ms=c.asr_ms,
            needs_translation=True,
        )

    def _pack_sentences(self, sentences: list[str]) -> list[str]:
        """Group consecutive very short sentences so we don't waste separate 3s MT calls."""
        packed: list[str] = []
        cur = ""
        for sent in sentences:
            if not cur:
                cur = sent
            elif len(cur) + 1 + len(sent) <= self.MAX_EMIT_CHARS:
                cur = f"{cur} {sent}"
            else:
                packed.append(cur)
                cur = sent
        if cur:
            packed.append(cur)
        return packed

    def push(self, seg: AsrSegment) -> list[AsrSegment]:
        """Feed one ASR segment; return 0+ cleanly-bounded segments ready for translation."""
        # Direct Chinese bypasses translation and flushes any pending FR/EN carry-over first
        if not seg.needs_translation:
            out: list[AsrSegment] = []
            flushed = self.flush()
            if flushed is not None:
                out.append(flushed)
            out.append(seg)
            return out

        if self._carry is not None:
            combined_text = dedup_join(self._carry.text, seg.text)
            total_audio_s = self._carry.audio_s + seg.audio_duration_s
            total_lid_ms = self._carry.lid_ms + seg.lid_ms
            total_asr_ms = self._carry.asr_ms + seg.infer_ms
            # Keep the newer segment's language label (both FR & EN share Parakeet -> Qwen3.5)
            lang = seg.lang
            lang_label = seg.lang_label
            self._carry = None
        else:
            cleaned = strip_emitted_overlap(self._last_emitted_tail, seg.text)
            if not cleaned:
                return []
            combined_text = cleaned
            total_audio_s = seg.audio_duration_s
            total_lid_ms = seg.lid_ms
            total_asr_ms = seg.infer_ms
            lang = seg.lang
            lang_label = seg.lang_label

        complete_sents, remainder = split_complete_sentences(combined_text)
        ready_texts = self._pack_sentences(complete_sents)

        # If unpunctuated remainder grew too long (fast run-on speech), split at last comma or flush
        if remainder and len(remainder) >= self.MAX_CARRY_CHARS:
            comma_idx = max(remainder.rfind(", "), remainder.rfind("; "))
            if comma_idx >= 55:
                ready_texts.append(remainder[: comma_idx + 1].strip())
                remainder = remainder[comma_idx + 1 :].strip()
            else:
                ready_texts.append(remainder)
                remainder = ""

        out: list[AsrSegment] = []
        if ready_texts:
            # Distribute audio/ASR metadata proportionally across emitted chunks
            total_chars = max(1, sum(len(t) for t in ready_texts) + len(remainder))
            for idx, txt in enumerate(ready_texts):
                share = len(txt) / total_chars
                self._record_emitted(txt)
                out.append(
                    AsrSegment(
                        text=txt,
                        lang=lang,
                        lang_label=lang_label,
                        audio_duration_s=total_audio_s * share,
                        lid_ms=total_lid_ms if idx == 0 else 0.0,
                        infer_ms=total_asr_ms * share,
                        needs_translation=True,
                    )
                )
            if remainder:
                rem_share = len(remainder) / total_chars
                self._carry = _CarryBuffer(
                    text=remainder,
                    lang=lang,
                    lang_label=lang_label,
                    audio_s=total_audio_s * rem_share,
                    lid_ms=0.0,
                    asr_ms=total_asr_ms * rem_share,
                )
        elif remainder:
            self._carry = _CarryBuffer(
                text=remainder,
                lang=lang,
                lang_label=lang_label,
                audio_s=total_audio_s,
                lid_ms=total_lid_ms,
                asr_ms=total_asr_ms,
            )

        return out
