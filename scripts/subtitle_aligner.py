#!/usr/bin/env python3
"""
Word-level subtitle aligner using local faster-whisper (CPU int8, $0 GPU).

Aligns clean display subtitle chunks (preserving editorial spellings like
'4,500-year-old', 'melt lead', 'Venera 13', and non-breaking hyphens) to
actual spoken word timestamps from Kokoro-82M / Edge-TTS WAV files.

Gracefully returns None if faster-whisper is unavailable so assemble_video.py
falls back seamlessly to zero-drift proportional chunking.
"""

import difflib
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_MODEL_CACHE: Dict[str, object] = {}
_RE_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _norm_token(word: str) -> str:
    clean = (word or "").replace("\u2011", "-").replace("'", "").replace("\u2019", "")
    parts = _RE_TOKEN.findall(clean.lower())
    return "".join(parts)


def is_whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def _get_whisper_model(model_size: str = "base.en"):
    if model_size not in _MODEL_CACHE:
        from faster_whisper import WhisperModel
        _MODEL_CACHE[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _MODEL_CACHE[model_size]


def transcribe_wav_words(
    wav_path: Path,
    model_size: str = "base.en",
    language: str = "en",
) -> Optional[List[Tuple[str, float, float]]]:
    """Return [(word_text, start_sec, end_sec), ...] from wav_path via local faster-whisper."""
    if not wav_path or not wav_path.exists():
        return None
    if not is_whisper_available():
        return None
    try:
        model = _get_whisper_model(model_size)
        segments, _info = model.transcribe(
            str(wav_path),
            language=(language or "en")[:2],
            word_timestamps=True,
            vad_filter=False,
            beam_size=1,
        )
        words: List[Tuple[str, float, float]] = []
        for seg in segments:
            for w in (getattr(seg, "words", None) or []):
                tok = (getattr(w, "word", "") or "").strip()
                st = float(getattr(w, "start", 0.0) or 0.0)
                en = float(getattr(w, "end", st + 0.1) or (st + 0.1))
                if tok:
                    words.append((tok, max(0.0, st), max(st + 0.02, en)))
        return words if words else None
    except Exception:
        return None


def map_words_to_chunks(
    chunks: List[str],
    whisper_words: List[Tuple[str, float, float]],
    seg_start: float,
    seg_end_cap: float,
) -> Optional[List[Tuple[float, float, str]]]:
    """
    Align display chunks to whisper_words [(text, rel_start, rel_end), ...] using
    SequenceMatcher while strictly preserving display text, monotonic order, and
    non-overlap bounds [seg_start, seg_end_cap].
    """
    if not chunks or not whisper_words or seg_end_cap <= seg_start + 0.1:
        return None

    # Flatten display chunks into word tokens while tracking chunk ownership
    chunk_word_ranges: List[Tuple[int, int]] = []
    disp_tokens: List[str] = []
    for ch in chunks:
        wlist = [w for w in ch.split() if w.strip()]
        start_idx = len(disp_tokens)
        for w in wlist:
            disp_tokens.append(_norm_token(w))
        chunk_word_ranges.append((start_idx, len(disp_tokens)))

    if not disp_tokens:
        return None

    w_tokens = [_norm_token(w[0]) for w in whisper_words]
    matcher = difflib.SequenceMatcher(None, disp_tokens, w_tokens, autojunk=False)

    # Map each display token index -> (rel_start, rel_end) when matched
    matched_times: List[Optional[Tuple[float, float]]] = [None] * len(disp_tokens)
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            di = block.a + k
            wi = block.b + k
            matched_times[di] = (whisper_words[wi][1], whisper_words[wi][2])

    matched_count = sum(1 for t in matched_times if t is not None)
    if matched_count == 0:
        return None

    # Fill unmatched display tokens by linear interpolation between nearest matched anchors
    wav_start = whisper_words[0][1]
    wav_end = whisper_words[-1][2]
    n_disp = len(disp_tokens)

    # Forward/backward nearest anchor indices
    prev_anchor = [-1] * n_disp
    last = -1
    for i in range(n_disp):
        if matched_times[i] is not None:
            last = i
        prev_anchor[i] = last

    next_anchor = [-1] * n_disp
    nxt = -1
    for i in range(n_disp - 1, -1, -1):
        if matched_times[i] is not None:
            nxt = i
        next_anchor[i] = nxt

    resolved: List[Tuple[float, float]] = []
    for i in range(n_disp):
        mt = matched_times[i]
        if mt is not None:
            resolved.append(mt)
            continue
        pa = prev_anchor[i]
        na = next_anchor[i]
        if pa >= 0 and na >= 0 and na > pa:
            t0 = matched_times[pa][1]  # type: ignore[index]
            t1 = matched_times[na][0]  # type: ignore[index]
            span = max(0.04, t1 - t0)
            steps = na - pa
            frac0 = (i - pa - 0.5) / steps
            frac1 = (i - pa + 0.5) / steps
            s_t = t0 + span * max(0.0, frac0)
            e_t = t0 + span * min(1.0, max(frac0 + 0.05, frac1))
            resolved.append((s_t, max(s_t + 0.04, e_t)))
        elif na >= 0:
            t1 = matched_times[na][0]  # type: ignore[index]
            span = max(0.08, t1 - wav_start)
            steps = max(1, na)
            s_t = max(0.0, wav_start + span * (i / steps))
            e_t = max(s_t + 0.04, wav_start + span * ((i + 1) / steps))
            resolved.append((s_t, e_t))
        else:
            t0 = matched_times[pa][1]  # type: ignore[index]
            span = max(0.08, wav_end - t0)
            steps = max(1, n_disp - 1 - pa)
            s_t = t0 + span * ((i - pa - 1) / steps)
            e_t = max(s_t + 0.04, t0 + span * ((i - pa) / steps))
            resolved.append((s_t, e_t))

    # Build monotonic clamped cues per display chunk
    out_cues: List[Tuple[float, float, str]] = []
    prev_end = seg_start
    for ch_idx, (c_text, (w0, w1)) in enumerate(zip(chunks, chunk_word_ranges)):
        if w1 <= w0:
            continue
        c_start = seg_start + resolved[w0][0]
        c_end = seg_start + resolved[w1 - 1][1]
        c_start = max(prev_end, min(c_start, seg_end_cap - 0.08))
        # Peek at next chunk start for clean slight breath gap without overlap
        if ch_idx + 1 < len(chunk_word_ranges):
            nw0, nw1 = chunk_word_ranges[ch_idx + 1]
            if nw1 > nw0:
                next_st = seg_start + resolved[nw0][0]
                if next_st > c_start + 0.12:
                    c_end = min(c_end + 0.08, next_st - 0.02)
        c_end = min(seg_end_cap, max(c_start + 0.18, c_end))
        if c_end <= c_start + 0.04:
            c_end = min(seg_end_cap, c_start + 0.18)
        out_cues.append((round(c_start, 3), round(c_end, 3), c_text))
        prev_end = c_end

    return out_cues if out_cues else None


def align_chunks_to_wav(
    wav_path: Path,
    chunks: List[str],
    seg_start: float,
    seg_end_cap: float,
    model_size: str = "base.en",
    language: str = "en",
) -> Optional[List[Tuple[float, float, str]]]:
    """End-to-end helper: transcribe wav_path with faster-whisper and align display chunks."""
    words = transcribe_wav_words(wav_path, model_size=model_size, language=language)
    if not words:
        return None
    return map_words_to_chunks(chunks, words, seg_start=seg_start, seg_end_cap=seg_end_cap)
