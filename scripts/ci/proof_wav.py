"""Verify and measure float stereo WAV files without buffering their PCM."""
import hashlib
import math
from pathlib import Path
import struct


def verify_float_stereo_wav(path: Path, audio: dict, *, sample_rate: int,
                            span_ends: tuple[int, ...] | None = None, min_rms: float = 0.0,
                            span_digests: tuple[str, ...] | None = None) -> list[dict]:
    frames = audio["samples_per_channel"]
    data_bytes = frames * 8
    # Accept the exact IEEE f32 stereo layout written by the shared native helper.
    expected = struct.pack("<4sI8sIHHIIHHH4sII4sI", b"RIFF", 50 + data_bytes, b"WAVEfmt ",
                           18, 3, 2, sample_rate, sample_rate * 8, 8, 32, 0, b"fact", 4, frames, b"data", data_bytes)
    ends = span_ends if span_ends is not None else (frames,)
    if (not ends or ends[-1] != frames
            or any(start >= end for start, end in zip((0, *ends[:-1]), ends, strict=True))):
        raise ValueError("WAV spans do not partition the exact sample timeline")
    if span_digests is not None and len(span_digests) != len(ends):
        raise ValueError("WAV span digests do not match the sample partition")
    peak, energy = 0.0, 0.0
    digest = hashlib.sha256()
    spans = []
    with path.open("rb") as wave:
        if wave.read(len(expected)) != expected:
            raise ValueError(f"{path.name} differs from the exact native sample receipt")
        for index, (start, end) in enumerate(zip((0, *ends[:-1]), ends, strict=True)):
            span_digest = hashlib.sha256() if span_digests is not None else None
            remaining = (end - start) * 8
            span_peak = left_energy = right_energy = 0.0
            while remaining:
                length = min(remaining, 64 * 1024)
                data = wave.read(length)
                if len(data) != length:
                    raise ValueError(f"{path.name} differs from the exact native sample receipt")
                remaining -= length
                digest.update(data)
                if span_digest is not None:
                    span_digest.update(data)
                for left, right in struct.iter_unpack("<ff", data):
                    if not math.isfinite(left) or not math.isfinite(right):
                        raise ValueError(f"{path.name} contains nonfinite samples")
                    span_peak = max(span_peak, abs(left), abs(right))
                    left_sq, right_sq = left * left, right * right
                    left_energy += left_sq
                    right_energy += right_sq
                    energy += left_sq
                    energy += right_sq
            rms_per_channel = [math.sqrt(channel / (end - start)) for channel in (left_energy, right_energy)]
            if span_ends is not None and any(rms <= min_rms for rms in rms_per_channel):
                raise ValueError(f"{path.name} has a silent channel in sample span {start}..{end}")
            if span_digest is not None and span_digest.hexdigest() != span_digests[index]:
                raise ValueError(f"{path.name} differs from the native PCM digest for sample span {start}..{end}")
            peak = max(peak, span_peak)
            spans.append({"sample_start": start, "sample_end": end, "peak_abs": span_peak,
                          "rms_per_channel": rms_per_channel})
        if wave.read(1):
            raise ValueError(f"{path.name} differs from the exact native sample receipt")
    if "pcm_sha256" in audio and digest.hexdigest() != audio["pcm_sha256"]:
        raise ValueError(f"{path.name} differs from the native PCM digest")
    rms = math.sqrt(energy / (frames * 2))
    if (peak <= 0 or rms <= 0 or peak != audio["peak_abs"]
            or not math.isclose(rms, audio["rms"], rel_tol=1e-9, abs_tol=1e-12)):
        raise ValueError(f"{path.name} differs from reported PCM peak/RMS")
    return spans
