#!/usr/bin/env python3
"""Additive, NumPy-only phase analysis for HarmoniaCodec.

This module never changes the codec's encode/decode path.  Streaming analysis
retains only the incomplete frame tail and bounded spectral history.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


def wrap_phase(value: np.ndarray) -> np.ndarray:
    """Wrap radians to [-pi, pi), including the circular +/-pi boundary."""
    return (np.asarray(value) + np.pi) % (2.0 * np.pi) - np.pi


def _audio2d(audio: np.ndarray) -> tuple[np.ndarray, bool]:
    x = np.asarray(audio)
    mono = x.ndim == 1
    if mono:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("audio must be a non-empty (samples,) or (samples, channels) array")
    if not np.issubdtype(x.dtype, np.number) or not np.all(np.isfinite(x)):
        raise ValueError("audio must contain only finite numeric samples")
    return np.asarray(x, dtype=np.float64), mono


@dataclass
class PhaseMetrics:
    wrapped_phase_error_mean: Optional[float] = None
    wrapped_phase_error_rms: Optional[float] = None
    phase_continuity_error: Optional[float] = None
    boundary_phase_error: Optional[float] = None
    group_delay_deviation: Optional[float] = None
    inter_channel_phase_diff: Optional[float] = None
    inter_channel_coherence: Optional[float] = None
    magnitude_reconstruction_error: Optional[float] = None
    transient_alignment_error: Optional[float] = None
    streaming_equivalence_error: Optional[float] = None
    valid_phase_bins: int = 0
    frames: int = 0
    sample_rate: Optional[int] = None
    units: dict = field(default_factory=lambda: {
        "phase": "radians", "group_delay": "samples",
        "transient_alignment": "samples", "coherence": "unit_interval",
        "magnitude_error": "relative_l2",
    })

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, **kwargs)


@dataclass
class PhaseState:
    previous_phase: Optional[np.ndarray] = None
    previous_spectrum: Optional[np.ndarray] = None
    previous_phase_residual: Optional[np.ndarray] = None
    previous_frame_start: Optional[int] = None
    total_samples: int = 0
    frames_seen: int = 0
    discontinuity_count: int = 0
    discontinuity_flags: list[dict] = field(default_factory=list)

    def reset(self) -> None:
        self.previous_phase = None
        self.previous_spectrum = None
        self.previous_phase_residual = None
        self.previous_frame_start = None
        self.total_samples = 0
        self.frames_seen = 0
        self.discontinuity_count = 0
        self.discontinuity_flags.clear()


class PhaseAnalyzer:
    def __init__(self, sample_rate: int = 48000, n_fft: int = 1024,
                 hop: int = 256, window: str = "hann",
                 energy_floor_db: float = -80.0):
        if sample_rate <= 0 or n_fft < 2 or hop < 1 or hop > n_fft:
            raise ValueError("sample_rate, n_fft and hop must be positive; hop <= n_fft")
        if window not in ("hann", "hamming", "rect"):
            raise ValueError("window must be hann, hamming, or rect")
        self.sample_rate, self.n_fft, self.hop = int(sample_rate), int(n_fft), int(hop)
        self.window_name, self.energy_floor_db = window, float(energy_floor_db)
        self.window = ({"hann": np.hanning, "hamming": np.hamming,
                        "rect": lambda n: np.ones(n)}[window](n_fft)).astype(np.float64)

    def stft(self, audio: np.ndarray, pad_final: bool = True) -> np.ndarray:
        x, _ = _audio2d(audio)
        if len(x) < self.n_fft and not pad_final:
            return np.empty((0, self.n_fft // 2 + 1, x.shape[1]), dtype=np.complex128)
        frames = []
        if len(x) < self.n_fft:
            starts = [0] if pad_final else []
        else:
            starts = list(range(0, len(x) - self.n_fft + 1, self.hop))
            remainder_start = starts[-1] + self.hop if starts else 0
            if pad_final and remainder_start < len(x) and remainder_start + self.n_fft > len(x):
                starts.append(remainder_start)
        for start in starts:
            frame = x[start:start + self.n_fft]
            if len(frame) < self.n_fft:
                frame = np.pad(frame, ((0, self.n_fft - len(frame)), (0, 0)))
            frames.append(np.fft.rfft(frame * self.window[:, None], axis=0))
        return np.stack(frames, axis=0) if frames else np.empty(
            (0, self.n_fft // 2 + 1, x.shape[1]), dtype=np.complex128)

    def analyze_spectrum(self, reference: np.ndarray, processed: Optional[np.ndarray] = None) -> PhaseMetrics:
        ref = np.asarray(reference)
        if ref.ndim == 2:
            ref = ref[:, :, None]
        if ref.ndim != 3 or not np.iscomplexobj(ref):
            raise ValueError("reference spectrum must be complex (frames, bins[, channels])")
        out = ref if processed is None else np.asarray(processed)
        if out.ndim == 2:
            out = out[:, :, None]
        if out.shape != ref.shape or not np.iscomplexobj(out):
            raise ValueError("processed spectrum must be complex and match reference shape")
        if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(out)):
            raise ValueError("spectra must be finite")
        mag = np.abs(ref)
        peak = float(np.max(mag)) if mag.size else 0.0
        mask = mag > max(peak * 10.0 ** (self.energy_floor_db / 20.0), 1e-12)
        delta = wrap_phase(np.angle(out) - np.angle(ref))
        vals = np.abs(delta[mask])
        m = PhaseMetrics(frames=ref.shape[0], sample_rate=self.sample_rate,
                         valid_phase_bins=int(mask.sum()))
        if vals.size:
            m.wrapped_phase_error_mean = float(np.mean(vals))
            m.wrapped_phase_error_rms = float(np.sqrt(np.mean(vals ** 2)))
        mag_ref, mag_out = np.abs(ref), np.abs(out)
        denom = float(np.linalg.norm(mag_ref))
        m.magnitude_reconstruction_error = float(
            np.linalg.norm(mag_out - mag_ref) / max(denom, 1e-15))
        # Frame-envelope peak alignment; reported in samples, not as phase evidence.
        ref_env = np.sqrt(np.mean(mag_ref ** 2, axis=(1, 2)))
        out_env = np.sqrt(np.mean(mag_out ** 2, axis=(1, 2)))
        if ref_env.size and out_env.size:
            m.transient_alignment_error = float(
                abs(int(np.argmax(out_env)) - int(np.argmax(ref_env))) * self.hop)
        if ref.shape[0] > 1:
            advance = 2.0 * np.pi * np.arange(ref.shape[1]) * self.hop / self.n_fft
            residual = wrap_phase(np.diff(np.angle(out), axis=0) - advance[None, :, None])
            if residual.shape[0] > 1:
                residual_change = wrap_phase(np.diff(residual, axis=0))
                valid = (mag_out[2:] > max(float(np.max(mag_out)) * 1e-4, 1e-12))
                if np.any(valid):
                    m.phase_continuity_error = float(np.mean(np.abs(residual_change[valid])))
            gd_ref = self.group_delay(ref)
            gd_out = self.group_delay(out)
            gd_mask = mask & np.isfinite(gd_ref) & np.isfinite(gd_out)
            if np.any(gd_mask):
                m.group_delay_deviation = float(np.mean(np.abs(gd_out[gd_mask] - gd_ref[gd_mask])))
        if ref.shape[2] >= 2:
            cross = out[:, :, 0] * np.conj(out[:, :, 1])
            stereo_mask = mask[:, :, 0] & mask[:, :, 1]
            if np.any(stereo_mask):
                m.inter_channel_phase_diff = float(np.mean(np.abs(np.angle(cross[stereo_mask]))))
                pxy = np.mean(cross[stereo_mask])
                pxx = np.mean(np.abs(out[:, :, 0][stereo_mask]) ** 2)
                pyy = np.mean(np.abs(out[:, :, 1][stereo_mask]) ** 2)
                m.inter_channel_coherence = float(np.clip(
                    abs(pxy) ** 2 / max(pxx * pyy, 1e-30), 0.0, 1.0))
        return m

    def group_delay(self, spectrum: np.ndarray) -> np.ndarray:
        """Group delay in samples; bins with negligible energy become NaN."""
        z = np.asarray(spectrum)
        if z.ndim == 2:
            z = z[:, :, None]
        if z.ndim != 3 or not np.iscomplexobj(z):
            raise ValueError("spectrum must be complex (frames, bins[, channels])")
        phase = np.unwrap(np.angle(z), axis=1)
        omega = 2.0 * np.pi * np.fft.rfftfreq(self.n_fft)
        if len(omega) < 2:
            return np.full(z.shape, np.nan)
        gd = -np.gradient(phase, omega, axis=1)
        floor = max(float(np.max(np.abs(z))) * 10.0 ** (self.energy_floor_db / 20.0), 1e-12)
        gd[np.abs(z) <= floor] = np.nan
        return gd

    def analyze(self, reference: np.ndarray, processed: Optional[np.ndarray] = None) -> PhaseMetrics:
        return self.analyze_spectrum(self.stft(reference), None if processed is None else self.stft(processed))


class StereoCoherenceAnalyzer:
    def __init__(self, analyzer: Optional[PhaseAnalyzer] = None):
        self.analyzer = analyzer or PhaseAnalyzer()

    def analyze(self, audio: np.ndarray) -> dict:
        x, _ = _audio2d(audio)
        if x.shape[1] < 2:
            raise ValueError("stereo analysis requires at least two channels")
        z = self.analyzer.stft(x)
        a, b = z[:, :, 0], z[:, :, 1]
        floor = max(float(np.max(np.abs(z))) * 1e-4, 1e-12)
        mask = (np.abs(a) > floor) & (np.abs(b) > floor)
        if not np.any(mask):
            return {"inter_channel_phase_difference_rad": None, "coherence": None, "valid_bins": 0}
        cross = a * np.conj(b)
        coh = abs(np.mean(cross[mask])) ** 2 / max(
            float(np.mean(np.abs(a[mask]) ** 2) * np.mean(np.abs(b[mask]) ** 2)), 1e-30)
        return {"inter_channel_phase_difference_rad": float(np.mean(np.abs(np.angle(cross[mask])))),
                "coherence": float(np.clip(coh, 0.0, 1.0)), "valid_bins": int(mask.sum())}


class TransientPhaseAnalyzer:
    """Energy/spectral-flux labels; analysis only, never alters samples."""
    def __init__(self, analyzer: Optional[PhaseAnalyzer] = None,
                 flux_threshold: float = 0.35, silence_db: float = -70.0):
        self.analyzer = analyzer or PhaseAnalyzer()
        self.flux_threshold, self.silence_db = float(flux_threshold), float(silence_db)

    def analyze(self, audio: np.ndarray) -> list[str]:
        z = self.analyzer.stft(audio)
        mag = np.abs(z).mean(axis=2)
        if not len(mag):
            return []
        rms = np.sqrt(np.mean(mag ** 2, axis=1))
        peak = max(float(np.max(rms)), 1e-15)
        energy_db = 20.0 * np.log10(np.maximum(rms / peak, 1e-15))
        norm = mag / np.maximum(np.sum(mag, axis=1, keepdims=True), 1e-15)
        flux = np.zeros(len(mag))
        if len(mag) > 1:
            flux[1:] = np.maximum(norm[1:] - norm[:-1], 0.0).sum(axis=1)
        labels = []
        raw_flux = np.zeros(len(mag))
        if len(mag) > 1:
            raw_flux[1:] = np.maximum(mag[1:] - mag[:-1], 0.0).sum(axis=1) / np.maximum(
                mag[:-1].sum(axis=1), 1e-15)
        for i, (e, f) in enumerate(zip(energy_db, flux)):
            if e < self.silence_db:
                labels.append("silence")
            elif max(float(f), float(raw_flux[i])) >= self.flux_threshold:
                labels.append("transient")
            elif np.count_nonzero(norm[i] > 0.02) > len(norm[i]) * 0.5:
                labels.append("mixed")
            else:
                labels.append("sustained")
        return labels


class StreamingPhaseProcessor:
    """Causal frame analyzer. Buffers < n_fft samples plus bounded phase history."""
    def __init__(self, analyzer: Optional[PhaseAnalyzer] = None,
                 discontinuity_threshold: float = 1.2):
        self.analyzer = analyzer or PhaseAnalyzer()
        self.state = PhaseState()
        self.discontinuity_threshold = float(discontinuity_threshold)
        self._tail = np.empty((0, 1), dtype=np.float64)
        self._channels: Optional[int] = None
        self._next_start = 0
        self._last_metrics: list[dict] = []
        self._flushed = False

    def reset(self) -> None:
        self.state.reset()
        self._tail = np.empty((0, 1), dtype=np.float64)
        self._channels = None
        self._next_start = 0
        self._last_metrics.clear()
        self._flushed = False

    def process(self, chunk: np.ndarray) -> list[dict]:
        if self._flushed:
            raise RuntimeError("stream was flushed; call reset() before processing another stream")
        x, _ = _audio2d(chunk)
        if self._channels is None:
            self._channels = x.shape[1]
            self._tail = np.empty((0, self._channels), dtype=np.float64)
        if x.shape[1] != self._channels:
            raise ValueError("channel count changed; call reset() before changing stream format")
        data = np.concatenate((self._tail, x), axis=0)
        base = self._next_start - len(self._tail)
        results = []
        pos = 0
        while len(data) - pos >= self.analyzer.n_fft:
            frame = data[pos:pos + self.analyzer.n_fft] * self.analyzer.window[:, None]
            spec = np.fft.rfft(frame, axis=0)
            phase = np.angle(spec)
            boundary = None
            if self.state.previous_phase is not None:
                advance = 2.0 * np.pi * np.arange(len(phase)) * self.analyzer.hop / self.analyzer.n_fft
                residual = wrap_phase(phase - self.state.previous_phase - advance[:, None])
                active = np.abs(spec) > max(float(np.max(np.abs(spec))) * 1e-4, 1e-12)
                if self.state.previous_phase_residual is not None and np.any(active):
                    # Compare residual advance against the preceding frame pair.
                    # This avoids labelling a steady off-bin sinusoid as a discontinuity.
                    err = wrap_phase(residual - self.state.previous_phase_residual)
                    boundary = float(np.mean(np.abs(err[active])))
                    if boundary > self.discontinuity_threshold:
                        self.state.discontinuity_count += 1
                        self.state.discontinuity_flags.append({
                            "frame": self.state.frames_seen, "error_rad": boundary,
                            "sample": base + pos,
                        })
                        if len(self.state.discontinuity_flags) > 256:
                            del self.state.discontinuity_flags[0]
                self.state.previous_phase_residual = residual
            record = {"frame": self.state.frames_seen, "sample": base + pos,
                      "boundary_phase_error_rad": boundary}
            results.append(record)
            self.state.previous_phase = phase
            self.state.previous_spectrum = spec
            self.state.previous_frame_start = base + pos
            self.state.frames_seen += 1
            pos += self.analyzer.hop
        self._tail = data[pos:].copy()
        self._next_start += len(x)
        self.state.total_samples += len(x)
        self._last_metrics = results
        return results

    def flush(self) -> list[dict]:
        original_samples, original_next_start = self.state.total_samples, self._next_start
        if self._tail.size and len(self._tail) > 0:
            pad = np.zeros((max(0, self.analyzer.n_fft - len(self._tail)), self._tail.shape[1]))
            out = self.process(pad)
        else:
            out = []
        # Padding completes the final analysis frame; it is not source audio.
        self.state.total_samples = original_samples
        self._next_start = original_next_start
        self._tail = np.empty((0, self._channels or 1), dtype=np.float64)
        self._flushed = True
        return out

    def metrics(self) -> dict:
        errors = [v["boundary_phase_error_rad"] for v in self._last_metrics
                  if v["boundary_phase_error_rad"] is not None]
        return {"frames": self.state.frames_seen, "samples": self.state.total_samples,
                "last_chunk_boundary_phase_error_rad": float(np.mean(errors)) if errors else None,
                "discontinuity_count": self.state.discontinuity_count,
                "discontinuities": list(self.state.discontinuity_flags),
                "buffered_samples": int(len(self._tail))}


class PhaseCoherenceEngine:
    def __init__(self, sample_rate: int = 48000, n_fft: int = 1024, hop: int = 256,
                 enable_reconstruction: bool = False):
        self.analyzer = PhaseAnalyzer(sample_rate, n_fft, hop)
        self.streaming = StreamingPhaseProcessor(self.analyzer)
        self.enable_reconstruction = bool(enable_reconstruction)

    def analyze(self, reference: np.ndarray, processed: Optional[np.ndarray] = None) -> PhaseMetrics:
        return self.analyzer.analyze(reference, processed)

    def process_stream(self, chunks: Iterable[np.ndarray]) -> tuple[list[dict], dict]:
        frames = []
        for chunk in chunks:
            frames.extend(self.streaming.process(chunk))
        frames.extend(self.streaming.flush())
        return frames, self.streaming.metrics()

    def reset(self) -> None:
        self.streaming.reset()

    def flush(self) -> list[dict]:
        return self.streaming.flush()

    def get_metrics(self) -> dict:
        return self.streaming.metrics()

    def export_diagnostics(self, path: str | os.PathLike, metrics: PhaseMetrics | dict) -> None:
        payload = metrics.to_dict() if isinstance(metrics, PhaseMetrics) else metrics
        Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                              encoding="utf-8")

    def griffin_lim(self, magnitude: np.ndarray, n_iter: int = 32,
                    n_samples: Optional[int] = None, seed: int = 0) -> np.ndarray:
        if not self.enable_reconstruction:
            raise RuntimeError("reconstruction is experimental and requires enable_reconstruction=True")
        mag = np.asarray(magnitude, dtype=np.float64)
        if mag.ndim != 2 or mag.shape[0] != self.analyzer.n_fft // 2 + 1:
            raise ValueError("magnitude must have shape (n_fft//2+1, frames)")
        if np.any(~np.isfinite(mag)) or np.any(mag < 0) or n_iter < 1:
            raise ValueError("magnitude must be finite/nonnegative and n_iter >= 1")
        rng = np.random.default_rng(seed)
        phase = np.exp(2j * np.pi * rng.random(mag.shape))
        target = mag * phase
        length = n_samples or ((mag.shape[1] - 1) * self.analyzer.hop + self.analyzer.n_fft)
        for _ in range(n_iter):
            y = _istft_ola(target, self.analyzer, length)
            z = self.analyzer.stft(y, pad_final=True)[:, :, 0].T
            z = z[:, :mag.shape[1]]
            if z.shape != mag.shape:
                z = np.pad(z, ((0, 0), (0, max(0, mag.shape[1] - z.shape[1]))))[:, :mag.shape[1]]
            target = mag * np.exp(1j * np.angle(z))
        return _istft_ola(target, self.analyzer, length)


def _istft_ola(spectrum: np.ndarray, analyzer: PhaseAnalyzer, n_samples: int) -> np.ndarray:
    n_fft, hop = analyzer.n_fft, analyzer.hop
    out = np.zeros((max(n_samples, 1) + n_fft, 1), dtype=np.float64)
    weight = np.zeros_like(out)
    for i in range(spectrum.shape[1]):
        frame = np.fft.irfft(spectrum[:, i], n=n_fft) * analyzer.window
        start = i * hop
        out[start:start+n_fft, 0] += frame
        weight[start:start+n_fft, 0] += analyzer.window ** 2
    np.divide(out, weight, out=out, where=weight > 1e-12)
    return out[:n_samples, 0]


class WhisperCppBackend:
    """Explicit local whisper.cpp adapter. No download, telemetry, or implicit writes."""
    def __init__(self, executable: str, model_path: str):
        self.executable, self.model_path = str(executable), str(model_path)

    def available(self) -> bool:
        return (shutil.which(self.executable) is not None and Path(self.model_path).is_file())

    def transcribe(self, audio_path: str, language: Optional[str] = None) -> list[dict]:
        if not self.available():
            raise RuntimeError("whisper.cpp executable or explicitly configured model is unavailable")
        source = Path(audio_path)
        if not source.is_file():
            raise FileNotFoundError(source)
        with tempfile.TemporaryDirectory(prefix="harmonia-whisper-") as tmp:
            prefix = str(Path(tmp) / "transcript")
            cmd = [self.executable, "-m", self.model_path, "-f", str(source), "-oj", "-of", prefix]
            if language:
                cmd.extend(["-l", language])
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"whisper.cpp failed ({proc.returncode}): {proc.stderr.strip()}")
            result_path = Path(prefix + ".json")
            if not result_path.is_file():
                raise RuntimeError("whisper.cpp completed without producing JSON output")
            data = json.loads(result_path.read_text(encoding="utf-8"))
            segments = data.get("transcription", data.get("segments", []))
            normalized = []
            for seg in segments:
                start = seg.get("offsets", {}).get("from")
                end = seg.get("offsets", {}).get("to")
                if start is not None and end is not None:
                    start, end = float(start) / 1000.0, float(end) / 1000.0
                else:
                    start, end = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
                normalized.append({"start_seconds": start, "end_seconds": end,
                                   "text": str(seg.get("text", "")).strip()})
            return normalized


if __name__ == "__main__":
    # Small deterministic import/runtime smoke check; full tests live in test_phase_coherence.py.
    a = PhaseAnalyzer()
    t = np.arange(8192) / a.sample_rate
    x = np.sin(2 * np.pi * 440 * t)
    z = a.stft(x)
    assert np.iscomplexobj(z) and z.shape[1] == a.n_fft // 2 + 1
    assert np.all(np.abs(wrap_phase(np.array([np.pi, -np.pi]))) <= np.pi)
    print("harmonia_phase: core smoke checks passed")
