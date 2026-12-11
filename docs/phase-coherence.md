# HarmoniaCodec Phase-Coherence Engine

**Status:** Additive analysis implementation; reconstruction helper experimental.  
**Owner:** Lewis James Seals Jr.  
**Repository:** \`ljrseals-dev/HarmoniaCodec\`

## Baseline inventory (main at implementation start)

Base commit: \`738c527d1c92b69102bb559a6e28961d97091aee\`.

The canonical repository contains a NumPy codec (\`harmonia.py\`), optional PyTorch neural stack (\`harmonia_neural.py\`), deterministic signal generator, benchmark harness, and two streaming-convolution test scripts. The root tree does not contain a package manifest, dependency lock, Whisper adapter, or a dedicated phase-analysis module.

### Existing representations and framing

- NumPy encoder: 1024-point real FFT, 256-sample hop, \`np.hanning(1024)\`, non-centered framing.
- The encoder maps \`log1p(abs(rfft))\` through a seeded random projection. The phase is not carried into its latent representation.
- The decoder builds a real spectrum from the estimated magnitude and calls \`irfft\`; the original complex phase is unavailable.
- Decoder overlap-add accumulates windowed frames and a squared-window normalization buffer.
- The neural path uses causal convolutional encoder/decoder components; its mel/STFT analysis uses PyTorch/torchaudio where available. The neural decoder does not share the NumPy STFT/OLA implementation.
- Existing neural streaming state is owned by individual causal modules. The new analyzer owns independent state and does not attach state to codec objects.

### Whisper documentation limitation

The canonical repository wiki pages “The three portable hunks” and “What HarmoniaCodec does” could not be retrieved through the available GitHub repository interface during this implementation. Their contents have **not** been inferred or reproduced. The separate architecture repository's \`PHASE_COHERENCE.md\` was available and describes Whisper as optional speech/timestamp alignment, not a waveform phase engine. The adapter below follows that boundary. Re-check the wiki directly before claiming its exact backend notes have been incorporated.

## Architecture and compatibility

\`harmonia_phase.py\` is a separate NumPy module. It is not imported by \`harmonia.py\` or \`harmonia_neural.py\`, so the default codec path, quantizers, latent dimensions, serialization, model weights, and CLI defaults are untouched.

Processing flow:

1. Accept mono or samples-by-channels floating/integer audio.
2. Build a complex, non-centered STFT with configurable FFT/hop and Hann/Hamming/rectangular window.
3. Mask low-energy bins before phase statistics.
4. Measure circular phase error, frame continuity, group delay, magnitude error, transient-envelope alignment, and stereo relationship.
5. For streaming, retain the incomplete sample tail and previous complex phase frame. Report detected continuity jumps; do not silently reset.
6. Optionally run Griffin–Lim only when explicitly enabled. This is a magnitude-only iterative reconstruction experiment, not proof of phase preservation.

Defaults match the NumPy path: 48 kHz default sample rate, \`n_fft=1024\`, \`hop=256\`, Hann window, no centering. The analysis module can be configured for other sample rates and FFT sizes.

## API example

\`\`\`python
import numpy as np
from harmonia_phase import PhaseCoherenceEngine, StereoCoherenceAnalyzer

engine = PhaseCoherenceEngine(sample_rate=48000, n_fft=1024, hop=256)
metrics = engine.analyze(reference_audio, decoded_audio)
print(metrics.to_json())

engine.reset()
frame_records, stream_metrics = engine.process_stream(chunks)
print(stream_metrics)

# Experimental and opt-in:
research = PhaseCoherenceEngine(enable_reconstruction=True)
candidate = research.griffin_lim(magnitude, n_iter=32, n_samples=len(reference_audio))
\`\`\`

Public classes: \`PhaseAnalyzer\`, \`PhaseMetrics\`, \`PhaseState\`, \`PhaseCoherenceEngine\`, \`StreamingPhaseProcessor\`, \`StereoCoherenceAnalyzer\`, \`TransientPhaseAnalyzer\`, and \`WhisperCppBackend\`.

## Metric definitions

| Field | Unit | Definition / undefined behavior |
|---|---|---|
| \`wrapped_phase_error_mean\` | radians | Mean absolute wrapped difference, active bins only |
| \`wrapped_phase_error_rms\` | radians | RMS wrapped difference, active bins only |
| \`phase_continuity_error\` | radians | Mean change in wrapped residual after expected bin-frequency hop advance (suppresses steady off-bin detuning) |
| \`boundary_phase_error\` | radians | Per-frame boundary jump in streaming records; null when no previous frame |
| \`group_delay_deviation\` | samples | Mean absolute difference of unwrapped phase derivatives; low-energy bins excluded |
| \`inter_channel_phase_diff\` | radians | Mean absolute left/right cross-spectrum phase |
| \`inter_channel_coherence\` | [0, 1] | Magnitude-squared normalized cross-spectrum statistic |
| \`magnitude_reconstruction_error\` | relative L2 | \`||abs(Y)-abs(X)|| / max(||abs(X)||, epsilon)\` |
| \`transient_alignment_error\` | samples | Difference between reference/output spectral-envelope peak frame |
| \`streaming_equivalence_error\` | relative L2 | Reserved for a future waveform-producing streaming codec adapter; null in analyzer-only results |

Low-energy phase bins are excluded using a configurable dB threshold relative to the spectral peak. Empty masks yield null phase metrics, not fabricated zeros. \`PhaseMetrics.to_dict()\` and \`to_json()\` provide machine-readable output. No aggregate score is defined.

## Streaming contract

- Adjacent chunks: call \`process(chunk)\` repeatedly; incomplete samples and previous phase are retained.
- Discontinuity: the phase jump is recorded in \`PhaseState.discontinuity_flags\`; history advances so later measurements remain defined.
- Format change: a channel-count change raises \`ValueError\`; call \`reset()\` before starting a new stream.
- Explicit reset: clears phase history, buffered samples, counters, and discontinuity records.
- Flush: pads and analyzes the final partial frame, then clears the sample tail. Padding is not counted as source samples. Flush is terminal; call `reset()` before feeding another stream.
- Memory: bounded by less than one FFT frame of audio, one prior spectral frame, and at most 256 retained discontinuity records. A separate cumulative counter preserves the total event count.

This is an analysis stream, not a sample-producing codec stream. It does not claim chunked waveform reconstruction equivalence. The existing neural streaming tests remain separate.

## Transients and reconstruction

Transient labels are analysis-only: \`silence\`, \`sustained\`, \`transient\`, or \`mixed\`. The detector uses energy and positive spectral flux. It never changes codec samples, and no phase-locking is applied to attacks.

Griffin–Lim is explicitly experimental and disabled by default. It estimates phase iteratively from magnitude and overlap-add. It can produce audible artifacts, depends on window/OLA conventions, and is not a replacement for retaining complex spectra in the codec representation. No neural phase model, phase-aware RVQ representation, or codec-integrated phase reconstruction is claimed.

## Optional local Whisper adapter

\`WhisperCppBackend\` accepts an explicit executable and model path. It performs an availability check and invokes the local CLI only when \`transcribe()\` is explicitly called. It does not download models, invoke cloud services, or enable telemetry. A missing executable/model raises a clear error. Returned segment timestamps are alignment metadata only; they are not sample-accurate phase references. The adapter was not exercised against a real whisper.cpp binary/model in this environment.

## Dependencies and verification

The phase module requires NumPy, already required by the existing codec. The Whisper adapter uses Python standard-library modules and an externally installed whisper.cpp executable/model. No additional package install or model download is performed.

Run:

\`\`\`bash
python harmonia_phase.py
python -m unittest -v test_phase_coherence.py
python harmonia.py selftest --expanded
python harmonia_signalgen.py
\`\`\`

No test or benchmark result is asserted in this document until the corresponding command is actually executed. At implementation time, the connected GitHub workflow supports source edits and commits but does not provide a local Python execution environment; the test suite therefore remains **written, not run** here.

## Known limitations / next work

- The canonical wiki text was inaccessible through the available connector; direct owner-side review is required.
- The whisper.cpp CLI adapter needs a real binary/model integration test on an offline machine.
- Neural-path comparison is not exercised because no trained checkpoint is shipped.
- \`streaming_equivalence_error\` remains null until a sample-producing streaming codec interface can be compared with whole-file decode.
- Group delay is a finite-difference estimate and is undefined in masked bins.
- Stereo coherence is a diagnostic summary, not a perceptual stereo-image quality score.
- Griffin–Lim is research-only; no phase-aware encoder/decoder changes are included.
- No performance benchmark was run, so no throughput or latency claim is made.
