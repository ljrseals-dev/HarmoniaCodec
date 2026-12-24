# WO-AUDIO-01 — Optional libsamplerate Evaluation

**Target:** HarmoniaCodec  
**Upstream:** https://github.com/libsndfile/libsamplerate  
**Disposition:** optional host-side DSP adapter; no codec-core replacement.

## Audit findings

- HarmoniaCodec is a NumPy-first codec with optional PyTorch training and ffmpeg-based benchmark subprocesses. Its README explicitly says there is no trained model, stable bitstream serialization format, or demonstrated competitor quality yet.
- Repository LICENSE is MIT. The README's copyright header is not a substitute for the repository license.
- Runtime dependency list currently includes NumPy, SciPy and soundfile; neural dependencies are optional.
- A sample-rate converter can support input normalization/benchmarking, but must not be used to manufacture codec quality claims.

## Upstream assessment

libsamplerate 0.2.2 is BSD-2-Clause; upstream release tag is signed. It provides C APIs, CMake and Autotools builds and documents Windows and macOS support. It is suitable for an optional adapter, but exact source archive hash, submodule inventory and build reproducibility must be recorded before implementation.

## Work

- Pin 0.2.2 and verify signed tag/commit and source SHA-256.
- Add an optional adapter behind a feature flag; pure NumPy path remains default and dependency-free beyond existing requirements.
- Define channel layout, sample format, rate-ratio, latency and clipping contracts.
- Add sine, impulse, sweep, aliasing and stereo-channel fixtures.
- Compare against SciPy/reference output and measure passband/stopband, latency and CPU cost.
- Verify offline build from a pre-fetched source archive; no runtime download.
- Keep the adapter out of the bitstream/codec core until format and model quality milestones are met.

## Acceptance

- [ ] BSD-2-Clause notice and signed release evidence retained.
- [ ] No default dependency or change to existing codec behavior.
- [ ] Deterministic reference tests pass on supported platforms.
- [ ] Quality/latency benchmark results retained; no fabricated metrics.
- [ ] Existing selftests pass.
- [ ] Exact build commands, hashes, compiler and CI IDs recorded.

## Sources

- Upstream README/license/build information: https://github.com/libsndfile/libsamplerate
- Signed 0.2.2 release: https://github.com/libsndfile/libsamplerate/releases
- License history: https://github.com/libsndfile/libsamplerate/blob/master/docs/license.md

**Not run:** no build, audio tests or benchmarks were executed in the catalog audit.
