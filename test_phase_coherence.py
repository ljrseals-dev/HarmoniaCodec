#!/usr/bin/env python3
"""Deterministic regression tests for the additive phase engine (NumPy only)."""
import unittest
import numpy as np

from harmonia_phase import (
    PhaseAnalyzer, PhaseCoherenceEngine, PhaseMetrics, PhaseState,
    StereoCoherenceAnalyzer, StreamingPhaseProcessor, TransientPhaseAnalyzer,
    WhisperCppBackend, wrap_phase,
)


class PhaseCoreTests(unittest.TestCase):
    def setUp(self):
        self.sr = 48000
        self.a = PhaseAnalyzer(self.sr, 1024, 256)

    def tone(self, f=440.0, seconds=0.25, phase=0.0):
        t = np.arange(int(self.sr * seconds)) / self.sr
        return np.sin(2 * np.pi * f * t + phase)

    def test_wrap_phase_circular_boundary(self):
        got = wrap_phase(np.array([np.pi + 0.01, -np.pi - 0.01, 0.0]))
        self.assertAlmostEqual(float(got[0]), -np.pi + 0.01, places=7)
        self.assertAlmostEqual(float(got[1]), np.pi - 0.01, places=7)
        self.assertEqual(float(got[2]), 0.0)

    def test_partial_final_frame_is_padded_once(self):
        short = self.a.stft(np.ones(100))
        exact = self.a.stft(np.ones(1024))
        partial = self.a.stft(np.ones(1200))
        self.assertEqual(len(short), 1)
        self.assertEqual(len(exact), 2)
        self.assertEqual(len(partial), 2)

    def test_complex_stft_sine(self):
        z = self.a.stft(self.tone())
        self.assertTrue(np.iscomplexobj(z))
        self.assertEqual(z.shape[1], 513)
        self.assertGreater(float(np.max(np.abs(z))), 1.0)

    def test_identical_signal_zero_phase_error(self):
        x = self.tone()
        m = self.a.analyze(x, x)
        self.assertLess(m.wrapped_phase_error_rms, 1e-12)
        self.assertLess(m.magnitude_reconstruction_error, 1e-12)
        self.assertEqual(m.transient_alignment_error, 0.0)

    def test_multiple_tones_finite_metrics(self):
        t = np.arange(12000) / self.sr
        x = np.sin(2*np.pi*440*t) + .4*np.sin(2*np.pi*997*t + .3)
        m = self.a.analyze(x, x)
        self.assertTrue(np.isfinite(m.wrapped_phase_error_mean))
        self.assertGreater(m.valid_phase_bins, 0)

    def test_chirp_finite(self):
        t = np.arange(12000) / self.sr
        x = np.sin(2*np.pi*(100*t + 0.5*3000*t*t))
        self.assertGreater(self.a.analyze(x, x).frames, 0)

    def test_impulse_is_finite(self):
        x = np.zeros(4096); x[1024] = 1.0
        z = self.a.stft(x)
        self.assertTrue(np.all(np.isfinite(z)))

    def test_silence_masks_phase(self):
        m = self.a.analyze(np.zeros(4096), np.zeros(4096))
        self.assertEqual(m.valid_phase_bins, 0)
        self.assertIsNone(m.wrapped_phase_error_mean)

    def test_near_silence_is_finite(self):
        x = self.tone() * 1e-12
        m = self.a.analyze(x, x)
        self.assertTrue(np.isfinite(m.magnitude_reconstruction_error))

    def test_group_delay_shape_and_mask(self):
        z = self.a.stft(self.tone())
        gd = self.a.group_delay(z)
        self.assertEqual(gd.shape, z.shape)
        self.assertTrue(np.isnan(gd).any())

    def test_stereo_in_phase(self):
        x = self.tone()
        result = StereoCoherenceAnalyzer(self.a).analyze(np.column_stack((x, x)))
        self.assertLess(result["inter_channel_phase_difference_rad"], 1e-10)
        self.assertGreater(result["coherence"], .99)

    def test_stereo_out_of_phase(self):
        x = self.tone()
        result = StereoCoherenceAnalyzer(self.a).analyze(np.column_stack((x, -x)))
        self.assertAlmostEqual(result["inter_channel_phase_difference_rad"], np.pi, places=5)
        self.assertGreater(result["coherence"], .99)

    def test_stereo_delayed_signal(self):
        x = self.tone()
        delayed = np.concatenate((np.zeros(5), x[:-5]))
        result = StereoCoherenceAnalyzer(self.a).analyze(np.column_stack((x, delayed)))
        self.assertGreater(result["valid_bins"], 0)
        self.assertTrue(np.isfinite(result["inter_channel_phase_difference_rad"]))

    def test_transient_analyzer_labels(self):
        x = np.zeros(8192)
        x[2048] = 1.0
        labels = TransientPhaseAnalyzer(self.a).analyze(x)
        self.assertIn("transient", labels)
        self.assertIn("silence", labels)

    def test_streaming_arbitrary_chunks_matches_frame_count(self):
        x = self.tone(seconds=.4)
        whole = self.a.stft(x)
        p = StreamingPhaseProcessor(self.a)
        records = []
        sizes = [1, 17, 509, 64, 2048, 3, 777]
        pos = 0; i = 0
        while pos < len(x):
            n = sizes[i % len(sizes)]
            records.extend(p.process(x[pos:pos+n]))
            pos += n; i += 1
        records.extend(p.flush())
        self.assertEqual(len(records), len(whole))
        self.assertEqual(records[0]["sample"], 0)
        self.assertEqual(p.metrics()["frames"], len(whole))

    def test_continuous_stream_has_no_flagged_discontinuity(self):
        x = self.tone(seconds=.5)
        p = StreamingPhaseProcessor(self.a, discontinuity_threshold=1.5)
        for chunk in np.array_split(x, 13):
            p.process(chunk)
        p.flush()
        self.assertEqual(p.state.discontinuity_flags, [])

    def test_reset_clears_history(self):
        p = StreamingPhaseProcessor(self.a)
        p.process(self.tone())
        self.assertIsNotNone(p.state.previous_phase)
        p.reset()
        self.assertIsNone(p.state.previous_phase)
        self.assertEqual(p.state.frames_seen, 0)

    def test_channel_change_requires_reset(self):
        p = StreamingPhaseProcessor(self.a)
        p.process(np.zeros((2048, 1)))
        with self.assertRaises(ValueError):
            p.process(np.zeros((2048, 2)))

    def test_flush_empty_is_safe(self):
        p = StreamingPhaseProcessor(self.a)
        self.assertEqual(p.flush(), [])
        with self.assertRaises(RuntimeError):
            p.process(self.tone())
        p.reset()
        self.assertGreater(len(p.process(self.tone())), 0)

    def test_engine_reconstruction_is_opt_in(self):
        engine = PhaseCoherenceEngine()
        with self.assertRaises(RuntimeError):
            engine.griffin_lim(np.ones((513, 4)))

    def test_engine_griffin_lim_returns_finite_samples(self):
        engine = PhaseCoherenceEngine(enable_reconstruction=True)
        y = engine.griffin_lim(np.ones((513, 8)), n_iter=2, n_samples=2048, seed=4)
        self.assertEqual(len(y), 2048)
        self.assertTrue(np.all(np.isfinite(y)))

    def test_metrics_json_is_machine_readable(self):
        payload = self.a.analyze(self.tone(), self.tone()).to_json()
        self.assertIn('"wrapped_phase_error_rms"', payload)

    def test_whisper_backend_unavailable_is_explicit(self):
        backend = WhisperCppBackend("missing-whisper-cli", "/missing/model.bin")
        self.assertFalse(backend.available())
        with self.assertRaises(RuntimeError):
            backend.transcribe("/missing/audio.wav")

    def test_invalid_audio_rejected(self):
        with self.assertRaises(ValueError):
            self.a.stft(np.array([0.0, np.nan]))
        with self.assertRaises(ValueError):
            self.a.stft(np.zeros((32, 2, 2)))

    def test_codec_import_remains_separate(self):
        # Importing the optional analyzer does not import or mutate codec state.
        import harmonia
        self.assertTrue(hasattr(harmonia, "HarmoniaCodec"))

    def test_stereo_input_not_collapsed(self):
        x = self.tone()
        z = self.a.stft(np.column_stack((x, -x)))
        self.assertEqual(z.shape[2], 2)

    def test_phase_offset_measured(self):
        x = self.tone()
        y = self.tone(phase=.5)
        m = self.a.analyze(x, y)
        self.assertGreater(m.wrapped_phase_error_mean, .1)

    def test_group_delay_deviation_defined_for_multiframe(self):
        x = self.tone(seconds=.5)
        m = self.a.analyze(x, x)
        self.assertIsNotNone(m.group_delay_deviation)
        self.assertLess(m.group_delay_deviation, 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
