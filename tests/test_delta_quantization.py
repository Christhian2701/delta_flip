"""Focused tests for per-tensor delta quantization and clipping."""
import gzip
import pickle
import unittest

import numpy as np

from compression import Codec, validate_config


class DeltaQuantizationTests(unittest.TestCase):
    @staticmethod
    def payload(wire):
        return pickle.loads(gzip.decompress(wire))

    @staticmethod
    def wire(payload):
        return gzip.compress(pickle.dumps(payload), mtime=0)

    def test_per_tensor_round_trip_preserves_small_updates(self):
        reference = [
            np.zeros((2, 2), dtype=np.float32),
            np.zeros(3, dtype=np.float64),
        ]
        weights = [
            np.array([[1e-4, -2e-4], [3e-4, -4e-4]], dtype=np.float32),
            np.array([10., -5., 2.5], dtype=np.float64),
        ]
        codec = Codec(dict(training_pipeline='delta_gzip', clip_percentile=None))
        wire, _ = codec.encode(weights, reference)
        restored = codec.decode(wire, reference, [True, True])

        packet = self.payload(wire)
        self.assertEqual(packet['scales'].dtype, np.float32)
        self.assertEqual(packet['scales'].shape, (2,))
        for expected, actual, scale in zip(weights, restored, packet['scales']):
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, expected.dtype)
            np.testing.assert_allclose(actual, expected, atol=float(scale) / 2 + 1e-10)
        self.assertTrue(np.any(restored[0] != 0))

        deltas = np.concatenate([w.ravel() for w in weights])
        global_scale = np.max(np.abs(deltas)) / 127.
        legacy_small = np.clip(
            np.round(weights[0] / global_scale), -127, 127).astype(np.int8)
        self.assertTrue(np.all(legacy_small == 0))

    def test_zero_delta_tensor_uses_zero_scale(self):
        reference = [
            np.ones(8, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
        ]
        weights = [reference[0].copy(), np.array([1., -1.], dtype=np.float32)]
        codec = Codec(dict(training_pipeline='delta_gzip', clip_percentile=99.9))
        wire, _ = codec.encode(weights, reference)
        packet = self.payload(wire)
        restored = codec.decode(wire, reference, [True, True])

        self.assertEqual(packet['scales'][0], 0.)
        np.testing.assert_array_equal(restored[0], reference[0])
        self.assertTrue(np.all(np.isfinite(restored[0])))

    def test_percentile_clipping_changes_outlier_behavior(self):
        reference = [np.zeros(1001, dtype=np.float32)]
        weights = [np.ones(1001, dtype=np.float32)]
        weights[0][-1] = 1000.
        unclipped = Codec(dict(training_pipeline='delta_gzip', clip_percentile=None))
        clipped = Codec(dict(training_pipeline='delta_gzip', clip_percentile=99.9))

        wire_unclipped, _ = unclipped.encode(weights, reference)
        wire_clipped, _ = clipped.encode(weights, reference)
        restored_unclipped = unclipped.decode(wire_unclipped, reference, [True])[0]
        restored_clipped = clipped.decode(wire_clipped, reference, [True])[0]
        scale_unclipped = self.payload(wire_unclipped)['scales'][0]
        scale_clipped = self.payload(wire_clipped)['scales'][0]

        self.assertGreater(scale_unclipped, scale_clipped)
        self.assertTrue(np.all(restored_unclipped[:-1] == 0.))
        np.testing.assert_allclose(restored_clipped[:-1], 1., atol=1e-6)
        self.assertLess(restored_clipped[-1], weights[0][-1])

    def test_scale_metadata_validation_and_old_packet_rejection(self):
        reference = [np.zeros(2, dtype=np.float32)]
        weights = [np.array([1., -1.], dtype=np.float32)]
        codec = Codec(dict(training_pipeline='delta_gzip', clip_percentile=None))
        wire, _ = codec.encode(weights, reference)
        packet = self.payload(wire)

        malformed = dict(packet)
        malformed['scales'] = np.array([], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, 'scale count'):
            codec.decode(self.wire(malformed), reference, [True])

        for invalid in (-1., np.nan, np.inf):
            malformed = dict(packet)
            malformed['scales'] = np.array([invalid], dtype=np.float32)
            with self.assertRaisesRegex(ValueError, 'quantization scales'):
                codec.decode(self.wire(malformed), reference, [True])

        old_packet = dict(packet)
        del old_packet['scales']
        old_packet['scale'] = 1.
        with self.assertRaises(ValueError):
            codec.decode(self.wire(old_packet), reference, [True])

    def test_clip_percentile_configuration(self):
        for value in (None, 99.5, 99.9, 100):
            self.assertEqual(
                validate_config(dict(training_pipeline='delta_gzip', clip_percentile=value)),
                'delta_gzip')
        for value in (0, -1, 100.1, np.nan, True, '99.9'):
            with self.assertRaisesRegex(ValueError, 'clip_percentile'):
                validate_config(dict(training_pipeline='delta_gzip', clip_percentile=value))


if __name__ == '__main__':
    unittest.main()
