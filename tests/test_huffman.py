import pickle
import unittest
import numpy as np
from huffman import encode, decode


class HuffmanTests(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(42)
        for raw in (b'', b'x', b'x' * 1000, bytes(range(256)),
                    rng.bytes(10000), b'zero' * 1000):
            with self.subTest(length=len(raw)):
                self.assertEqual(decode(encode(raw)), raw)

    def test_model_metadata_and_inactive_layers(self):
        weights = [np.zeros((20, 30), dtype=np.float16), None,
                   np.array([-1.25, 0, 3.5], dtype=np.float16)]
        wire = encode(pickle.dumps(weights))
        restored = pickle.loads(decode(wire))
        self.assertIsNone(restored[1])
        for i in (0, 2):
            np.testing.assert_array_equal(weights[i], restored[i])
            self.assertEqual(weights[i].dtype, restored[i].dtype)

    def test_truncated_payload(self):
        with self.assertRaises(ValueError):
            decode(encode(bytes(range(256)))[:-1])


if __name__ == '__main__':
    unittest.main()
