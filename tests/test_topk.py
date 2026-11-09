import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
from topk import compress, decompress, distortion
from aggregators.fedavg import FedAvgAggregator


class TopKTests(unittest.TestCase):
    def test_selection_ties_shapes_accounting_independence(self):
        a = np.array([[-5., 5., -3.], [2., 0., 1.]], dtype=np.float32)
        before = a.copy()
        wire, stats = compress([a, None], .5)
        restored = decompress(wire)
        np.testing.assert_array_equal(restored[0], [[-5, 5, -3], [0, 0, 0]])
        np.testing.assert_array_equal(a, before)
        self.assertIsNone(restored[1])
        self.assertEqual(stats['retained_parameters'], 3)
        self.assertEqual(len(wire), stats['values_bytes'] + stats['indices_bytes'] + stats['metadata_bytes'])
        self.assertEqual(wire, compress([a, None], .5)[0])
        np.testing.assert_array_equal(decompress(compress([a], .01)[0])[0], [[-5, 0, 0], [0, 0, 0]])

    def test_edges(self):
        for a in (np.array([2.]), np.zeros(9), np.array([]), np.array(3.)):
            for p in (.01, .05, .1, .2, .5, 1.):
                wire, stats = compress([a], p)
                restored = decompress(wire)
                self.assertEqual(restored[0].shape, a.shape)
                if p == 1:
                    np.testing.assert_array_equal(a, restored[0])
        for p in (0, -1, 1.1, float('nan'), True):
            with self.assertRaises(ValueError):
                compress([np.ones(3)], p)

    def test_weighted_fedavg(self):
        updates = {}
        for i, (w, n) in enumerate((([1., -4.], 1), ([3., 2.], 3))):
            r = decompress(compress([np.array(w)], .5)[0])
            updates[i] = dict(weights=r, delta_weights=r, num_samples=n)
        result, _ = FedAvgAggregator().aggregate(SimpleNamespace(global_weights=[np.zeros(2)]), updates)
        np.testing.assert_array_equal(result[0], [2.25, -1.])

    def test_small_vehicle_simulation(self):
        import tensorflow as tf
        from client import FLIPSClient
        from server import FLIPSServer
        from simulation import run_federated_learning
        tf.keras.utils.set_random_seed(42)
        with tempfile.TemporaryDirectory() as directory:
            config = dict(algorithm='fedavg', learning_rate=.01, local_epochs=1,
                num_rounds=2, clients_per_round=2, num_clients=2, random_seed=42,
                topk_retention_fraction=.5, run_output_dir=directory, rssi_min=-1000)
            model = tf.keras.Sequential([tf.keras.layers.Input((2,)), tf.keras.layers.Dense(2, activation='softmax')])
            model.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
            x = np.array([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=np.float32)
            y = np.array([0, 1, 1, 0])
            ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(4)
            clients = [FLIPSClient(i, dict(train_ds=ds, val_ds=ds, num_samples=4), model, config) for i in range(2)]
            server = FLIPSServer(model, config)
            if not getattr(server.delta_model, 'compiled', False):
                server.delta_model.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
            run_federated_learning(clients, server, (x, y), config)
            self.assertEqual(len(server.round_metrics), 2)
            for m in server.round_metrics:
                self.assertGreater(m['topk_total_bytes'], 0)
                self.assertEqual(m['topk_total_bytes'], sum(r['payload_bytes'] for r in m['topk_clients']))
                self.assertIn('huffman_total_bytes', m)
                self.assertTrue(np.isfinite(m['topk_loss']))

