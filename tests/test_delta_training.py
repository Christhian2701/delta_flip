"""Selected codecs must drive subsequent training rounds."""
import tempfile
import os
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
import tensorflow as tf
from client import FLIPSClient
from server import FLIPSServer
from compression import Codec, validate_config
from types import SimpleNamespace
from aggregators.fedlama import FedLamaAggregator


class CompressionTests(unittest.TestCase):
    def test_runner_all_methods(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import run_experiment as runner
        x = np.eye(2, dtype=np.float32)
        y = np.array([0, 1])
        raw = {i: dict(X_train=x, y_train=y, X_val=x, y_val=y, num_samples=2) for i in range(2)}
        def datasets(data, batch_size, augment):
            ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(2)
            return {i: dict(train_ds=ds, val_ds=ds, num_samples=2) for i in data}
        def build(**kwargs):
            return tf.keras.Sequential([tf.keras.layers.Input((2,)), tf.keras.layers.Dense(2, activation='softmax')])
        for method in ('delta_gzip', 'huffman', 'topk'):
            with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                config = dict(training_pipeline=method, dataset='cifar10', random_seed=42,
                    num_clients=2, clients_per_round=2, num_rounds=1, local_epochs=1,
                    learning_rate=.01, batch_size=2, alpha_dirichlet=.5, rssi_min=-1000,
                    topk_retention_fraction=.5)
                stack.enter_context(patch.object(runner, 'load_config', return_value=config))
                stack.enter_context(patch.object(runner, 'load_dataset_noniid', return_value=(raw, (x, y), {})))
                stack.enter_context(patch.object(runner, 'create_tf_datasets', side_effect=datasets))
                stack.enter_context(patch.object(runner, 'build_cnn', side_effect=build))
                cwd = os.getcwd()
                try:
                    os.chdir(directory)
                    runner.main(SimpleNamespace(config='unused', rounds=None, clients=None,
                                                epochs=None, clients_per_round=None, mu=None))
                    run = next(Path('new_results').iterdir())
                    metrics = json.loads((run / 'metrics.json').read_text())
                    self.assertEqual(set(metrics), {'fedavg', 'fedbuff'})
                    for rows in metrics.values():
                        self.assertEqual(rows[0]['training_pipeline'], method)
                    self.assertEqual(json.loads((run / 'config.json').read_text())['training_pipeline'], method)
                    for f in run.glob('final_confusion_matrix*.json'):
                        self.assertEqual(json.loads(f.read_text())['training_pipeline'], method)
                finally:
                    os.chdir(cwd)

    def test_codecs_and_masks(self):
        ref = [np.zeros(3, dtype=np.float32), np.ones(1, dtype=np.float32)]
        weights = [np.array([1., .001, -.23], dtype=np.float32), None]
        for method in ('delta_gzip', 'huffman', 'topk'):
            c = Codec(dict(training_pipeline=method, topk_retention_fraction=1.))
            wire, _ = c.encode(weights, ref)
            restored = c.decode(wire, ref, [True, False])
            self.assertIsNone(restored[1])
            if method == 'delta_gzip':
                np.testing.assert_allclose(restored[0], weights[0], atol=1/254 + 1e-7)
            elif method == 'huffman':
                np.testing.assert_array_equal(restored[0], weights[0].astype(np.float16).astype(np.float32))
            else:
                np.testing.assert_array_equal(restored[0], weights[0])
            with self.assertRaises(ValueError):
                c.decode(b'broken', ref, [True, False])
            with self.assertRaises(ValueError):
                c.decode(wire, ref, [True, True])
            for w in ([None, None], [np.zeros(3, dtype=np.float32), None]):
                wire, _ = c.encode(w, ref)
                r = c.decode(wire, ref, [a is not None for a in w])
                self.assertIsNone(r[1])
        with self.assertRaises(ValueError):
            validate_config(dict(training_pipeline='unknown'))
        validate_config(dict(training_pipeline='huffman', topk_retention_fraction=-1))

    def test_feedback_selected_only_and_aggregation(self):
        for method in ('delta_gzip', 'huffman', 'topk'):
            for algorithm in ('fedavg', 'fedbuff'):
                with self.subTest(method=method, algorithm=algorithm), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                    config = dict(training_pipeline=method, algorithm=algorithm, learning_rate=.01,
                        local_epochs=1, num_rounds=2, clients_per_round=2, server_momentum=0.,
                        run_output_dir=directory, topk_retention_fraction=.5)
                    model = tf.keras.Sequential([tf.keras.layers.Input((2,)),
                        tf.keras.layers.Dense(2, activation='softmax', use_bias=False)])
                    model.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
                    model.set_weights([np.zeros((2, 2), dtype=np.float32)])
                    x, y = np.eye(2, dtype=np.float32), np.array([0, 1])
                    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(2)
                    clients = [FLIPSClient(i, dict(train_ds=ds, val_ds=ds, num_samples=n), model, config)
                               for i, n in enumerate((1, 3))]
                    self.assertIsNot(clients[0].model, clients[1].model)
                    server = FLIPSServer(model, config)
                    refs = [[], []]
                    for i, client in enumerate(clients):
                        def train(reference, active_indices=None, round_num=0, i=i, client=client):
                            refs[i].append(reference[0].copy())
                            return [reference[0] + (i + 1) * np.array([[1., .003], [.002, 0.]], dtype=np.float32)], client.num_samples, {}
                        client.train_local = train
                    if method != 'huffman':
                        stack.enter_context(patch('compression.huffman.encode', side_effect=AssertionError('unselected')))
                    if method != 'topk':
                        stack.enter_context(patch('compression.topk.compress', side_effect=AssertionError('unselected')))
                    if method != 'delta_gzip':
                        stack.enter_context(patch('compression.gzip.compress', side_effect=AssertionError('unselected')))
                    previous = model.get_weights()[0]
                    for t in range(2):
                        # Independent expected weighted/equal aggregate of selected-codec reconstructions.
                        decoded = []
                        for i in range(2):
                            w, _, _ = clients[i].train_local([previous])
                            wire, _ = server.codec.encode(w, [previous])
                            decoded.append(server.codec.decode(wire, [previous], [True])[0])
                            refs[i].pop()
                        expected = (decoded[0] + 3*decoded[1])/4 if algorithm == 'fedavg' else (decoded[0]+decoded[1])/2
                        m = server.run_round(t, clients, (x, y), clients)
                        np.testing.assert_allclose(model.get_weights()[0], expected, atol=1e-6)
                        np.testing.assert_array_equal(refs[0][-1], previous)
                        self.assertEqual(m['training_pipeline'], method)
                        self.assertIn('f1_macro', m)
                        self.assertNotIn('delta_accuracy', m)
                        self.assertEqual(m['compression_total_bytes'], sum(r['payload_bytes'] for r in m['compression_clients']))
                        previous = model.get_weights()[0]

    def test_fedlama_inactive(self):
        ref = [np.array([1.], dtype=np.float32), np.array([2.], dtype=np.float32)]
        model = SimpleNamespace(get_weights=lambda: ref)
        for method in ('delta_gzip', 'huffman', 'topk'):
            codec = Codec(dict(training_pipeline=method, topk_retention_fraction=1.))
            wire, _ = codec.encode([ref[0] + 1, None], ref)
            w = codec.decode(wire, ref, [True, False])
            agg = FedLamaAggregator({})
            agg.get_active_indices(0, model)
            result = agg.aggregate(SimpleNamespace(global_weights=ref), {0:dict(weights=w, num_samples=1)})
            np.testing.assert_array_equal(result[1], ref[1])
