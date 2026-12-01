"""
FLIPS Server implementation.
"""
import numpy as np
import tensorflow as tf
from aggregators.fedavg import FedAvgAggregator
from aggregators.fedbuff import FedBuffAggregator
from aggregators.flips_aggregator import FLIPSAggregator
from aggregators.fedprox import FedProxAggregator
from aggregators.fedlama import FedLamaAggregator
from topk import distortion
from compression import Codec
import time
from pathlib import Path
import uuid

import pickle
import os
import csv
import math
from sklearn.metrics import f1_score, precision_score, recall_score

from tensorflow import keras


class FLIPSServer:
    """
    FLIPS Server - handles model aggregation and global model management.

    Phase 1: FedAvg aggregation
    Phase 2: Will add importance-weighted aggregation
    Phase 3: Will add client selection based on mobility/network
    """

    def __init__(self, model, config):
        """
        Initialize FLIPS server.

        Args:
            model: Global Keras model
            config: Configuration dict
        """
        self.global_model = model
        self.config = config
        self.codec = Codec(config)
        self.trace_dir = Path(config.get('run_output_dir', 'new_results')) / ('traces_' + uuid.uuid4().hex)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.config = dict(config, trace_dir=str(self.trace_dir))
        self.num_rounds = config['num_rounds']
        self.clients_per_round = config['clients_per_round']
        self.server_momentum = config.get('server_momentum', 0.9)
        self.initial_lr = config.get('learning_rate', 0.01)

        # Metrics tracking
        self.round_metrics = []
        self.global_weights = model.get_weights()

        # Vetor de velocidade para o uso de momentum
        self.global_velocity = [np.zeros_like(w) for w in self.global_weights]

        # 2206 -------
        # adicionando para lidar com problemas do batchnorm e server momentum.

        self.trainable_indices = []
        trainable_ids = {id(v) for v in self.global_model.trainable_variables}

        for i, var in enumerate(self.global_model.weights):
            if id(var) in trainable_ids:
                self.trainable_indices.append(i)

        # 2206 -------
        
        # Initialize Aggregator Strategy
        self.aggregator = self._get_aggregator()

    @staticmethod
    def _compute_classification_metrics(y_true, y_pred):
        """Compute round-level multiclass classification metrics."""
        return {
            'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
            'f1_weighted': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
            'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
            'precision_weighted': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
            'recall_macro': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
            'recall_weighted': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
        }

    @staticmethod #tentando rodar passar lr_decay pro client
    def get_cosine_lr(current_round, max_rounds, lr_max=0.01, lr_min=0.001):
        """Calculates the decayed learning rate for the current round."""
        progress = current_round / max_rounds
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return lr_min + (lr_max - lr_min) * cosine_decay

    def _get_aggregator(self):
        algo = self.config.get('algorithm', 'flips')
        if algo == 'fedavg':
            return FedAvgAggregator()
        elif algo == 'fedbuff':
            return FedBuffAggregator(self.config)
        elif algo == 'fedprox':
            return FedProxAggregator()
        elif algo == 'fedlama':
            return FedLamaAggregator(self.config)
        else:
            return FLIPSAggregator(self.config)

    def select_clients(self, clients):
        """
        Select clients for this round.
        Phase 1: Random selection
        Phase 3: Will add intelligent selection based on RSSI, mobility, etc.
        """
        # Random selection for now
        indices = np.random.choice(
            len(clients),
            size=min(self.clients_per_round, len(clients)),
            replace=False
        )
        return [clients[i] for i in indices]

    def run_round(self, round_num, clients, test_data, selected_clients=None):
        selected = self.select_clients(clients) if selected_clients is None else selected_clients
        if not selected:
            raise ValueError('A round requires selected clients')
        active = (self.aggregator.get_active_indices(round_num, self.global_model)
                  if isinstance(self.aggregator, FedLamaAggregator) else None)
        self.global_weights = self.global_model.get_weights()
        updates, records = {}, []
        lr = self.get_cosine_lr(round_num, self.num_rounds, lr_max=self.initial_lr)
        for client in selected:
            client.model.optimizer.learning_rate.assign(lr)
            weights, count, importance = client.train_local(
                self.global_weights, active_indices=active, round_num=round_num)
            mask = [w is not None for w in weights]
            start = time.perf_counter()
            wire, extra = self.codec.encode(weights, self.global_weights)
            encode_seconds = time.perf_counter() - start
            start = time.perf_counter()
            received = self.codec.decode(wire, self.global_weights, mask)
            decode_seconds = time.perf_counter() - start
            original_bytes = len(pickle.dumps(weights))
            record = dict(algorithm=self.config.get('algorithm', 'flips'),
                training_pipeline=self.codec.method, round=round_num, client_id=client.client_id,
                payload_bytes=len(wire), original_payload_bytes=original_bytes,
                baseline='outgoing_weights_pickle_original_dtype',
                reduction_percent=100 * (1 - len(wire) / original_bytes),
                compression_ratio=original_bytes / len(wire),
                compression_seconds=encode_seconds, decompression_seconds=decode_seconds,
                **distortion(weights, received))
            record.update(extra)
            records.append(record)
            updates[client.client_id] = dict(weights=received, num_samples=count,
                importance=importance, contact_time=client.contact_time)
        path = self.trace_dir / 'compression_track.csv'
        with path.open('a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerows(records)
        aggregated = self.aggregator.aggregate(self, updates, round_num)
        for i, w in enumerate(aggregated):
            if i in self.trainable_indices:
                step = w - self.global_weights[i]
                self.global_velocity[i] = self.server_momentum * self.global_velocity[i] + step
                self.global_weights[i] += self.global_velocity[i]
            else:
                self.global_velocity[i] = np.zeros_like(w)
                self.global_weights[i] = w
        self.global_model.set_weights(self.global_weights)
        if active:
            self.aggregator.update_intervals(active, round_num)
        x, y = test_data
        loss, accuracy = self.global_model.evaluate(x, y, verbose=0)
        predictions = np.argmax(self.global_model.predict(x, verbose=0), axis=1)
        samples = sum(c.num_samples for c in selected)
        metrics = dict(round=round_num, training_pipeline=self.codec.method,
            test_accuracy=float(accuracy), test_loss=float(loss),
            num_selected_clients=len(selected),
            compression_total_bytes=sum(r['payload_bytes'] for r in records),
            avg_compression_bytes=sum(r['payload_bytes'] for r in records) / len(records),
            compression_clients=records,
            avg_local_accuracy=float(np.mean([c.local_accuracy for c in selected])),
            avg_local_loss=sum(c.local_loss * c.num_samples for c in selected) / samples if samples else 0.,
            random_seed=self.config.get('random_seed'))
        metrics.update(self._compute_classification_metrics(y, predictions))
        self.round_metrics.append(metrics)
        return metrics



            
        
