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
from aggregators.delta_decompress import delta_decompress
from huffman import decode as huffman_decode
from topk import measure as measure_topk, distortion, validate_fraction
from pathlib import Path
import uuid

import gzip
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
        self.topk_fraction = validate_fraction(config.get('topk_retention_fraction', 0.1))
        self.trace_dir = Path(config.get('run_output_dir', 'new_results')) / ('traces_' + uuid.uuid4().hex)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.config = dict(config, trace_dir=str(self.trace_dir))
        self.topk_model = keras.models.clone_model(model)
        self.topk_model.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        self.num_rounds = config['num_rounds']
        self.clients_per_round = config['clients_per_round']
        self.delta_model = keras.models.clone_model(model)
        self.server_momentum = config.get('server_momentum', 0.9)
        self.initial_lr = config.get('learning_rate', 0.01)

        # Metrics tracking
        self.round_metrics = []
        self.global_weights = model.get_weights()
        self.delta_weights = model.get_weights()

        # Vetor de velocidade para o uso de momentum
        self.global_velocity = [np.zeros_like(w) for w in self.global_weights]

        # 2206 -------
        # adicionando para lidar com problemas do batchnorm e server momentum.

        self.trainable_indices = []
        trainable_names = [v.name for v in self.global_model.trainable_variables]

        for i, var in enumerate(self.global_model.weights):
            if var.name in trainable_names:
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
        """
        Run one federated learning round.
        Phase 2: Adds weighted aggregation
        Phase 3: Accepts externally selected clients (mobility-aware)
        """
        # Select clients
        if selected_clients is None:
            selected_clients = self.select_clients(clients)
            
        selected_ids = [c.client_id for c in selected_clients]
        
        # FedLama: Determine active layers
        active_indices = None
        if isinstance(self.aggregator, FedLamaAggregator):
            active_indices = self.aggregator.get_active_indices(round_num, self.global_model)

        # Get current global weights
        self.global_weights = self.global_model.get_weights()

        # Client updates
        client_updates = {} # Changed to dictionary for easier access by client_id
        total_compressed_size = 0
        pipeline_totals = dict(full_serialized=0, full_gzip=0, delta_gzip=0, huffman=0)
        topk_updates, topk_records = {}, []

        current_lr = self.get_cosine_lr(round_num, self.num_rounds, lr_max=self.initial_lr)

        #self.config['learning_rate'] = current_lr
        
        for client in selected_clients:
            client.config = dict(client.config, trace_dir=str(self.trace_dir))
            # Phase 2 & 3: Get contact time from client propery
            # In Phase 3 this comes from vehicle mobility and is set before calling run_round

            #tentando forçar update no keras
            #keras.backend.set_value(client.model.optimizer.learning_rate, current_lr)
            try:
                client.model.optimizer.learning_rate.assign(current_lr)
            except AttributeError:
                client.model.optimizer.learning_rate = current_lr

            contact_time = getattr(client, 'contact_time', 1.0)
            
            local_weights, num_samples, importance, size, deltas_dictionary = client.train_local(
                self.global_weights, 
                active_indices=active_indices, round_num=round_num
            )
            
            # If size is 0 (uncompressed fedavg), estimate raw size
            if size == 0:
                # Estimate float32 size
                # Handle None in local_weights for FedLama
                size = sum([w.size * 4 for w in local_weights if w is not None])
            
            client_updates[client.client_id] = {
                'weights': local_weights,
                'num_samples': num_samples,
                'importance': importance,
                'contact_time': contact_time,
                'deltas_dictionary': deltas_dictionary
            }
            total_compressed_size += size
            reconstructed, topk_record = measure_topk(local_weights, self.topk_fraction, client.topk_payload)
            original_bytes = len(pickle.dumps(local_weights))
            topk_record.update(original_payload_bytes=original_bytes,
                compression_ratio=original_bytes / topk_record['payload_bytes'],
                compression_percentage=100 * (1 - topk_record['payload_bytes'] / original_bytes),
                algorithm=self.config.get('algorithm'), pipeline='topk', round=round_num,
                client_id=client.client_id, random_seed=self.config.get('random_seed'),
                representation='full_weights', granularity='global', error_feedback=False)
            topk_records.append(topk_record)
            # Missing FedLAMA tensors retain the baseline only for this diagnostic FedAvg.
            dense = [g.copy() if w is None else w for g, w in zip(self.global_weights, reconstructed)]
            topk_updates[client.client_id] = dict(weights=dense, delta_weights=dense, num_samples=num_samples)
            path = self.trace_dir / 'topk_compression_track.csv'
            with path.open('a', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=topk_record.keys())
                if stream.tell() == 0:
                    writer.writeheader()
                writer.writerow(topk_record)
            # A parallel transport experiment; verify lossless server receipt.
            serialized, wire = client.huffman_payload(local_weights)
            if huffman_decode(wire) != serialized:
                raise ValueError('Huffman transport round-trip failed')
            sizes = {
                'full_serialized': len(serialized),
                'full_gzip': len(gzip.compress(serialized)),
                'delta_gzip': (len(gzip.compress(pickle.dumps(deltas_dictionary)))
                               if deltas_dictionary is not None else None),
                'huffman': len(wire),
            }
            for key, value in sizes.items():
                if value is None or pipeline_totals[key] is None:
                    pipeline_totals[key] = None
                else:
                    pipeline_totals[key] += value
            record = {'algorithm': self.config.get('algorithm'),
                      'round': round_num, 'client_id': client.client_id,
                      **{key + '_bytes': value for key, value in sizes.items()}}
            filename = self.trace_dir / 'pipeline_compression_track.csv'
            needs_header = not os.path.exists(filename) or os.path.getsize(filename) == 0
            with open(filename, 'a', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=record.keys())
                if needs_header:
                    writer.writeheader()
                writer.writerow(record)

        # 3. Aggregate using Strategy Pattern
        '''self.global_weights, self.delta_weights = self.aggregator.aggregate(self, client_updates, round_num=round_num)'''

        #Setup server side compression comparison, setting up as to avoid changing the 
        # flow of the code

        self.server_size_comparison(client_updates, round_num)



        # 2.5 rebuilding client updates from deltas_dictionary
        # idea is to simplify code and be able to handle standard and delta
        # pipelines the same way in tha aggregators

        for id in client_updates:
            if client_updates[id]['deltas_dictionary'] is not None:
                try:
                    client_updates[id]['delta_weights'] = delta_decompress(client_updates[id]['deltas_dictionary'], self.global_weights)                   
                except Exception as e:
                    print(f"Error decompressing deltas for client {id}: {e}")
                else:
                    client_updates[id]['deltas_dictionary'] = None
                    #print(f"Client {id} deltas properly handled")


        topk_weights, _ = FedAvgAggregator().aggregate(self, topk_updates, round_num)
        reference_updates = {}
        for key, update in client_updates.items():
            weights = [g.copy() if w is None else w for g, w in zip(self.global_weights, update['weights'])]
            reference_updates[key] = dict(weights=weights, delta_weights=weights, num_samples=update['num_samples'])
        reference_weights, _ = FedAvgAggregator().aggregate(self, reference_updates, round_num)
        aggregation_error = distortion(reference_weights, topk_weights)
        self.topk_model.set_weights(topk_weights)
        result = self.aggregator.aggregate(self, client_updates, round_num=round_num)

        if isinstance(result, tuple):
            #self.global_weights, self.delta_weights = result
            aggregated_weights, self.delta_weights = result
            self.delta_model.set_weights(self.delta_weights)
            #print("DELTAS INDENTIFIED")
        else:
            #no deltas yet
            self.global_weights = result
            self.delta_model.set_weights(self.global_weights)

        #adição de momentum no servidor

        '''for i in range(len(self.global_weights)):
            raw_step = aggregated_weights[i] - self.global_weights[i]

            self.global_velocity[i] = (self.server_momentum * self.global_velocity[i]) + raw_step

            self.global_weights[i] += self.global_velocity[i]'''
        
        for i in range(len(self.global_weights)):
            if i in self.trainable_indices:
                raw_step = aggregated_weights[i] - self.global_weights[i]
                
                self.global_velocity[i] = (self.server_momentum * self.global_velocity[i]) + raw_step

                self.global_weights[i] = self.global_weights[i] + self.global_velocity[i]
            else:
                # Bypass momentum for Batch Normalization statistics
                self.global_velocity[i] = np.zeros_like(self.global_velocity[i]) # Keep zero
                self.global_weights[i] = aggregated_weights[i] # Just accept the raw variance

        #ver se n precisa atualizar os pesos de delta

        
        # FedLama: Update intervals
        if isinstance(self.aggregator, FedLamaAggregator) and active_indices:
             self.aggregator.update_intervals(active_indices, round_num)

        # Update global model
        #self.global_model.set_weights(self.global_weights)
        self.global_model.set_weights(self.global_weights) #mudança pra momentum
        #self.delta_model.set_weights(self.delta_weights)

        # Evaluate
        X_test, y_test = test_data
        test_loss, test_accuracy = self.global_model.evaluate(
            X_test, y_test, verbose=0
        )
        global_predictions = self.global_model.predict(X_test, verbose=0)
        y_pred = np.argmax(global_predictions, axis=1)
        classification_metrics = self._compute_classification_metrics(y_test, y_pred)

        # Evaluate delta
        delta_loss, delta_accuracy = self.delta_model.evaluate(
            X_test, y_test, verbose=0
        )

        total_selected_samples = sum(c.num_samples for c in selected_clients)
        avg_local_loss = 0.0
        if total_selected_samples > 0:
            avg_local_loss = sum(
                c.local_loss * c.num_samples for c in selected_clients
            ) / total_selected_samples

        # Collect metrics
        metrics = {
            'round': round_num,
            'test_accuracy': float(test_accuracy),
            'test_loss': float(test_loss),
            'num_selected_clients': len(selected_clients),
            'avg_compression_bytes': total_compressed_size / len(selected_clients),
            'avg_local_accuracy': float(np.mean([c.local_accuracy for c in selected_clients])),
            'avg_local_loss': float(avg_local_loss),
            'delta_accuracy': float(delta_accuracy),
            'delta_loss': float(delta_loss),
        }
        metrics.update(classification_metrics)
        topk_loss, topk_accuracy = self.topk_model.evaluate(X_test, y_test, verbose=0)
        predictions = np.argmax(self.topk_model.predict(X_test, verbose=0), axis=1)
        metrics.update(topk_loss=float(topk_loss), topk_accuracy=float(topk_accuracy),
                       topk_retention_fraction=self.topk_fraction,
                       topk_total_bytes=sum(r['payload_bytes'] for r in topk_records),
                       topk_retained_parameters=sum(r['retained_parameters'] for r in topk_records),
                       topk_clients=topk_records, random_seed=self.config.get('random_seed'))
        metrics['topk_avg_bytes'] = metrics['topk_total_bytes'] / len(topk_records)
        metrics.update({'topk_' + k: v for k, v in self._compute_classification_metrics(y_test, predictions).items()})
        metrics.update({'topk_aggregation_' + k: v for k, v in aggregation_error.items()})
        for key, value in pipeline_totals.items():
            metrics[key + '_total_bytes'] = value
            metrics[key + '_avg_bytes'] = value / len(selected_clients) if value is not None else None

        self.round_metrics.append(metrics)

        return metrics
    
    def server_size_comparison(self, client_updates, round_num=0):

        for client_id, update in client_updates.items():
            # for each client, mirrors the compression comparison done on the client side

            #print(f'Client {client_id} keys: {update.keys()}')

            #standard_serialized = pickle.dumps(update['weights'])
            standard_serialized =[]

            for peso in update['weights']:
                if peso is not None:
                    standard_serialized.append(peso.astype(np.float16))             

            standard_serialized = pickle.dumps(standard_serialized)
            standard_compressed = gzip.compress(standard_serialized)
            standard_size_bytes = len(standard_compressed)

            if standard_serialized is None:
                delta_size_bytes = standard_size_bytes
                
            else:

                delta_serialized = pickle.dumps(update['deltas_dictionary'])
                delta_compressed = gzip.compress(delta_serialized)
                delta_size_bytes = len(delta_compressed)

            compression_info = {
                'algorithm': self.config.get('algorithm', 'Indefinido'),
                'round': round_num,
                'client_id': client_id,
                'standard_size_bytes': standard_size_bytes,
                'delta_size_bytes': delta_size_bytes,
                'reduction_percent': (1 - delta_size_bytes / standard_size_bytes) * 100 if standard_size_bytes > 0 else 0
            }

            csv_filename = self.trace_dir / 'server_compression_track.csv'
            file_exists = os.path.isfile(csv_filename)

            with open(csv_filename, mode="a", newline="", encoding="utf-8") as csv_file:
            
                fieldnames = compression_info.keys()
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                writer.writerow(compression_info)



            
        
