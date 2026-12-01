"""Synchronous FedBuff-style averaging; asynchronous timing is not simulated."""
import numpy as np
from .base import BaseAggregator

class FedBuffAggregator(BaseAggregator):
    def __init__(self, config):
        self.config = config

    def aggregate(self, server, client_updates, round_num=None):
        if not client_updates:
            raise ValueError('Aggregation requires updates')
        steps = [np.zeros_like(w) for w in server.global_weights]
        for u in client_updates.values():
            for i, w in enumerate(u['weights']):
                steps[i] += w - server.global_weights[i]
        lr = self.config.get('server_learning_rate', 1.)
        return [w + lr * d / len(client_updates) for w, d in zip(server.global_weights, steps)]
