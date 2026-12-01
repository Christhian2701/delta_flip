"""Sample-weighted aggregation of decoded client models."""
import numpy as np
from .base import BaseAggregator

class FedAvgAggregator(BaseAggregator):
    def aggregate(self, server, client_updates, round_num=None):
        total = sum(u['num_samples'] for u in client_updates.values())
        if total <= 0:
            raise ValueError('Aggregation requires positive sample count')
        result = [np.zeros_like(w) for w in server.global_weights]
        for u in client_updates.values():
            for i, w in enumerate(u['weights']):
                result[i] += w * (u['num_samples'] / total)
        return result
