"""Selected update transport. Pickle payloads are trusted internal simulation data."""
import gzip
import pickle
import numpy as np
import huffman
import topk


def validate_clip_percentile(value):
    """Validate the optional per-tensor delta clipping percentile."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError('clip_percentile must be a number in (0, 100] or null')
    value = float(value)
    if not np.isfinite(value) or not 0 < value <= 100:
        raise ValueError('clip_percentile must be a number in (0, 100] or null')
    return value


def validate_config(config):
    method = config.get('training_pipeline', 'delta_gzip')
    if method not in ('delta_gzip', 'huffman', 'topk'):
        raise ValueError('training_pipeline must be delta_gzip, huffman, or topk')
    if method == 'topk':
        topk.validate_fraction(config.get('topk_retention_fraction', .1))
    validate_clip_percentile(config.get('clip_percentile', 99.9))
    return method


def validate_weights(weights, reference, mask):
    if len(weights) != len(reference) or len(mask) != len(reference):
        raise ValueError('Tensor count mismatch')
    for w, ref, active in zip(weights, reference, mask):
        if (w is not None) != active:
            raise ValueError('Active tensor mask mismatch')
        if w is not None and (np.shape(w) != ref.shape or not np.all(np.isfinite(w))):
            raise ValueError('Invalid tensor shape or nonfinite weights')


class Codec:
    def __init__(self, config):
        self.method = validate_config(config)
        self.fraction = config.get('topk_retention_fraction', .1)
        self.clip_percentile = validate_clip_percentile(
            config.get('clip_percentile', 99.9))

    def encode(self, weights, reference):
        mask = [w is not None for w in weights]
        validate_weights(weights, reference, mask)
        if self.method == 'topk':
            return topk.compress(weights, self.fraction)
        if self.method == 'huffman':
            raw = pickle.dumps([None if w is None else w.astype(np.float16) for w in weights])
            return huffman.encode(raw), {}
        quantized = []
        scales = np.zeros(len(reference), dtype=np.float32)
        for index, (w, ref) in enumerate(zip(weights, reference)):
            if w is None:
                continue
            delta = np.asarray(w) - np.asarray(ref)
            abs_delta = np.abs(delta)
            if not abs_delta.size:
                maximum = 0.
            elif self.clip_percentile is None:
                maximum = float(np.max(abs_delta))
            else:
                maximum = float(np.percentile(abs_delta, self.clip_percentile))
            if maximum == 0.:
                values = np.zeros(delta.shape, dtype=np.int8)
            else:
                scales[index] = np.float32(maximum / 127.)
                values = np.clip(
                    np.round(delta / scales[index]), -127, 127).astype(np.int8)
            quantized.append(values.ravel())
        values = (np.concatenate(quantized)
                  if quantized else np.array([], dtype=np.int8))
        encoded, i = [], 0
        while i < len(values):
            if values[i] != 0:
                encoded.append(int(values[i]))
                i += 1
            else:
                end = i
                while end < len(values) and values[end] == 0:
                    end += 1
                count = end - i
                while count:
                    chunk = min(count, 127)
                    encoded.extend([-128, chunk])
                    count -= chunk
                i = end
        payload = dict(mask=mask, shapes=[list(w.shape) if w is not None else None for w in weights],
                       scales=scales, vector=encoded)
        return gzip.compress(pickle.dumps(payload), mtime=0), {}

    def decode(self, wire, reference, mask):
        try:
            if self.method == 'topk':
                weights = topk.decompress(wire)
            elif self.method == 'huffman':
                weights = pickle.loads(huffman.decode(wire))
            else:
                data = pickle.loads(gzip.decompress(wire))
                if data['mask'] != mask or data['shapes'] != [
                        list(r.shape) if active else None for r, active in zip(reference, mask)]:
                    raise ValueError('Delta metadata mismatch')
                scales = np.asarray(data['scales'])
                if scales.shape != (len(reference),):
                    raise ValueError('Delta scale count mismatch')
                if not np.all(np.isfinite(scales)) or np.any(scales < 0):
                    raise ValueError('Invalid quantization scales')
                values, flat, i = data['vector'], [], 0
                expected = sum(r.size for r, active in zip(reference, mask) if active)
                while i < len(values):
                    v = values[i]
                    i += 1
                    if v == -128:
                        count = values[i]
                        i += 1
                        if not isinstance(count, int) or not 1 <= count <= 127:
                            raise ValueError('Invalid zero run')
                        flat.extend([0] * count)
                    else:
                        if not isinstance(v, int) or not -127 <= v <= 127:
                            raise ValueError('Invalid quantized value')
                        flat.append(v)
                    if len(flat) > expected:
                        raise ValueError('Delta length exceeds tensor sizes')
                if len(flat) != expected:
                    raise ValueError('Delta length mismatch')
                flat = np.asarray(flat, dtype=np.int8)
                weights, offset = [], 0
                for index, (ref, active) in enumerate(zip(reference, mask)):
                    if active:
                        quantized = flat[offset:offset + ref.size].reshape(ref.shape)
                        delta = quantized.astype(np.float32) * scales[index]
                        weights.append(ref + delta)
                        offset += ref.size
                    else:
                        weights.append(None)
            validate_weights(weights, reference, mask)
            weights = [None if w is None else np.asarray(w, dtype=r.dtype) for w, r in zip(weights, reference)]
            validate_weights(weights, reference, mask)
            return weights
        except Exception as exc:
            raise ValueError(f'{self.method} payload decoding failed: {exc}') from exc
