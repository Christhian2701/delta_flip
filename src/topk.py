"""Stateless global Top-k of full outgoing weights; exact retained values."""
import json
import math
import struct
import time
import numpy as np


def validate_fraction(p):
    if isinstance(p, bool) or not np.isfinite(p) or not 0 < p <= 1:
        raise ValueError('topk_retention_fraction must be in (0, 1]')
    return float(p)


def compress(weights, p):
    p = validate_fraction(p)
    metadata, arrays = [], []
    for w in weights:
        if w is None:
            metadata.append(None)
            continue
        w = np.asarray(w)
        if w.dtype.kind != 'f' or not np.all(np.isfinite(w)):
            raise ValueError('Top-k requires finite floating-point weights')
        metadata.append({'shape': list(w.shape), 'dtype': w.dtype.str, 'size': w.size})
        arrays.append(w.ravel())
    magnitudes = np.concatenate([np.abs(a.astype(np.float64)) for a in arrays]) if arrays else np.array([])
    n = len(magnitudes)
    k = max(1, math.ceil(p * n)) if n else 0
    if k:
        threshold = np.partition(magnitudes, n - k)[n - k]
        above = np.flatnonzero(magnitudes > threshold)
        tied = np.flatnonzero(magnitudes == threshold)[:k - len(above)]
        indices = np.sort(np.concatenate([above, tied]))
    else:
        indices = np.array([], dtype=np.int64)
    index_dtype = '<u4' if n <= 2**32 else '<u8'
    values, offset = [], 0
    for array in arrays:
        local = indices[(indices >= offset) & (indices < offset + array.size)] - offset
        values.append(array[local].tobytes())
        offset += array.size
    header = json.dumps({'tensors': metadata, 'k': k, 'index_dtype': index_dtype}, separators=(',', ':')).encode()
    index_bytes = indices.astype(index_dtype).tobytes()
    value_bytes = b''.join(values)
    wire = b'TPK1' + struct.pack('>I', len(header)) + header + index_bytes + value_bytes
    return wire, {'retained_parameters': k, 'eligible_parameters': n,
                  'indices_count': k, 'values_bytes': len(value_bytes),
                  'indices_bytes': len(index_bytes), 'metadata_bytes': 8 + len(header),
                  'payload_bytes': len(wire), 'retention_fraction': p,
                  'selection_sparsity': 1 - k / n if n else 0.0}


def decompress(wire):
    if wire[:4] != b'TPK1':
        raise ValueError('Invalid Top-k payload')
    size = struct.unpack('>I', wire[4:8])[0]
    header = json.loads(wire[8:8 + size])
    dtype = np.dtype(header['index_dtype'])
    pos = 8 + size
    indices = np.frombuffer(wire, dtype=dtype, count=header['k'], offset=pos)
    pos += header['k'] * dtype.itemsize
    result, offset = [], 0
    for info in header['tensors']:
        if info is None:
            result.append(None)
            continue
        local = indices[(indices >= offset) & (indices < offset + info['size'])] - offset
        dt = np.dtype(info['dtype'])
        values = np.frombuffer(wire, dtype=dt, count=len(local), offset=pos)
        pos += len(local) * dt.itemsize
        array = np.zeros(info['size'], dtype=dt)
        array[local.astype(np.int64)] = values
        result.append(array.reshape(info['shape']))
        offset += info['size']
    if pos != len(wire):
        raise ValueError('Unexpected Top-k payload length')
    return result


def distortion(original, reconstructed):
    squared = norm = 0.0
    count = zeros = 0
    for a, b in zip(original, reconstructed):
        if a is None:
            continue
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        squared += float(np.sum((a - b)**2))
        norm += float(np.sum(a**2))
        count += a.size
        zeros += int(np.count_nonzero(b == 0))
    return {'mse': squared / count if count else 0., 'l2_error': math.sqrt(squared),
            'relative_l2_error': math.sqrt(squared / norm) if norm else 0.,
            'actual_sparsity': zeros / count if count else 0.}


def measure(weights, p, compressor=None):
    start = time.perf_counter()
    wire, metrics = compressor(weights) if compressor else compress(weights, p)
    elapsed = time.perf_counter() - start
    start = time.perf_counter()
    restored = decompress(wire)
    metrics['decompression_seconds'] = time.perf_counter() - start
    metrics['compression_seconds'] = elapsed
    metrics.update(distortion(weights, restored))
    return restored, metrics
