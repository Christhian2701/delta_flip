"""Self-contained byte Huffman wire format (no additional gzip layer)."""
import heapq
import json
import struct
from collections import Counter


def _tree(frequencies):
    heap = [(count, symbol, symbol) for symbol, count in frequencies.items()]
    heapq.heapify(heap)
    serial = 256
    while len(heap) > 1:
        a, _, left = heapq.heappop(heap)
        b, _, right = heapq.heappop(heap)
        heapq.heappush(heap, (a + b, serial, (left, right)))
        serial += 1
    return heap[0][2] if heap else None


def encode(raw):
    frequencies = dict(Counter(raw))
    codes = {}

    def visit(node, bits=0, width=0):
        if isinstance(node, int):
            codes[node] = (bits, max(width, 1))
        elif node is not None:
            visit(node[0], bits << 1, width + 1)
            visit(node[1], (bits << 1) | 1, width + 1)

    visit(_tree(frequencies))
    header = json.dumps(sorted(frequencies.items()), separators=(',', ':')).encode()
    payload = bytearray()
    buffer = width = 0
    for symbol in raw:
        code, length = codes[symbol]
        buffer = (buffer << length) | code
        width += length
        while width >= 8:
            width -= 8
            payload.append((buffer >> width) & 255)
        buffer &= (1 << width) - 1
    if width:
        payload.append(buffer << (8 - width))
    return b'HUF1' + struct.pack('>I', len(header)) + header + payload


def decode(wire):
    if len(wire) < 8 or wire[:4] != b'HUF1':
        raise ValueError('Invalid Huffman header')
    size = struct.unpack('>I', wire[4:8])[0]
    frequencies = dict(json.loads(wire[8:8 + size]))
    root = _tree(frequencies)
    expected = sum(frequencies.values())
    if not expected:
        return b''
    if isinstance(root, int):
        if len(wire) - 8 - size < (expected + 7) // 8:
            raise ValueError('Truncated Huffman payload')
        return bytes([root]) * expected
    output = bytearray()
    node = root
    for byte in wire[8 + size:]:
        for shift in range(7, -1, -1):
            node = node[(byte >> shift) & 1]
            if isinstance(node, int):
                output.append(node)
                if len(output) == expected:
                    return bytes(output)
                node = root
    raise ValueError('Truncated Huffman payload')
