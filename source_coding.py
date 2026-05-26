"""
信源编码模块
功能：生成随机比特流，模拟信源输出；支持信源压缩编码（霍夫曼编码）作为可选信源处理
"""

import numpy as np
from collections import Counter
import heapq


def generate_random_bits(n_bits):
    """生成随机二进制比特流 (Bernoulli, p=0.5)"""
    return np.random.randint(0, 2, n_bits)


def generate_text_bits(text):
    """将文本转换为比特流 (UTF-8编码)"""
    byte_array = text.encode('utf-8')
    bits = np.unpackbits(np.frombuffer(byte_array, dtype=np.uint8))
    return bits


def bits_to_text(bits):
    """将比特流转换回文本"""
    n_bytes = len(bits) // 8
    bits = bits[:n_bytes * 8]
    byte_array = np.packbits(bits.astype(np.uint8))
    try:
        return byte_array.tobytes().decode('utf-8')
    except (UnicodeDecodeError, AttributeError):
        return byte_array.tobytes().decode('utf-8', errors='replace')


# ==================== 霍夫曼编码 (可选信源压缩) ====================
class HuffmanNode:
    def __init__(self, char, freq):
        self.char = char
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq


def build_huffman_tree(data):
    """构建霍夫曼树"""
    freq = Counter(data)
    heap = [HuffmanNode(char, f) for char, f in freq.items()]
    heapq.heapify(heap)

    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        merged = HuffmanNode(None, left.freq + right.freq)
        merged.left = left
        merged.right = right
        heapq.heappush(heap, merged)

    return heap[0] if heap else None


def build_huffman_codes(root):
    """生成霍夫曼编码表"""
    codes = {}

    def traverse(node, code):
        if node is None:
            return
        if node.char is not None:
            codes[node.char] = code
        else:
            traverse(node.left, code + '0')
            traverse(node.right, code + '1')

    traverse(root, '')
    return codes


def huffman_encode(data):
    """霍夫曼编码"""
    if len(data) == 0:
        return '', {}

    root = build_huffman_tree(data)
    codes = build_huffman_codes(root)
    encoded = ''.join(codes[s] for s in data)
    return encoded, codes


def huffman_decode(encoded, codes):
    """霍夫曼解码"""
    reverse_codes = {v: k for k, v in codes.items()}
    decoded = []
    current = ''
    for bit in encoded:
        current += bit
        if current in reverse_codes:
            decoded.append(reverse_codes[current])
            current = ''
    return decoded


class SourceCoder:
    """信源编码器：生成信息比特流"""

    def __init__(self, config):
        self.config = config

    def generate_frame(self):
        """生成一帧的信息比特"""
        n_bits = self.config.N_BITS_PER_FRAME
        return generate_random_bits(n_bits)
