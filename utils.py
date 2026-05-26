"""
工具函数：BER计算、进度显示、数据转换等
"""

import numpy as np
import time


def calculate_ber(tx_bits, rx_bits):
    """计算误比特率 (BER)"""
    tx = tx_bits.flatten().astype(int)
    rx = rx_bits.flatten().astype(int)
    if len(tx) != len(rx):
        rx = rx[:len(tx)]
    errors = np.sum(tx != rx)
    return errors / len(tx)


def calculate_per(tx_bits, rx_bits, frame_len):
    """计算误帧率 (PER)"""
    tx = tx_bits.flatten().astype(int)
    rx = rx_bits.flatten().astype(int)
    n_frames = len(tx) // frame_len
    if n_frames == 0:
        return 0.0
    tx_frames = tx[:n_frames * frame_len].reshape(n_frames, frame_len)
    rx_frames = rx[:n_frames * frame_len].reshape(n_frames, frame_len)
    errors = np.any(tx_frames != rx_frames, axis=1)
    return np.mean(errors)


def bits_to_symbols(bits, mod_order):
    """将比特流映射为符号索引"""
    n_bits_per_symbol = int(np.log2(mod_order))
    n_symbols = len(bits) // n_bits_per_symbol
    bits = bits[:n_symbols * n_bits_per_symbol]
    bits_matrix = bits.reshape(n_symbols, n_bits_per_symbol)
    symbol_indices = np.zeros(n_symbols, dtype=int)
    for i in range(n_bits_per_symbol):
        symbol_indices += bits_matrix[:, i] * (1 << i)
    return symbol_indices


def symbols_to_bits(symbol_indices, mod_order):
    """将符号索引映射回比特流"""
    n_bits_per_symbol = int(np.log2(mod_order))
    n_symbols = len(symbol_indices)
    bits = np.zeros(n_symbols * n_bits_per_symbol, dtype=int)
    for i, idx in enumerate(symbol_indices):
        for b in range(n_bits_per_symbol):
            bits[i * n_bits_per_symbol + b] = (idx >> b) & 1
    return bits


def complex_to_real_imag(z):
    """将复数数组转换为实部/虚部堆叠"""
    return np.stack([z.real, z.imag], axis=-1)


def progress_bar(current, total, start_time, prefix="进度"):
    """显示进度条"""
    bar_len = 40
    filled = int(bar_len * current // total)
    bar = '█' * filled + '░' * (bar_len - filled)
    elapsed = time.time() - start_time
    if current > 0:
        eta = elapsed / current * (total - current)
    else:
        eta = 0
    print(f'\r{prefix}: |{bar}| {current}/{total} [{elapsed:.1f}s<{eta:.1f}s]', end='', flush=True)
    if current == total:
        print()


def awgn(signal, snr_db):
    """在信号上叠加AWGN噪声"""
    if np.iscomplexobj(signal):
        noise_power = 10 ** (-snr_db / 10)
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)
        )
    else:
        noise_power = 10 ** (-snr_db / 10)
        noise = np.sqrt(noise_power) * np.random.randn(*signal.shape)
    return signal + noise
