"""
MIMO信号发送与检测模块
实现：空间复用层映射、MIMO检测 (ZF/MMSE/ML)
"""

import numpy as np
from itertools import product


class MIMOProcessor:
    """MIMO预编码与检测"""

    def __init__(self, config):
        self.n_tx = config.N_TX
        self.n_rx = config.N_RX
        self.n_layers = config.N_LAYERS
        self.mod_order = config.MOD_ORDER
        self.constellation = None

    def set_constellation(self, constellation):
        self.constellation = constellation

    def layer_mapping(self, symbols):
        """
        将符号流映射到空间层
        symbols: 一维符号数组
        返回: shape (n_layers, n_symbols_per_layer)
        """
        n_total = len(symbols)
        n_per_layer = n_total // self.n_layers
        symbols = symbols[:n_per_layer * self.n_layers]
        layers = symbols.reshape(self.n_layers, n_per_layer)
        return layers

    def precode(self, layers, precoding_matrix=None):
        """
        MIMO预编码 (将层映射到发射天线)
        layers: shape (n_layers, n_symbols)
        precoding_matrix: shape (n_tx, n_layers)，默认使用单位阵前n_layers列
        返回: shape (n_tx, n_symbols)
        """
        if precoding_matrix is None:
            # 默认预编码：直接映射 + 归一化
            P = np.zeros((self.n_tx, self.n_layers), dtype=complex)
            P[:self.n_layers, :] = np.eye(self.n_layers) / np.sqrt(self.n_layers)
        else:
            P = precoding_matrix

        tx_symbols = P @ layers
        return tx_symbols

    def zf_detect(self, rx_symbols, H):
        """
        ZF (Zero-Forcing) MIMO检测
        rx_symbols: shape (n_rx,) 接收信号向量
        H: shape (n_rx, n_tx) 信道矩阵
        返回: shape (n_layers,) 估计的发送符号
        """
        # ZF: W = (H^H H)^{-1} H^H
        H_eff = H[:, :self.n_layers]
        W = np.linalg.pinv(H_eff)
        detected = W @ rx_symbols
        return detected

    def mmse_detect(self, rx_symbols, H, noise_var):
        """
        MMSE MIMO检测
        rx_symbols: shape (n_rx,) 接收信号向量
        H: shape (n_rx, n_tx) 信道矩阵
        noise_var: 噪声方差
        返回: shape (n_layers,) 估计的发送符号
        """
        H_eff = H[:, :self.n_layers]
        I = np.eye(self.n_tx)
        # MMSE: W = (H^H H + sigma^2 I)^{-1} H^H
        # 注意H_eff是n_rx x n_tx，需要调整维度
        if self.n_rx >= self.n_tx:
            W = np.linalg.inv(H_eff.conj().T @ H_eff + noise_var * I) @ H_eff.conj().T
        else:
            W = H_eff.conj().T @ np.linalg.inv(H_eff @ H_eff.conj().T + noise_var * np.eye(self.n_rx))
        detected = W @ rx_symbols
        return detected

    def ml_detect(self, rx_symbols, H):
        """
        最大似然 (ML) MIMO检测 (穷举搜索)
        rx_symbols: shape (n_rx,) 接收信号向量
        H: shape (n_rx, n_tx) 信道矩阵
        返回: shape (n_layers,) 估计的发送符号
        """
        if self.constellation is None:
            raise ValueError("星座图未设置")

        H_eff = H[:, :self.n_layers]
        min_dist = float('inf')
        best_symbols = None

        # 穷举所有可能的符号组合
        for indices in product(range(len(self.constellation)), repeat=self.n_layers):
            candidate = np.array([self.constellation[i] for i in indices])
            received = H_eff @ candidate
            dist = np.sum(np.abs(rx_symbols - received)**2)
            if dist < min_dist:
                min_dist = dist
                best_symbols = candidate.copy()

        return best_symbols

    def detect(self, rx_symbols, H, method='ZF', noise_var=None):
        """统一的MIMO检测接口"""
        if method == 'ZF':
            return self.zf_detect(rx_symbols, H)
        elif method == 'MMSE':
            if noise_var is None:
                noise_var = 1.0
            return self.mmse_detect(rx_symbols, H, noise_var)
        elif method == 'ML':
            return self.ml_detect(rx_symbols, H)
        else:
            raise ValueError(f"不支持的检测方法: {method}")
