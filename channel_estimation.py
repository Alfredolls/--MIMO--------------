"""
信道估计与均衡模块
实现：LS估计、MMSE估计、线性/决策反馈均衡
"""

import numpy as np
from scipy.interpolate import interp1d


class ChannelEstimator:
    """MIMO-OFDM信道估计"""

    def __init__(self, config):
        self.config = config
        self.n_tx = config.N_TX
        self.n_rx = config.N_RX
        self.n_fft = config.N_SUBCARRIERS
        self.n_symbols = config.N_SYMBOLS
        self.pilot_spacing = config.PILOT_SPACING

    def ls_estimate(self, rx_pilots, tx_pilots):
        """
        LS (最小二乘) 信道估计
        rx_pilots: shape (n_rx, n_pilots) 接收导频
        tx_pilots: shape (n_tx, n_pilots) 发送导频
        返回: shape (n_rx, n_tx, n_pilots) 估计信道
        """
        n_pilots = tx_pilots.shape[1]
        H_ls = np.zeros((self.n_rx, self.n_tx, n_pilots), dtype=complex)

        for p in range(n_pilots):
            for rx in range(self.n_rx):
                for tx in range(self.n_tx):
                    if abs(tx_pilots[tx, p]) > 1e-10:
                        H_ls[rx, tx, p] = rx_pilots[rx, p] / tx_pilots[tx, p]

        return H_ls

    def mmse_estimate(self, rx_pilots, tx_pilots, noise_var):
        """
        MMSE信道估计
        rx_pilots: shape (n_rx, n_pilots)
        tx_pilots: shape (n_tx, n_pilots)
        noise_var: 噪声方差
        """
        n_pilots = tx_pilots.shape[1]
        H_mmse = np.zeros((self.n_rx, self.n_tx, n_pilots), dtype=complex)

        for rx in range(self.n_rx):
            for tx in range(self.n_tx):
                for p in range(n_pilots):
                    x = tx_pilots[tx, p]
                    if abs(x) > 1e-10:
                        # Rhh = E[|H|^2] —— 假设信道功率为1
                        Rhh = 1.0
                        Ryy = Rhh * abs(x)**2 + noise_var * self.n_tx
                        h_ls = rx_pilots[rx, p] / x
                        H_mmse[rx, tx, p] = (Rhh * abs(x)**2 / Ryy) * h_ls

        return H_mmse

    def interpolate_estimate(self, H_pilots, pilot_indices):
        """
        对导频处的信道估计进行插值，得到所有子载波的信道估计
        H_pilots: shape (n_rx, n_tx, n_pilots)
        pilot_indices: 导频子载波索引
        返回: shape (n_rx, n_tx, n_fft)
        """
        H_full = np.zeros((self.n_rx, self.n_tx, self.n_fft), dtype=complex)

        for rx in range(self.n_rx):
            for tx in range(self.n_tx):
                h_p = H_pilots[rx, tx, :]
                # 线性插值
                real_interp = interp1d(pilot_indices, h_p.real, kind='linear',
                                       fill_value='extrapolate')
                imag_interp = interp1d(pilot_indices, h_p.imag, kind='linear',
                                       fill_value='extrapolate')
                all_sc = np.arange(self.n_fft)
                H_full[rx, tx, :] = real_interp(all_sc) + 1j * imag_interp(all_sc)

        return H_full


class Equalizer:
    """OFDM频域均衡器"""

    def __init__(self, config):
        self.config = config

    def zf_equalize(self, rx_grid, H_est):
        """
        ZF均衡
        rx_grid: shape (n_rx, n_fft, n_symbols)
        H_est: shape (n_rx, n_tx, n_fft)
        返回: shape (n_tx, n_fft, n_symbols)
        """
        n_rx, n_fft, n_sym = rx_grid.shape
        n_tx = H_est.shape[1]
        eq_grid = np.zeros((n_tx, n_fft, n_sym), dtype=complex)

        for sc in range(n_fft):
            H = H_est[:, :, sc]  # (n_rx, n_tx)
            W = np.linalg.pinv(H)  # (n_tx, n_rx)
            for s in range(n_sym):
                eq_grid[:, sc, s] = W @ rx_grid[:, sc, s]

        return eq_grid

    def mmse_equalize(self, rx_grid, H_est, noise_var):
        """
        MMSE均衡
        rx_grid: shape (n_rx, n_fft, n_symbols)
        H_est: shape (n_rx, n_tx, n_fft)
        noise_var: 噪声方差
        """
        n_rx, n_fft, n_sym = rx_grid.shape
        n_tx = H_est.shape[1]
        eq_grid = np.zeros((n_tx, n_fft, n_sym), dtype=complex)

        for sc in range(n_fft):
            H = H_est[:, :, sc]
            I = np.eye(n_rx)
            if n_rx >= n_tx:
                W = np.linalg.inv(H.conj().T @ H + noise_var * np.eye(n_tx)) @ H.conj().T
            else:
                W = H.conj().T @ np.linalg.inv(H @ H.conj().T + noise_var * I)
            for s in range(n_sym):
                eq_grid[:, sc, s] = W @ rx_grid[:, sc, s]

        return eq_grid
