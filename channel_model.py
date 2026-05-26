"""
无线信道模型模块
支持：AWGN、频率选择性衰落信道 (EPA/EVA/ETU模型)、多普勒扩展
"""

import numpy as np


class WirelessChannel:
    """频率选择性MIMO无线信道"""

    def __init__(self, config):
        self.config = config
        self.n_tx = config.N_TX
        self.n_rx = config.N_RX
        self.n_paths = config.N_PATHS
        self.doppler = config.DOPPLER_SHIFT
        self.max_delay_spread = config.MAX_DELAY_SPREAD
        self.fs = config.N_SUBCARRIERS * 15000  # OFDM子载波间隔 * 采样率近似
        self._init_power_delay_profile()

    def _init_power_delay_profile(self):
        """初始化功率延迟分布 (Power Delay Profile)"""
        if self.config.CHANNEL_TYPE == 'EPA':
            # Extended Pedestrian A: 7 paths
            delays = np.array([0, 30, 70, 90, 110, 190, 410]) * 1e-9
            powers_db = np.array([0.0, -1.0, -2.0, -3.0, -8.0, -17.2, -20.8])
        elif self.config.CHANNEL_TYPE == 'EVA':
            # Extended Vehicular A: 9 paths
            delays = np.array([0, 30, 150, 310, 370, 710, 1090, 1730, 2510]) * 1e-9
            powers_db = np.array([0.0, -1.5, -1.4, -3.6, -0.6, -9.1, -7.0, -12.0, -16.9])
        elif self.config.CHANNEL_TYPE == 'ETU':
            # Extended Typical Urban: 9 paths
            delays = np.array([0, 50, 120, 200, 230, 500, 1600, 2300, 5000]) * 1e-9
            powers_db = np.array([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -3.0, -5.0, -7.0])
        else:
            delays = np.array([0]) * 1e-9
            powers_db = np.array([0.0])

        self.delays = delays
        self.powers_linear = 10 ** (powers_db / 10)
        self.powers_linear /= np.sum(self.powers_linear)
        self.n_paths = len(delays)

    def generate_channel(self, n_samples):
        """
        生成频率选择性MIMO信道
        返回: h_time — shape (n_rx, n_tx, n_paths) 时域信道冲激响应
              h_freq — shape (n_rx, n_tx, n_fft) 频域信道响应
        """
        n_fft = self.config.N_SUBCARRIERS

        # 时域信道: (n_rx, n_tx, n_paths)
        h_time = np.zeros((self.n_rx, self.n_tx, self.n_paths), dtype=complex)

        for rx in range(self.n_rx):
            for tx in range(self.n_tx):
                for p in range(self.n_paths):
                    # 瑞利衰落
                    h_time[rx, tx, p] = (
                        np.sqrt(self.powers_linear[p] / 2) *
                        (np.random.randn() + 1j * np.random.randn())
                    )

        # 频域信道: 对每条路径做FFT
        h_freq = np.zeros((self.n_rx, self.n_tx, n_fft), dtype=complex)
        for rx in range(self.n_rx):
            for tx in range(self.n_tx):
                # 将时域冲激响应映射到频域
                h_t_padded = np.zeros(n_fft, dtype=complex)
                for p in range(self.n_paths):
                    delay_idx = int(self.delays[p] * self.fs)
                    if delay_idx < n_fft:
                        h_t_padded[delay_idx] += h_time[rx, tx, p]
                h_freq[rx, tx, :] = np.fft.fft(h_t_padded)

        return h_time, h_freq

    def apply_channel(self, time_signal, h_time):
        """
        将时域信号通过频率选择性信道
        time_signal: shape (n_tx, n_samples) 时域信号
        h_time: shape (n_rx, n_tx, n_paths) 时域信道
        返回: shape (n_rx, n_samples + n_paths - 1)
        """
        n_rx, n_tx, n_paths = h_time.shape
        n_samples = time_signal.shape[1]

        # 输出信号 (卷积结果)
        out_len = n_samples + n_paths - 1
        rx_signal = np.zeros((n_rx, out_len), dtype=complex)

        for rx in range(n_rx):
            for tx in range(n_tx):
                # 多径信道卷积
                for p in range(n_paths):
                    rx_signal[rx, p:p + n_samples] += (
                        h_time[rx, tx, p] * time_signal[tx, :]
                    )

        return rx_signal

    def get_frequency_response(self, h_freq, subcarrier_idx=None):
        """
        获取特定子载波的MIMO信道矩阵
        返回: shape (n_rx, n_tx) 或 (n_rx, n_tx, n_sc)
        """
        if subcarrier_idx is not None:
            return h_freq[:, :, subcarrier_idx]
        return h_freq
