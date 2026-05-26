"""
滤波模块
实现：升余弦脉冲成形滤波器、匹配滤波器
"""

import numpy as np


class PulseShapingFilter:
    """升余弦 (RRC) 脉冲成形滤波器"""

    def __init__(self, sps=4, filter_length=33, roll_off=0.25):
        """
        sps: 每符号采样数 (samples per symbol)
        filter_length: 滤波器长度 (奇数)
        roll_off: 滚降系数 α ∈ [0, 1]
        """
        self.sps = sps
        self.filter_length = filter_length
        self.roll_off = roll_off
        self.coefficients = self._design_rrc()

    def _design_rrc(self):
        """设计根升余弦滤波器"""
        t = np.arange(-(self.filter_length // 2), self.filter_length // 2 + 1) / self.sps
        alpha = self.roll_off

        # RRC脉冲响应
        h = np.zeros(len(t))
        for i, ti in enumerate(t):
            if ti == 0:
                h[i] = 1.0 + alpha * (4.0 / np.pi - 1.0)
            elif abs(abs(ti) - 1.0 / (4.0 * alpha)) < 1e-10:
                h[i] = (alpha / np.sqrt(2.0)) * (
                    (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha)) +
                    (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
                )
            else:
                num = (np.sin(np.pi * ti * (1.0 - alpha)) +
                       4.0 * alpha * ti * np.cos(np.pi * ti * (1.0 + alpha)))
                den = np.pi * ti * (1.0 - (4.0 * alpha * ti)**2)
                h[i] = num / den

        # 归一化
        h /= np.sqrt(np.sum(h**2))
        return h

    def upsample_and_filter(self, symbols):
        """
        上采样并用脉冲成形滤波器滤波
        symbols: 一维符号数组
        返回: 滤波后的基带信号
        """
        # 上采样 (插入zeros)
        upsampled = np.zeros(len(symbols) * self.sps, dtype=complex)
        upsampled[::self.sps] = symbols

        # 滤波
        filtered = np.convolve(upsampled, self.coefficients, mode='same')
        return filtered

    def matched_filter(self, received_signal):
        """
        匹配滤波 (使用相同的RRC滤波器)
        received_signal: 接收信号
        返回: 滤波后信号
        """
        filtered = np.convolve(received_signal, self.coefficients, mode='same')
        return filtered

    def downsample(self, signal):
        """
        下采样恢复符号
        signal: 过采样信号 (已经过TX+RRC和RX-matched-filter)
        返回: 抽取的符号

        upsample_and_filter 和 matched_filter 均使用 mode='same',
        两级滤波已自动对齐，从索引0开始下采样即可。
        """
        max_syms = len(signal) // self.sps
        symbols = np.zeros(max_syms, dtype=complex)
        for i in range(max_syms):
            symbols[i] = signal[i * self.sps]
        return symbols

    def frequency_response(self, n_points=1024):
        """计算滤波器的频率响应"""
        h_padded = np.zeros(n_points)
        h_padded[:len(self.coefficients)] = self.coefficients
        H = np.fft.fft(h_padded)
        freq = np.fft.fftfreq(n_points)
        return freq, H
