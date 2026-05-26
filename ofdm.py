"""
OFDM调制与解调模块
实现IFFT/FFT、循环前缀添加/移除
"""

import numpy as np


class OFDMModulator:
    """OFDM调制器"""

    def __init__(self, config):
        self.N_FFT = config.N_SUBCARRIERS
        self.N_CP = config.N_CP
        self.N_SYMBOLS = config.N_SYMBOLS

    def modulate(self, freq_symbols):
        """
        OFDM调制
        输入: freq_symbols — shape (N_FFT, N_SYMBOLS)，频域符号
        输出: time_signal — shape ((N_FFT+N_CP)*N_SYMBOLS,)，时域信号
        """
        N_FFT, N_SYMBOLS = freq_symbols.shape
        time_signal = []

        for s in range(N_SYMBOLS):
            # IFFT
            ofdm_symbol = np.fft.ifft(freq_symbols[:, s], n=N_FFT) * np.sqrt(N_FFT)
            # 添加循环前缀
            cp = ofdm_symbol[-self.N_CP:]
            symbol_with_cp = np.concatenate([cp, ofdm_symbol])
            time_signal.append(symbol_with_cp)

        return np.concatenate(time_signal)

    def demodulate(self, time_signal):
        """
        OFDM解调
        输入: time_signal — shape ((N_FFT+N_CP)*N_SYMBOLS,)，时域信号
        输出: freq_symbols — shape (N_FFT, N_SYMBOLS)，频域符号
        """
        sym_len = self.N_FFT + self.N_CP
        N_SYMBOLS = len(time_signal) // sym_len
        freq_symbols = []

        for s in range(N_SYMBOLS):
            # 提取OFDM符号
            sym = time_signal[s * sym_len:(s + 1) * sym_len]
            # 移除循环前缀
            ofdm_sym = sym[self.N_CP:]
            # FFT
            freq = np.fft.fft(ofdm_sym, n=self.N_FFT) / np.sqrt(self.N_FFT)
            freq_symbols.append(freq)

        return np.column_stack(freq_symbols)


class OFDMSystem:
    """OFDM系统：整合调制、解调、导频插入/提取"""

    def __init__(self, config):
        self.config = config
        self.modulator = OFDMModulator(config)
        self.N_FFT = config.N_SUBCARRIERS
        self.N_CP = config.N_CP
        self.N_SYMBOLS = config.N_SYMBOLS

    def map_to_resource_grid(self, symbols, pilot_pattern):
        """
        将调制符号映射到资源网格
        symbols: 数据符号一维数组
        pilot_pattern: 导频位置 bool (N_FFT, N_SYMBOLS)
        """
        grid = np.zeros((self.N_FFT, self.N_SYMBOLS), dtype=complex)
        data_positions = ~pilot_pattern
        n_data = np.sum(data_positions)

        # 确保符号数量匹配
        symbols = symbols[:n_data]
        if len(symbols) < n_data:
            symbols = np.pad(symbols, (0, n_data - len(symbols)), 'constant')

        # 插入导频 (QPSK参考信号)
        pilot_value = 1.0 + 1j * 0.0  # QPSK导频
        grid[pilot_pattern] = pilot_value

        # 映射数据
        grid[data_positions] = symbols

        return grid

    def extract_pilots(self, grid, pilot_pattern):
        """提取导频位置的信道估计"""
        return grid[pilot_pattern]

    def extract_data(self, grid, pilot_pattern):
        """提取数据位置的符号"""
        return grid[~pilot_pattern]
