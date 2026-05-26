"""
MIMO-OFDM无线通信系统链路仿真 —— 系统参数配置
"""

import numpy as np

# ==================== 系统参数 ====================
class SystemConfig:
    # --- OFDM参数 ---
    N_SUBCARRIERS = 256         # OFDM子载波数 (足够分辨率让EPA多径产生频率选择性)
    N_CP = 64                   # 循环前缀长度
    N_SYMBOLS = 14              # 每帧OFDM符号数
    N_PILOT_SYMBOLS = 2         # 导频符号数（位于符号3和10）
    PILOT_SPACING = 2           # 导频子载波间隔

    # --- MIMO参数 ---
    N_TX = 4                    # 发射天线数
    N_RX = 4                    # 接收天线数
    N_LAYERS = 4                # 空间复用层数 (=N_TX, 每层映射到一根天线)

    # --- 调制参数 ---
    MOD_ORDER = 4               # QAM调制阶数 (4=QPSK, 16=16QAM, 64=64QAM)
    MOD_TYPE = 'QPSK'           # 调制类型

    # --- 信道编码参数 ---
    LDPC_N = 648                # 码字长度
    LDPC_K = 324                # 信息位长度
    LDPC_RATE = 0.5             # 码率
    LDPC_MAX_ITER = 20          # LDPC译码最大迭代次数

    # --- 信道参数 ---
    CHANNEL_TYPE = 'EPA'        # 信道模型: EPA, EVA, ETU, AWGN
    N_PATHS = 7                 # 多径数
    MAX_DELAY_SPREAD = 410e-9   # 最大时延扩展 (s) — EPA模型
    DOPPLER_SHIFT = 5.0         # 多普勒频移 (Hz)
    FADING = True               # 是否启用衰落

    # --- 滤波参数 ---
    FILTER_LENGTH = 33          # 滤波器抽头数
    ROLL_OFF = 0.25             # 升余弦滚降系数
    FILTER_SPS = 4              # 每符号采样数

    # --- 仿真参数 ---
    N_FRAMES = 30               # 仿真帧数
    SNR_RANGE = np.arange(0, 31, 3)  # SNR范围 (dB)
    N_BITS_PER_FRAME = 1000     # 每帧信息比特数

    # --- AI模块参数 ---
    AI_ENABLED = True           # 是否启用AI信道估计
    AI_MODEL_PATH = 'output/models/channel_estimator_model.pth'  # 模型保存路径
    AI_EPOCHS = 150             # 训练轮数
    AI_LR = 0.001               # 学习率
    AI_HIDDEN_SIZE = 256        # 隐藏层大小 (增大适配256子载波)
    AI_TRAIN_SNR_MIN = 0        # 多SNR训练下限
    AI_TRAIN_SNR_MAX = 30       # 多SNR训练上限


# ==================== 导频图案 ====================
def generate_pilot_pattern(n_subcarriers, n_symbols, pilot_spacing):
    """生成导频图案 (梳状导频)"""
    pilot_pattern = np.zeros((n_subcarriers, n_symbols), dtype=bool)
    pilot_indices = np.arange(0, n_subcarriers, pilot_spacing)
    pilot_symbols = [3, 10]  # 导频所在的OFDM符号索引
    for s in pilot_symbols:
        pilot_pattern[pilot_indices, s] = True
    return pilot_pattern, pilot_indices, pilot_symbols


# ==================== QAM星座图 ====================
def qam_constellation(mod_order):
    """生成QAM星座图 (Gray映射)"""
    M = int(np.sqrt(mod_order))
    constellation = np.zeros(mod_order, dtype=complex)

    # 生成Gray码映射
    gray_map = np.zeros(M, dtype=int)
    for i in range(M):
        gray_map[i] = i ^ (i >> 1)

    # 生成星座点
    idx = 0
    for i in range(M):
        for j in range(M):
            real = (2 * gray_map[i] - M + 1)
            imag = (2 * gray_map[j] - M + 1)
            constellation[idx] = real + 1j * imag
            idx += 1

    # 归一化
    constellation /= np.sqrt(np.mean(np.abs(constellation)**2))
    return constellation


def qam_demodulate_hard(symbols, constellation):
    """硬判决QAM解调"""
    bits_per_symbol = int(np.log2(len(constellation)))
    demod_bits = np.zeros(len(symbols) * bits_per_symbol, dtype=int)

    for i, s in enumerate(symbols):
        distances = np.abs(s - constellation)
        idx = np.argmin(distances)
        for b in range(bits_per_symbol):
            demod_bits[i * bits_per_symbol + b] = (idx >> b) & 1

    return demod_bits


def qam_demodulate_soft(symbols, constellation, noise_var):
    """软判决QAM解调 (LLR计算)"""
    bits_per_symbol = int(np.log2(len(constellation)))
    n_symbols = len(symbols)
    llr = np.zeros((n_symbols, bits_per_symbol))

    for i, s in enumerate(symbols):
        for b in range(bits_per_symbol):
            # 比特为0和1的星座点子集
            bits = np.array([(k >> b) & 1 for k in range(len(constellation))])
            s0 = constellation[bits == 0]
            s1 = constellation[bits == 1]

            d0 = np.min(np.abs(s - s0)**2)
            d1 = np.min(np.abs(s - s1)**2)

            llr[i, b] = (d1 - d0) / (2 * noise_var)

    return llr
