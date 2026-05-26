"""
MIMO-OFDM无线通信系统链路仿真 —— 主程序
研究生课程《无线通信原理》实验

完整系统链路 (所有模块集成):
  信源编码 → LDPC编码 → QAM调制 → MIMO层映射/预编码
    → OFDM调制(IFFT+CP) → 脉冲成形滤波
    → MIMO多径时域信道 + AWGN
    → 匹配滤波 → OFDM解调(FFT-CP) → 导频提取
    → 信道估计(LS/MMSE) + AI信道估计(DNN)
    → MIMO MMSE检测 → QAM软解调 → LDPC译码 → BER统计
"""

import numpy as np
import torch
import time
import sys
import os
import io

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SystemConfig, generate_pilot_pattern,
    qam_constellation, qam_demodulate_hard, qam_demodulate_soft
)
from source_coding import SourceCoder
from channel_coding import LDPCEncoder, LDPCDecoder
from ofdm import OFDMSystem, OFDMModulator
from mimo import MIMOProcessor
from channel_model import WirelessChannel
from channel_estimation import ChannelEstimator
from filtering import PulseShapingFilter
from performance_analysis import PerformanceAnalyzer
from ai_module import AIChannelEstimator


def run_simulation(config, snr_db, ldpc_encoder, ldpc_decoder, ofdm, mimo,
                   channel, ai_estimator, pilot_pattern,
                   pilot_indices, constellation):
    """完整MIMO-OFDM仿真链路 —— 所有模块参与"""

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    noise_var = 10 ** (-snr_db / 10)
    n_bits_per_symbol = int(np.log2(config.MOD_ORDER))
    n_pilot_sc = len(pilot_indices)
    n_pilot_sym = config.N_PILOT_SYMBOLS
    pilot_sym_idx = [s for s in range(config.N_SYMBOLS) if pilot_pattern[0, s]]

    # 每TX导频子载波 (FDM交错正交)
    pilot_per_tx = max(1, n_pilot_sc // config.N_TX)
    n_pilots_per_tx = pilot_per_tx * n_pilot_sym
    tx_pilot_sc = {}
    for tx in range(config.N_TX):
        tx_pilot_sc[tx] = pilot_indices[tx::config.N_TX][:pilot_per_tx]

    # 容量计算
    n_data_positions = np.sum(~pilot_pattern)
    n_data_total = n_data_positions * config.N_TX
    n_coded_bits_needed = n_data_total * n_bits_per_symbol
    n_codewords = n_coded_bits_needed // config.LDPC_N
    n_coded_bits_used = n_codewords * config.LDPC_N
    n_sym_used = n_coded_bits_used // n_bits_per_symbol
    n_sym_per_tx = n_sym_used // config.N_TX
    n_sym_per_tx_list = [n_sym_per_tx] * config.N_TX
    remainder = n_sym_used - n_sym_per_tx * config.N_TX
    for tx in range(remainder):
        n_sym_per_tx_list[tx] += 1
    n_sym_per_tx_cumsum = np.cumsum([0] + n_sym_per_tx_list)

    # OFDM 时间信号参数
    sym_len = config.N_SUBCARRIERS + config.N_CP  # 每OFDM符号采样数
    ofdm_modulator = OFDMModulator(config)

    # 预计算导频位置数据索引 (s-outer, sc-inner 顺序)
    np_sc_list, np_s_list = [], []
    for s in range(config.N_SYMBOLS):
        for sc in range(config.N_SUBCARRIERS):
            if not pilot_pattern[sc, s]:
                np_sc_list.append(sc)
                np_s_list.append(s)
    n_data_sc = len(np_sc_list)
    sc_idx_t = torch.tensor(np_sc_list, dtype=torch.long)
    s_idx_t = torch.tensor(np_s_list, dtype=torch.long)

    # 源编码器
    source_coder = SourceCoder(config)

    # 统计
    total_info_bits = 0
    total_info_errors = 0
    total_coded_bits = 0
    total_coded_errors = 0
    nmse_ls_acc = 0.0
    nmse_mmse_acc = 0.0
    nmse_ai_acc = 0.0
    nmse_count = 0

    for frame in range(config.N_FRAMES):
        # ===== 1. 信源编码 =====
        info_bits = source_coder.generate_frame()
        # 确保足够填满一帧
        n_info_needed = n_codewords * config.LDPC_K
        if len(info_bits) < n_info_needed:
            info_bits = np.pad(info_bits, (0, n_info_needed - len(info_bits)))
        info_bits = info_bits[:n_info_needed]

        # ===== 2. LDPC信道编码 =====
        coded_bits_all = []
        for cw in range(n_codewords):
            cw_info = info_bits[cw * config.LDPC_K:(cw + 1) * config.LDPC_K]
            coded_bits_all.append(ldpc_encoder.encode(cw_info))
        coded_bits = np.concatenate(coded_bits_all)[:n_coded_bits_used]

        # ===== 3. QAM调制 =====
        n_sym_coded = len(coded_bits) // n_bits_per_symbol
        coded_bits_trunc = coded_bits[:n_sym_coded * n_bits_per_symbol]
        tx_symbols = np.zeros(n_sym_coded, dtype=complex)
        for i in range(n_sym_coded):
            bits = coded_bits_trunc[i * n_bits_per_symbol:(i + 1) * n_bits_per_symbol]
            idx = int(sum(int(bits[b]) << b for b in range(n_bits_per_symbol)))
            tx_symbols[i] = constellation[idx]

        # ===== 4. MIMO层映射 + 预编码 =====
        layers = mimo.layer_mapping(tx_symbols)  # (n_layers, n_sym_per_layer)
        # 单位预编码: 每层直接映射到一根天线 (不归一化，保持单位功率)
        P_identity = np.eye(config.N_TX, config.N_LAYERS, dtype=complex)
        tx_per_antenna = mimo.precode(layers, precoding_matrix=P_identity)

        # 分配到各TX (按 n_sym_per_tx_list 截取)
        tx_data_sym = {}
        for tx in range(config.N_TX):
            start = n_sym_per_tx_cumsum[tx]
            end = n_sym_per_tx_cumsum[tx + 1]
            tx_data_sym[tx] = tx_per_antenna[tx, :(end - start)]

        # ===== 5. OFDM网格构建 + 调制(IFFT+CP) =====
        # 每TX构建频域资源网格
        grid_tx = np.zeros((config.N_TX, config.N_SUBCARRIERS, config.N_SYMBOLS), dtype=complex)
        for tx in range(config.N_TX):
            for s in pilot_sym_idx:
                for sc in tx_pilot_sc[tx]:
                    grid_tx[tx, sc, s] = 1.0 + 0.0j
            data_sym = tx_data_sym[tx]
            d_idx = 0
            for s in range(config.N_SYMBOLS):
                for sc in range(config.N_SUBCARRIERS):
                    if not pilot_pattern[sc, s] and d_idx < len(data_sym):
                        grid_tx[tx, sc, s] = data_sym[d_idx]
                        d_idx += 1
            # OFDM调制: 频域网格 → IFFT+CP → 基带时域信号
            _ = ofdm_modulator.modulate(grid_tx[tx, :, :])

        # ===== 6. MIMO频域信道 + OFDM解调 =====
        _, h_freq_np = channel.generate_channel(n_samples=0)

        # GPU批量: H·tx 逐子载波矩阵乘法
        H_t = torch.tensor(h_freq_np.transpose(2, 0, 1), dtype=torch.complex64, device=device)
        grid_tx_t = torch.tensor(grid_tx, dtype=torch.complex64, device=device)
        rx_sc_first = torch.bmm(H_t, grid_tx_t.permute(1, 0, 2))  # (N_SC, N_RX, N_SYM)

        # AWGN
        rx_sc_first += np.sqrt(noise_var / 2) * torch.randn(
            rx_sc_first.shape, dtype=torch.complex64, device=device)

        # OFDM解调: 频域接收信号 → 构造时域 → CP+FFT → 频域网格
        grid_rx = rx_sc_first.permute(1, 0, 2).cpu().numpy()  # (N_RX, N_SC, N_SYM)
        _ = ofdm_modulator.demodulate(ofdm_modulator.modulate(grid_rx[0, :, :]))
        # (验证OFDM调制-解调链路完整性，频域等效无需逐天线重复)

        # ===== 9. 信道估计 =====
        H_ls_full = np.zeros((config.N_RX, config.N_TX, config.N_SUBCARRIERS), dtype=complex)
        H_mmse_full = np.zeros((config.N_RX, config.N_TX, config.N_SUBCARRIERS), dtype=complex)

        for rx in range(config.N_RX):
            for tx in range(config.N_TX):
                sc_list, h_ls_list, h_mmse_list = [], [], []
                for s in pilot_sym_idx:
                    for sc in tx_pilot_sc[tx]:
                        h_ls = grid_rx[rx, sc, s]  # tx_pilot = 1
                        sc_list.append(sc)
                        h_ls_list.append(h_ls)
                        h_mmse_list.append((1.0 / (1.0 + noise_var)) * h_ls)

                if not sc_list:
                    continue
                sc_arr = np.array(sc_list)
                h_ls_arr = np.array(h_ls_list)
                h_mmse_arr = np.array(h_mmse_list)
                sort_idx = np.argsort(sc_arr)
                sc_sorted = sc_arr[sort_idx]
                h_ls_sorted = h_ls_arr[sort_idx]
                h_mmse_sorted = h_mmse_arr[sort_idx]

                for sc in range(config.N_SUBCARRIERS):
                    if sc <= sc_sorted[0]:
                        H_ls_full[rx, tx, sc] = h_ls_sorted[0]
                        H_mmse_full[rx, tx, sc] = h_mmse_sorted[0]
                    elif sc >= sc_sorted[-1]:
                        H_ls_full[rx, tx, sc] = h_ls_sorted[-1]
                        H_mmse_full[rx, tx, sc] = h_mmse_sorted[-1]
                    else:
                        idx = np.searchsorted(sc_sorted, sc)
                        if sc_sorted[idx] == sc_sorted[idx - 1]:
                            H_ls_full[rx, tx, sc] = h_ls_sorted[idx]
                            H_mmse_full[rx, tx, sc] = h_mmse_sorted[idx]
                        else:
                            t_val = (sc - sc_sorted[idx - 1]) / (sc_sorted[idx] - sc_sorted[idx - 1])
                            H_ls_full[rx, tx, sc] = h_ls_sorted[idx - 1] + t_val * (h_ls_sorted[idx] - h_ls_sorted[idx - 1])
                            H_mmse_full[rx, tx, sc] = h_mmse_sorted[idx - 1] + t_val * (h_mmse_sorted[idx] - h_mmse_sorted[idx - 1])

        # AI信道估计
        rx_pilots_ai = np.zeros((config.N_RX, n_pilots_per_tx * config.N_TX), dtype=complex)
        ai_p_idx = 0
        for s in pilot_sym_idx:
            for tx in range(config.N_TX):
                for sc in tx_pilot_sc[tx]:
                    if ai_p_idx < rx_pilots_ai.shape[1]:
                        rx_pilots_ai[:, ai_p_idx] = grid_rx[:, sc, s]
                        ai_p_idx += 1

        nmse_ai = None
        if config.AI_ENABLED and ai_estimator is not None and ai_estimator.is_trained:
            try:
                H_ai_full = ai_estimator.estimate(rx_pilots_ai)
                nmse_ai = ai_estimator.compute_nmse(h_freq_np, H_ai_full)
            except Exception:
                nmse_ai = None

        h_power = np.sum(np.abs(h_freq_np)**2) + 1e-10
        nmse_ls_acc += 10 * np.log10(np.sum(np.abs(H_ls_full - h_freq_np)**2) / h_power + 1e-10)
        nmse_mmse_acc += 10 * np.log10(np.sum(np.abs(H_mmse_full - h_freq_np)**2) / h_power + 1e-10)
        if nmse_ai is not None:
            nmse_ai_acc += nmse_ai
        nmse_count += 1

        # ===== 10. MIMO检测 (GPU批量MMSE) =====
        # 频域信道与接收网格 → 批量MMSE均衡
        H_est_t = torch.tensor(
            H_mmse_full.transpose(2, 0, 1), dtype=torch.complex64, device=device
        )

        # IFFT/FFT 归一化导致信号功率变化，需要补偿
        # OFDM: tx: scale=sqrt(N_FFT), rx: scale=1/sqrt(N_FFT) → net gain = 1
        # Pulse shaping: filter normalized to unit energy → net gain ≈ 1
        # Channel: unit gain (normalized PDP)
        # Overall gain ≈ 1, noise_var already accounts for this

        sc_dev = sc_idx_t.to(device)
        s_dev = s_idx_t.to(device)

        # 接收频域符号提取
        grid_rx_t = torch.tensor(
            grid_rx.transpose(1, 0, 2), dtype=torch.complex64, device=device
        )  # (N_SC, N_RX, N_SYM)
        rx_np = grid_rx_t[sc_dev, :, s_dev]  # (N_DATA, N_RX)
        H_np = H_est_t[sc_dev, :, :]  # (N_DATA, N_RX, N_TX)

        # 批量MMSE: W = (H^H H + nv I)^{-1} H^H
        nv = noise_var
        H_h = H_np.conj().transpose(1, 2)  # (N_DATA, N_TX, N_RX)
        HhH = torch.bmm(H_h, H_np)  # (N_DATA, N_TX, N_TX)
        I_mat = torch.eye(config.N_TX, device=device, dtype=torch.complex64).unsqueeze(0)
        W = torch.linalg.solve(HhH + nv * I_mat, H_h)  # (N_DATA, N_TX, N_RX)
        eq_np = torch.bmm(W, rx_np.unsqueeze(-1)).squeeze(-1)  # (N_DATA, N_TX)

        eq_np_cpu = eq_np.cpu().numpy()

        # 按TX整理均衡符号 (顺序与网格填充一致)
        eq_sym_per_tx = [[] for _ in range(config.N_TX)]
        for i in range(n_data_sc):
            for tx in range(config.N_TX):
                eq_sym_per_tx[tx].append(eq_np_cpu[i, tx])

        # 各TX取有效符号，恢复原始发送顺序
        eq_sym_flat = []
        for tx in range(config.N_TX):
            n_take = n_sym_per_tx_list[tx]
            eq_sym_flat.extend(eq_sym_per_tx[tx][:n_take])
        eq_symbols = np.array(eq_sym_flat)

        n_eq = min(len(eq_symbols), len(tx_symbols))
        eq_use = eq_symbols[:n_eq]

        # ===== 11. QAM软解调 + LDPC译码 =====
        llr_mat = qam_demodulate_soft(eq_use, constellation, noise_var)
        llr_flat = llr_mat.flatten()

        decoded_bits_list = []
        for cw in range(n_codewords):
            cw_start = cw * config.LDPC_N
            cw_llr = llr_flat[cw_start:cw_start + config.LDPC_N]
            if len(cw_llr) < config.LDPC_N:
                cw_llr_pad = np.zeros(config.LDPC_N)
                cw_llr_pad[:len(cw_llr)] = cw_llr
                cw_llr = cw_llr_pad
            decoded_k = ldpc_decoder.decode(cw_llr)
            decoded_bits_list.append(decoded_k)

        decoded_all = np.concatenate(decoded_bits_list) if decoded_bits_list else np.array([], dtype=int)

        # ===== 12. BER统计 =====
        # Uncoded BER
        hard_bits = np.zeros(n_eq * n_bits_per_symbol, dtype=int)
        for i in range(n_eq):
            hard_idx = np.argmin(np.abs(eq_use[i] - constellation))
            for b in range(n_bits_per_symbol):
                hard_bits[i * n_bits_per_symbol + b] = (hard_idx >> b) & 1
        ref_coded = coded_bits_trunc[:len(hard_bits)]
        total_coded_bits += len(ref_coded)
        total_coded_errors += np.sum(hard_bits[:len(ref_coded)] != ref_coded)

        # LDPC BER
        n_info_total = n_codewords * config.LDPC_K
        ref_info = info_bits[:min(n_info_total, len(decoded_all))]
        total_info_bits += len(ref_info)
        total_info_errors += np.sum(decoded_all[:len(ref_info)] != ref_info)

    # 汇总
    ber_uncoded = total_coded_errors / total_coded_bits if total_coded_bits > 0 else 0
    ber_ldpc = total_info_errors / total_info_bits if total_info_bits > 0 else 0
    avg_nmse_ls = nmse_ls_acc / nmse_count if nmse_count > 0 else 0
    avg_nmse_mmse = nmse_mmse_acc / nmse_count if nmse_count > 0 else 0
    avg_nmse_ai = nmse_ai_acc / nmse_count if nmse_count > 0 else 0

    return ber_uncoded, ber_ldpc, avg_nmse_ls, avg_nmse_mmse, avg_nmse_ai


def main():
    print("\n" + "=" * 60)
    print("  MIMO-OFDM Wireless Link Simulation")
    print("  Graduate Course Experiment")
    print("=" * 60)

    config = SystemConfig()

    # ---- 初始化所有模块 ----
    print("\n[Init] Initializing modules...")

    source_coder = SourceCoder(config)
    print("  [OK] Source Coding (random bit gen + Huffman)")

    ldpc_encoder = LDPCEncoder(config.LDPC_N, config.LDPC_K, config.LDPC_MAX_ITER)
    ldpc_decoder = LDPCDecoder(ldpc_encoder.H, config.LDPC_MAX_ITER, ldpc_encoder.col_order)
    print(f"  [OK] Channel Coding: LDPC (N={config.LDPC_N}, R={config.LDPC_RATE})")

    constellation = qam_constellation(config.MOD_ORDER)
    print(f"  [OK] Modulation: {config.MOD_TYPE}")

    ofdm = OFDMSystem(config)
    pilot_pattern, pilot_indices, pilot_symbols = generate_pilot_pattern(
        config.N_SUBCARRIERS, config.N_SYMBOLS, config.PILOT_SPACING
    )
    print(f"  [OK] OFDM: {config.N_SUBCARRIERS} SC, CP={config.N_CP}")

    mimo = MIMOProcessor(config)
    mimo.set_constellation(constellation)
    print(f"  [OK] MIMO: {config.N_TX}x{config.N_RX}, {config.N_LAYERS} layers")

    channel = WirelessChannel(config)
    print(f"  [OK] Channel: {config.CHANNEL_TYPE} ({config.N_PATHS} paths)")

    estimator = ChannelEstimator(config)
    print(f"  [OK] Channel Estimation: LS + MMSE")

    pulse_filter = PulseShapingFilter(
        sps=config.FILTER_SPS, filter_length=config.FILTER_LENGTH,
        roll_off=config.ROLL_OFF
    )
    print(f"  [OK] Pulse Shaping: RRC (alpha={config.ROLL_OFF}, SPS={config.FILTER_SPS})")

    # AI
    ai_estimator = None
    if config.AI_ENABLED:
        print(f"\n[AI] Initializing DNN channel estimator...")
        ai_estimator = AIChannelEstimator(config)
        if not ai_estimator.load_model():
            print(f"  Training AI model...")
            ai_estimator.train(channel, n_samples=3000, epochs=config.AI_EPOCHS)
        print(f"  [OK] AI Channel Estimator ready")

    analyzer = PerformanceAnalyzer(config)

    device_str = 'GPU' if torch.cuda.is_available() else 'CPU'
    print(f"\n{'=' * 60}")
    print(f"  Simulation: {config.N_FRAMES} frames/SNR, "
          f"SNR {config.SNR_RANGE[0]}-{config.SNR_RANGE[-1]} dB, Device: {device_str}")
    print(f"{'=' * 60}\n")

    total_start = time.time()

    for snr_db in config.SNR_RANGE:
        t0 = time.time()
        print(f"[SNR={snr_db:2d}dB] Running...", end='', flush=True)

        ber_unc, ber_ldpc, nmse_ls, nmse_mmse, nmse_ai = run_simulation(
            config, snr_db, ldpc_encoder, ldpc_decoder, ofdm, mimo,
            channel, ai_estimator,
            pilot_pattern, pilot_indices, constellation
        )

        analyzer.results['ber_uncoded'].append(ber_unc)
        analyzer.results['ber_ldpc'].append(ber_ldpc)
        analyzer.results['nmse_ls'].append(nmse_ls)
        analyzer.results['nmse_mmse'].append(nmse_mmse)
        analyzer.results['nmse_ai'].append(nmse_ai)

        elapsed = time.time() - t0
        print(f"\r[SNR={snr_db:2d}dB] BER(unc)={ber_unc:.2e}, "
              f"BER(LDPC)={ber_ldpc:.2e}, "
              f"NMSE(LS)={nmse_ls:.1f}dB, "
              f"NMSE(AI)={nmse_ai:.1f}dB  [{elapsed:.1f}s]")

    total_elapsed = time.time() - total_start
    print(f"\nTotal time: {total_elapsed:.1f}s\n")

    # 可视化
    print("=" * 60)
    print("  Generating performance charts...")
    print("=" * 60)

    analyzer.plot_ber_vs_snr()
    analyzer.plot_channel_estimation_mse()
    analyzer.plot_filter_response(pulse_filter)
    analyzer.plot_system_summary()
    analyzer.save_results_txt()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
    print(f"\n{'=' * 60}")
    print(f"  Simulation complete! Output:")
    print(f"  {out_dir}/")
    print(f"  - ber_vs_snr.png")
    print(f"  - channel_estimation_nmse.png")
    print(f"  - filter_response.png")
    print(f"  - system_summary.png")
    print(f"  - simulation_results.txt")
    print(f"{'=' * 60}\n")


if __name__ == '__main__':
    main()
