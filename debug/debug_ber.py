"""
Diagnose BER=0.5 issue — trace data through pipeline step by step.
"""
import numpy as np
import sys, os, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SystemConfig, generate_pilot_pattern,
    qam_constellation, qam_demodulate_hard, qam_demodulate_soft
)
from channel_coding import LDPCEncoder, LDPCDecoder
from channel_model import WirelessChannel

config = SystemConfig()
np.random.seed(12345)

constellation = qam_constellation(config.MOD_ORDER)
n_bits_per_symbol = int(np.log2(config.MOD_ORDER))

pilot_pattern, pilot_indices, pilot_symbols = generate_pilot_pattern(
    config.N_SUBCARRIERS, config.N_SYMBOLS, config.PILOT_SPACING
)
n_pilot_sc = len(pilot_indices)
n_pilot_sym = config.N_PILOT_SYMBOLS
pilot_sym_idx = [s for s in range(config.N_SYMBOLS) if pilot_pattern[0, s]]

pilot_per_tx = max(1, n_pilot_sc // config.N_TX)
n_pilots_per_tx = pilot_per_tx * n_pilot_sym
tx_pilot_sc = {}
for tx in range(config.N_TX):
    tx_pilot_sc[tx] = pilot_indices[tx * pilot_per_tx:(tx + 1) * pilot_per_tx]

print("=== System Parameters ===")
print(f"Subcarriers: {config.N_SUBCARRIERS}, Symbols: {config.N_SYMBOLS}")
print(f"TX: {config.N_TX}, RX: {config.N_RX}")
print(f"Pilot indices: {pilot_indices}")
print(f"Pilot per TX: {[len(tx_pilot_sc[t]) for t in range(config.N_TX)]}")
print(f"TX0 pilot SC: {tx_pilot_sc[0]}")
print(f"TX1 pilot SC: {tx_pilot_sc[1]}")

# Calculate capacities
n_data_positions = np.sum(~pilot_pattern)  # per TX
n_data_total = n_data_positions * config.N_TX
n_coded_bits_needed = n_data_total * n_bits_per_symbol
n_codewords = n_coded_bits_needed // config.LDPC_N
n_coded_bits_used = n_codewords * config.LDPC_N
n_sym_used = n_coded_bits_used // n_bits_per_symbol
n_sym_per_tx = n_sym_used // config.N_TX

print(f"\n=== Capacity ===")
print(f"Data positions per TX: {n_data_positions}")
print(f"Codewords: {n_codewords}, coded bits used: {n_coded_bits_used}")
print(f"Symbols used: {n_sym_used}, per TX: {n_sym_per_tx}")

n_sym_per_tx_list = [n_sym_per_tx] * config.N_TX
remainder = n_sym_used - n_sym_per_tx * config.N_TX
for tx in range(remainder):
    n_sym_per_tx_list[tx] += 1
n_sym_per_tx_cumsum = np.cumsum([0] + n_sym_per_tx_list)
print(f"Symbols per TX list: {n_sym_per_tx_list}")

# ==== Test Stage 1: LDPC encode/decode (no channel) ====
print(f"\n=== Stage 1: LDPC encode/decode self-test ===")
ldpc_encoder = LDPCEncoder(config.LDPC_N, config.LDPC_K, config.LDPC_MAX_ITER)
ldpc_decoder = LDPCDecoder(ldpc_encoder.H, config.LDPC_MAX_ITER, ldpc_encoder.col_order)

n_info_bits = n_codewords * config.LDPC_K
info_bits = np.random.randint(0, 2, n_info_bits)

# Encode
coded_bits_all = []
for cw in range(n_codewords):
    cw_info = info_bits[cw * config.LDPC_K:(cw + 1) * config.LDPC_K]
    cw_coded = ldpc_encoder.encode(cw_info)
    coded_bits_all.append(cw_coded)
coded_bits = np.concatenate(coded_bits_all)[:n_coded_bits_used]

# Modulate
n_sym_coded = len(coded_bits) // n_bits_per_symbol
coded_bits_trunc = coded_bits[:n_sym_coded * n_bits_per_symbol]
tx_symbols = np.zeros(n_sym_coded, dtype=complex)
for i in range(n_sym_coded):
    bits = coded_bits_trunc[i * n_bits_per_symbol:(i + 1) * n_bits_per_symbol]
    idx = int(sum(bits[b] << b for b in range(n_bits_per_symbol)))
    tx_symbols[i] = constellation[idx]

# Hard demodulate (no noise)
hard_bits = np.zeros(n_sym_coded * n_bits_per_symbol, dtype=int)
for i in range(n_sym_coded):
    dist = np.abs(tx_symbols[i] - constellation)
    hard_idx = np.argmin(dist)
    for b in range(n_bits_per_symbol):
        hard_bits[i * n_bits_per_symbol + b] = (hard_idx >> b) & 1

mod_errors = np.sum(hard_bits != coded_bits_trunc)
print(f"Modulation round-trip errors (should be 0): {mod_errors}")

# Soft demodulate + LDPC decode (no noise)
llr_mat = qam_demodulate_soft(tx_symbols, constellation, noise_var=0.1)
llr_flat = llr_mat.flatten()

decoded_bits_list = []
for cw in range(n_codewords):
    cw_start = cw * config.LDPC_N
    cw_llr = llr_flat[cw_start:cw_start + config.LDPC_N]
    decoded_k = ldpc_decoder.decode(cw_llr)
    decoded_bits_list.append(decoded_k)
decoded_all = np.concatenate(decoded_bits_list)

n_info = n_codewords * config.LDPC_K
info_errors = np.sum(decoded_all[:n_info] != info_bits[:n_info])
print(f"LDPC round-trip info errors (no noise, should be 0): {info_errors} / {n_info}")

if info_errors > 0:
    print("WARNING: LDPC encode/decode has errors even without noise!")
    # Check syndrome
    for cw in range(min(3, n_codewords)):
        cw_start = cw * config.LDPC_N
        orig_cw = coded_bits[cw_start:cw_start + config.LDPC_N]
        syndrome = (ldpc_encoder.H @ orig_cw) % 2
        print(f"  Codeword {cw} syndrome: {np.sum(syndrome)} errors")

# ==== Stage 2: Channel + Equalization test (known channel) ====
print(f"\n=== Stage 2: Data path with perfect CSI ===")
snr_db = 10
noise_var = 10 ** (-snr_db / 10)

channel = WirelessChannel(config)
_, h_freq = channel.generate_channel(n_samples=0)

# Build TX grid
grid_tx = np.zeros((config.N_TX, config.N_SUBCARRIERS, config.N_SYMBOLS), dtype=complex)
tx_data_sym = {}
for tx in range(config.N_TX):
    start = n_sym_per_tx_cumsum[tx]
    end = n_sym_per_tx_cumsum[tx + 1]
    tx_data_sym[tx] = tx_symbols[start:end]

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

# Pass through channel (no noise first)
grid_rx_clean = np.zeros((config.N_RX, config.N_SUBCARRIERS, config.N_SYMBOLS), dtype=complex)
for s in range(config.N_SYMBOLS):
    for sc in range(config.N_SUBCARRIERS):
        H_sc = h_freq[:, :, sc]
        tx_vec = grid_tx[:, sc, s]
        grid_rx_clean[:, sc, s] = H_sc @ tx_vec

# AWGN
noise = np.sqrt(noise_var / 2) * (
    np.random.randn(*grid_rx_clean.shape) + 1j * np.random.randn(*grid_rx_clean.shape)
)
grid_rx = grid_rx_clean + noise

# Perfect CSI equalization
eq_sym_perfect = [[] for _ in range(config.N_TX)]
for s in range(config.N_SYMBOLS):
    for sc in range(config.N_SUBCARRIERS):
        if not pilot_pattern[sc, s]:
            H_true = h_freq[:, :, sc]
            r_vec = grid_rx[:, sc, s]
            I = np.eye(config.N_TX)
            W = np.linalg.inv(H_true.conj().T @ H_true + noise_var * I) @ H_true.conj().T
            eq_vec = W @ r_vec
            for tx in range(config.N_TX):
                eq_sym_perfect[tx].append(eq_vec[tx])

eq_flat_perfect = []
for tx in range(config.N_TX):
    n_take = n_sym_per_tx_list[tx]
    eq_flat_perfect.extend(eq_sym_perfect[tx][:n_take])
eq_symbols_perfect = np.array(eq_flat_perfect)

# SER check
n_check = min(len(eq_symbols_perfect), len(tx_symbols))
eq_check = eq_symbols_perfect[:n_check]
tx_check = tx_symbols[:n_check]
ser = np.sum(np.argmin(np.abs(eq_check[:, None] - constellation[None, :]), axis=1) !=
             np.argmin(np.abs(tx_check[:, None] - constellation[None, :]), axis=1)) / n_check
print(f"Perfect CSI SER @ {snr_db}dB: {ser:.6f}")

# Uncoded BER with perfect CSI
hard_perfect = np.zeros(n_check * n_bits_per_symbol, dtype=int)
for i in range(n_check):
    dist = np.abs(eq_check[i] - constellation)
    hard_idx = np.argmin(dist)
    for b in range(n_bits_per_symbol):
        hard_perfect[i * n_bits_per_symbol + b] = (hard_idx >> b) & 1

ref_coded = coded_bits_trunc[:len(hard_perfect)]
uncoded_ber_perfect = np.sum(hard_perfect != ref_coded) / len(ref_coded)
print(f"Uncoded BER (perfect CSI) @ {snr_db}dB: {uncoded_ber_perfect:.6f}")

# LDPC BER with perfect CSI
llr_perfect = qam_demodulate_soft(eq_check, constellation, noise_var).flatten()
decoded_perfect = []
for cw in range(n_codewords):
    cw_start = cw * config.LDPC_N
    cw_llr = llr_perfect[cw_start:cw_start + config.LDPC_N]
    decoded_k = ldpc_decoder.decode(cw_llr)
    decoded_perfect.append(decoded_k)
decoded_p = np.concatenate(decoded_perfect)
ldpc_ber_perfect = np.sum(decoded_p[:n_info] != info_bits[:n_info]) / n_info
print(f"LDPC BER (perfect CSI) @ {snr_db}dB: {ldpc_ber_perfect:.6f}")

# ==== Stage 3: Test with estimated channel (LS) ====
print(f"\n=== Stage 3: Data path with LS channel estimation ===")

# LS estimation at pilot positions
H_ls_full = np.zeros((config.N_RX, config.N_TX, config.N_SUBCARRIERS), dtype=complex)
for rx in range(config.N_RX):
    for tx in range(config.N_TX):
        sc_list = []
        h_ls_list = []
        for s in pilot_sym_idx:
            for sc in tx_pilot_sc[tx]:
                rx_val = grid_rx[rx, sc, s]
                h_ls = rx_val
                sc_list.append(sc)
                h_ls_list.append(h_ls)

        if len(sc_list) == 0:
            continue

        sc_arr = np.array(sc_list)
        h_ls_arr = np.array(h_ls_list)
        # Sort by sc for interpolation
        sort_idx = np.argsort(sc_arr)
        sc_sorted = sc_arr[sort_idx]
        h_sorted = h_ls_arr[sort_idx]

        for sc in range(config.N_SUBCARRIERS):
            if sc <= sc_sorted[0]:
                H_ls_full[rx, tx, sc] = h_sorted[0]
            elif sc >= sc_sorted[-1]:
                H_ls_full[rx, tx, sc] = h_sorted[-1]
            else:
                idx = np.searchsorted(sc_sorted, sc)
                if sc_sorted[idx] == sc_sorted[idx-1]:
                    # Handle duplicate SC indices (two pilot symbols at same SC)
                    H_ls_full[rx, tx, sc] = h_sorted[idx]
                else:
                    t = (sc - sc_sorted[idx-1]) / (sc_sorted[idx] - sc_sorted[idx-1])
                    H_ls_full[rx, tx, sc] = h_sorted[idx-1] + t * (h_sorted[idx] - h_sorted[idx-1])

# Check NMSE
h_power = np.sum(np.abs(h_freq)**2)
nmse_ls = 10 * np.log10(np.sum(np.abs(H_ls_full - h_freq)**2) / (h_power + 1e-10) + 1e-10)
print(f"LS NMSE: {nmse_ls:.2f} dB")

# MMSE estimation
H_mmse_full = np.zeros((config.N_RX, config.N_TX, config.N_SUBCARRIERS), dtype=complex)
for rx in range(config.N_RX):
    for tx in range(config.N_TX):
        sc_list = []
        h_mmse_list = []
        for s in pilot_sym_idx:
            for sc in tx_pilot_sc[tx]:
                rx_val = grid_rx[rx, sc, s]
                h_mmse = (1.0 / (1.0 + noise_var)) * rx_val
                sc_list.append(sc)
                h_mmse_list.append(h_mmse)

        if len(sc_list) == 0:
            continue

        sc_arr = np.array(sc_list)
        hist_arr = np.array(h_mmse_list)
        sort_idx = np.argsort(sc_arr)
        sc_sorted = sc_arr[sort_idx]
        h_sorted = hist_arr[sort_idx]

        for sc in range(config.N_SUBCARRIERS):
            if sc <= sc_sorted[0]:
                H_mmse_full[rx, tx, sc] = h_sorted[0]
            elif sc >= sc_sorted[-1]:
                H_mmse_full[rx, tx, sc] = h_sorted[-1]
            else:
                idx = np.searchsorted(sc_sorted, sc)
                if sc_sorted[idx] == sc_sorted[idx-1]:
                    H_mmse_full[rx, tx, sc] = h_sorted[idx]
                else:
                    t = (sc - sc_sorted[idx-1]) / (sc_sorted[idx] - sc_sorted[idx-1])
                    H_mmse_full[rx, tx, sc] = h_sorted[idx-1] + t * (h_sorted[idx] - h_sorted[idx-1])

nmse_mmse = 10 * np.log10(np.sum(np.abs(H_mmse_full - h_freq)**2) / (h_power + 1e-10) + 1e-10)
print(f"MMSE NMSE: {nmse_mmse:.2f} dB")

# Equilibrium with estimated channel
eq_sym_est = [[] for _ in range(config.N_TX)]
for s in range(config.N_SYMBOLS):
    for sc in range(config.N_SUBCARRIERS):
        if not pilot_pattern[sc, s]:
            H_est = H_mmse_full[:, :, sc]
            r_vec = grid_rx[:, sc, s]
            I = np.eye(config.N_TX)
            W = np.linalg.inv(H_est.conj().T @ H_est + noise_var * I) @ H_est.conj().T
            eq_vec = W @ r_vec
            for tx in range(config.N_TX):
                eq_sym_est[tx].append(eq_vec[tx])

eq_flat_est = []
for tx in range(config.N_TX):
    n_take = n_sym_per_tx_list[tx]
    eq_flat_est.extend(eq_sym_est[tx][:n_take])
eq_symbols_est = np.array(eq_flat_est)

n_check_est = min(len(eq_symbols_est), len(tx_symbols))
eq_check_est = eq_symbols_est[:n_check_est]

ser_est = np.sum(np.argmin(np.abs(eq_check_est[:, None] - constellation[None, :]), axis=1) !=
                 np.argmin(np.abs(tx_check[:n_check_est, None] - constellation[None, :]), axis=1)) / n_check_est
print(f"SER (estimated CSI) @ {snr_db}dB: {ser_est:.6f}")

# Uncoded BER with estimated CSI
hard_est = np.zeros(n_check_est * n_bits_per_symbol, dtype=int)
for i in range(n_check_est):
    dist = np.abs(eq_check_est[i] - constellation)
    hard_idx = np.argmin(dist)
    for b in range(n_bits_per_symbol):
        hard_est[i * n_bits_per_symbol + b] = (hard_idx >> b) & 1

ref_est = coded_bits_trunc[:len(hard_est)]
uncoded_ber_est = np.sum(hard_est != ref_est) / len(ref_est)
print(f"Uncoded BER (estimated CSI) @ {snr_db}dB: {uncoded_ber_est:.6f}")

# LDPC BER with estimated CSI
llr_est = qam_demodulate_soft(eq_check_est, constellation, noise_var).flatten()
decoded_est = []
for cw in range(n_codewords):
    cw_start = cw * config.LDPC_N
    cw_llr = llr_est[cw_start:cw_start + config.LDPC_N]
    decoded_k = ldpc_decoder.decode(cw_llr)
    decoded_est.append(decoded_k)
decoded_e = np.concatenate(decoded_est)
ldpc_ber_est = np.sum(decoded_e[:n_info] != info_bits[:n_info]) / n_info
print(f"LDPC BER (estimated CSI) @ {snr_db}dB: {ldpc_ber_est:.6f}")

# ==== Stage 4: Check symbol ordering consistency ====
print(f"\n=== Stage 4: Symbol ordering check ===")

test_sym_per_tx = n_sym_per_tx  # 810
test_n_used = test_sym_per_tx * config.N_TX  # 3240
print(f"Test: n_sym_used={test_n_used}, per TX={test_sym_per_tx}")
test_symbols = np.arange(test_n_used, dtype=complex)  # 0, 1, 2, ...

test_tx_data = {}
test_cumsum = [0]
for tx in range(config.N_TX):
    test_cumsum.append(test_cumsum[-1] + test_sym_per_tx)
    test_tx_data[tx] = test_symbols[test_cumsum[tx]:test_cumsum[tx+1]]

# Fill grid
test_grid = np.zeros((config.N_TX, config.N_SUBCARRIERS, config.N_SYMBOLS), dtype=complex)
for tx in range(config.N_TX):
    for s in pilot_sym_idx:
        for sc in tx_pilot_sc[tx]:
            test_grid[tx, sc, s] = 1.0 + 0.0j

    data_sym = test_tx_data[tx]
    d_idx = 0
    for s in range(config.N_SYMBOLS):
        for sc in range(config.N_SUBCARRIERS):
            if not pilot_pattern[sc, s] and d_idx < len(data_sym):
                test_grid[tx, sc, s] = data_sym[d_idx]
                d_idx += 1

# "Extract" — same order as what equalization would do
test_extracted = [[] for _ in range(config.N_TX)]
for s in range(config.N_SYMBOLS):
    for sc in range(config.N_SUBCARRIERS):
        if not pilot_pattern[sc, s]:
            for tx in range(config.N_TX):
                test_extracted[tx].append(test_grid[tx, sc, s])

# Check ordering
ordering_ok = True
for tx in range(config.N_TX):
    expected = test_tx_data[tx]
    actual = np.array(test_extracted[tx][:test_sym_per_tx])
    if not np.allclose(expected, actual):
        print(f"TX{tx}: ORDERING MISMATCH!")
        mismatches = np.where(np.abs(expected - actual) > 0.01)[0]
        print(f"  {len(mismatches)} mismatches out of {len(expected)}")
        for i in mismatches[:10]:
            print(f"  idx {i}: expected {expected[i]}, got {actual[i]}")
        ordering_ok = False
        break

if ordering_ok:
    print("Symbol ordering is CORRECT between TX and RX extraction.")
else:
    print("SYMBOL ORDERING BUG FOUND!")

# ==== Stage 5: Dedicated MIMO equalization test ====
print(f"\n=== Stage 5: MIMO equalization with known channel ===")

np.random.seed(42)
H_test = (np.random.randn(4, 4) + 1j * np.random.randn(4, 4)) / np.sqrt(2)
print(f"Channel condition number: {np.linalg.cond(H_test):.1f}")

const_qpsk = qam_constellation(4)

for snr_test in [0, 10, 20, 30]:
    nv = 10 ** (-snr_test / 10)
    n_test_syms = 1000
    ser_acc = 0
    n_trials = 100
    for _ in range(n_trials):
        qam_idx = np.random.randint(0, 4, (4, n_test_syms))
        tx_vecs = const_qpsk[qam_idx]  # 4 TX x n_syms
        noise = np.sqrt(nv/2) * (np.random.randn(4, n_test_syms) + 1j * np.random.randn(4, n_test_syms))
        rx_vecs = H_test @ tx_vecs + noise
        I4 = np.eye(4)
        W = np.linalg.inv(H_test.conj().T @ H_test + nv * I4) @ H_test.conj().T
        eq_vecs = W @ rx_vecs
        for stream in range(4):
            eq_idx = np.argmin(np.abs(eq_vecs[stream, :, None] - const_qpsk[None, :]), axis=1)
            ser_acc += np.sum(eq_idx != qam_idx[stream, :])
    ser = ser_acc / (n_trials * n_test_syms * 4)
    print(f"  SNR={snr_test:2d}dB: SER={ser:.6f}")

# ==== Stage 6: Detailed channel & equalization check ====
print(f"\n=== Stage 6: Detailed single-position check ===")
print(f"h_freq shape: {h_freq.shape}")
print(f"H at sc=0:\n{h_freq[:, :, 0]}")
H_cond = np.linalg.cond(h_freq[:, :, 0])
print(f"H condition number: {H_cond:.1f}")
print(f"All SC same H? {np.allclose(h_freq[:, :, 0], h_freq[:, :, 1])}")

# Test position (0,0) - first data position
sc, ss = 0, 0
H0 = h_freq[:, :, sc]
tx0 = grid_tx[:, sc, ss]
r0_clean = H0 @ tx0
print(f"\n(sc=0,s=0) tx_vec: {tx0}")
print(f"  |tx|^2 = {np.sum(np.abs(tx0)**2):.4f}")
print(f"  r_clean (no noise): {r0_clean}")
print(f"  |r|^2 = {np.sum(np.abs(r0_clean)**2):.4f}")

# ZF (perfect CSI, no noise)
W_zf = np.linalg.pinv(H0)
eq_zf = W_zf @ r0_clean
print(f"  ZF eq (no noise): {eq_zf}")
print(f"  ZF eq matches tx? {np.allclose(eq_zf, tx0, atol=1e-10)}")

# Check a few more subcarriers
print(f"\nFirst 3 non-pilot positions ZF test:")
cnt = 0
for ss2 in range(config.N_SYMBOLS):
    for sc2 in range(config.N_SUBCARRIERS):
        if not pilot_pattern[sc2, ss2] and cnt < 3:
            H = h_freq[:, :, sc2]
            tx_v = grid_tx[:, sc2, ss2]
            eq_z = np.linalg.pinv(H) @ (H @ tx_v)
            err = np.sum(np.abs(eq_z - tx_v)**2)
            print(f"  (s={ss2},sc={sc2}): ZF err={err:.2e}, cond={np.linalg.cond(H):.1f}")
            cnt += 1

# ==== Stage 7: Direct comparison of Stage 2 vs Stage 5 MIMO ====
print(f"\n=== Stage 7: Direct MIMO test with simulation's H ===")
const_qpsk = qam_constellation(4)
# Use the same H from the simulation
H_sim = h_freq[:, :, 0]  # frequency-flat channel
print(f"Simulation H condition number: {np.linalg.cond(H_sim):.1f}")
for snr_test in [0, 10, 20, 30]:
    nv = 10 ** (-snr_test / 10)
    n_test_syms = 1000
    ser_acc = 0
    n_trials = 100
    for _ in range(n_trials):
        qam_idx = np.random.randint(0, 4, (4, n_test_syms))
        tx_vecs = const_qpsk[qam_idx]
        noise = np.sqrt(nv/2) * (np.random.randn(4, n_test_syms) + 1j * np.random.randn(4, n_test_syms))
        rx_vecs = H_sim @ tx_vecs + noise
        W = np.linalg.inv(H_sim.conj().T @ H_sim + nv * np.eye(4)) @ H_sim.conj().T
        eq_vecs = W @ rx_vecs
        for stream in range(4):
            eq_idx = np.argmin(np.abs(eq_vecs[stream, :, None] - const_qpsk[None, :]), axis=1)
            ser_acc += np.sum(eq_idx != qam_idx[stream, :])
    ser = ser_acc / (n_trials * n_test_syms * 4)
    print(f"  SNR={snr_test:2d}dB: SER={ser:.6f}")

print("\n=== Done ===")
