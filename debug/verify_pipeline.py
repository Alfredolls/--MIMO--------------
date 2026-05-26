"""Step-by-step pipeline verification"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (SystemConfig, generate_pilot_pattern,
                    qam_constellation, qam_demodulate_soft)
from channel_coding import LDPCEncoder, LDPCDecoder
from ofdm import OFDMModulator
from channel_model import WirelessChannel
from filtering import PulseShapingFilter

config = SystemConfig()
np.random.seed(42)

constellation = qam_constellation(config.MOD_ORDER)
pilot_pattern, pilot_indices, _ = generate_pilot_pattern(
    config.N_SUBCARRIERS, config.N_SYMBOLS, config.PILOT_SPACING)
channel = WirelessChannel(config)
ofdm_mod = OFDMModulator(config)
pulse_filter = PulseShapingFilter(sps=config.FILTER_SPS,
                                  filter_length=config.FILTER_LENGTH,
                                  roll_off=config.ROLL_OFF)
pilot_sym_idx = [s for s in range(config.N_SYMBOLS) if pilot_pattern[0, s]]

# Fill ALL data positions to avoid empty-position false errors
n_bps = 2
n_data_pos = np.sum(~pilot_pattern)
tx_sym = np.array([constellation[np.random.randint(0, 4)] for _ in range(n_data_pos)])
d_idx = 0

# --- Test 1: OFDM round-trip (no channel, no pulse shaping) ---
print("Test 1: OFDM round-trip (no channel, no pulse shaping)")
grid = np.zeros((config.N_SUBCARRIERS, config.N_SYMBOLS), dtype=complex)
d_idx = 0
for s in range(config.N_SYMBOLS):
    for sc in range(config.N_SUBCARRIERS):
        if not pilot_pattern[sc, s] and d_idx < len(tx_sym):
            grid[sc, s] = tx_sym[d_idx]
            d_idx += 1
for s in pilot_sym_idx:
    grid[pilot_indices, s] = 1.0 + 0.0j

time_sig = ofdm_mod.modulate(grid)
grid_rx = ofdm_mod.demodulate(time_sig)

rx_d, tx_d = [], []
for s in range(config.N_SYMBOLS):
    for sc in range(config.N_SUBCARRIERS):
        if not pilot_pattern[sc, s]:
            rx_d.append(grid_rx[sc, s])
            tx_d.append(grid[sc, s])
rx_d = np.array(rx_d); tx_d = np.array(tx_d[:len(rx_d)])
ser1 = np.mean(np.argmin(np.abs(rx_d[:,None]-constellation[None,:]), axis=1) !=
               np.argmin(np.abs(tx_d[:,None]-constellation[None,:]), axis=1))
print(f"  SER = {ser1:.6f} {'PASS' if ser1 < 1e-6 else 'FAIL'}")

# --- Test 2: OFDM + Pulse shaping round-trip (no channel) ---
print("Test 2: OFDM + Pulse shaping (no channel)")
shaped = pulse_filter.upsample_and_filter(time_sig)
mf = pulse_filter.matched_filter(shaped)
ds = pulse_filter.downsample(mf)
sym_len = config.N_SUBCARRIERS + config.N_CP
n_exp = sym_len * config.N_SYMBOLS
if len(ds) < n_exp:
    ds = np.pad(ds, (0, n_exp - len(ds)))
ds = ds[:n_exp]
grid_rx2 = ofdm_mod.demodulate(ds)

rx_d2, tx_d2 = [], []
for s in range(config.N_SYMBOLS):
    for sc in range(config.N_SUBCARRIERS):
        if not pilot_pattern[sc, s]:
            rx_d2.append(grid_rx2[sc, s])
            tx_d2.append(grid[sc, s])
rx_d2 = np.array(rx_d2); tx_d2 = np.array(tx_d2[:len(rx_d2)])
# Scale compensation
scale = np.mean(np.abs(rx_d2)) / np.mean(np.abs(tx_d2)) if np.mean(np.abs(tx_d2)) > 0 else 1
rx_d2 = rx_d2 / max(scale, 1e-10)
ser2 = np.mean(np.argmin(np.abs(rx_d2[:,None]-constellation[None,:]), axis=1) !=
               np.argmin(np.abs(tx_d2[:,None]-constellation[None,:]), axis=1))
print(f"  SER = {ser2:.6f} {'PASS' if ser2 < 0.01 else 'FAIL (check timing)'}")

# --- Test 3: With flat channel ---
print("Test 3: OFDM + Pulse + flat channel")
_, h_freq = channel.generate_channel(n_samples=0)
h_time_flat = np.zeros((1, 1, 1), dtype=complex)
h_time_flat[0, 0, 0] = 1.0 + 0.0j  # Perfect channel

tx_mat = shaped.reshape(1, -1)
n_tx = tx_mat.shape[1]
rx3 = channel.apply_channel(tx_mat, h_time_flat)[:, :n_tx]
mf3 = pulse_filter.matched_filter(rx3[0, :])
ds3 = pulse_filter.downsample(mf3)
if len(ds3) < n_exp:
    ds3 = np.pad(ds3, (0, n_exp - len(ds3)))
ds3 = ds3[:n_exp]
grid_rx3 = ofdm_mod.demodulate(ds3)

rx_d3, tx_d3 = [], []
for s in range(config.N_SYMBOLS):
    for sc in range(config.N_SUBCARRIERS):
        if not pilot_pattern[sc, s]:
            rx_d3.append(grid_rx3[sc, s])
            tx_d3.append(grid[sc, s])
rx_d3 = np.array(rx_d3); tx_d3 = np.array(tx_d3[:len(rx_d3)])
scale3 = np.mean(np.abs(rx_d3)) / np.mean(np.abs(tx_d3)) if np.mean(np.abs(tx_d3)) > 0 else 1
rx_d3 = rx_d3 / max(scale3, 1e-10)
ser3 = np.mean(np.argmin(np.abs(rx_d3[:,None]-constellation[None,:]), axis=1) !=
               np.argmin(np.abs(tx_d3[:,None]-constellation[None,:]), axis=1))
print(f"  SER = {ser3:.6f} {'PASS' if ser3 < 0.01 else 'FAIL'}")

print("\nSummary:")
print(f"  OFDM only:     {'PASS' if ser1<1e-6 else 'FAIL'}")
print(f"  +Pulse shape:  {'PASS' if ser2<0.01 else 'FAIL'}")
print(f"  +Flat channel: {'PASS' if ser3<0.01 else 'FAIL'}")
