"""Sweep RRC delay to find correct downsampling timing"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SystemConfig, generate_pilot_pattern, qam_constellation
from ofdm import OFDMModulator
from filtering import PulseShapingFilter

config = SystemConfig()
constellation = qam_constellation(4)
pilot_pattern, pilot_indices, _ = generate_pilot_pattern(256, 14, 2)
ofdm_mod = OFDMModulator(config)
pf = PulseShapingFilter(sps=4, filter_length=33, roll_off=0.25)
pilot_sym_idx = [3, 10]

grid = np.zeros((256, 14), dtype=complex)
n_data = np.sum(~pilot_pattern)
tx_sym = constellation[np.random.randint(0, 4, n_data)]
d_idx = 0
for s in range(14):
    for sc in range(256):
        if not pilot_pattern[sc, s] and d_idx < n_data:
            grid[sc, s] = tx_sym[d_idx]; d_idx += 1
for s in pilot_sym_idx:
    grid[pilot_indices, s] = 1+0j

time_sig = ofdm_mod.modulate(grid)
shaped = pf.upsample_and_filter(time_sig)
mf = pf.matched_filter(shaped)

sym_len = 256 + 64
n_total = sym_len * 14
best_ser, best_delay = 1.0, 0

for delay in range(0, 200, 1):
    ds = np.zeros(n_total, dtype=complex)
    for i in range(n_total):
        idx = delay + i * 4
        if idx < len(mf):
            ds[i] = mf[idx]
    grid_rx = ofdm_mod.demodulate(ds)
    rx_d = [grid_rx[sc, s] for s in range(14) for sc in range(256) if not pilot_pattern[sc, s]]
    tx_d = [grid[sc, s] for s in range(14) for sc in range(256) if not pilot_pattern[sc, s]]
    rx_d_arr = np.array(rx_d)
    tx_d_arr = np.array(tx_d)
    scale = np.mean(np.abs(tx_d_arr)) / (np.mean(np.abs(rx_d_arr)) + 1e-10)
    rx_d_arr *= scale
    ser = np.mean(np.argmin(np.abs(rx_d_arr[:, None] - constellation[None, :]), axis=1) !=
                  np.argmin(np.abs(tx_d_arr[:, None] - constellation[None, :]), axis=1))
    if ser < best_ser:
        best_ser, best_delay = ser, delay
    if delay % 20 == 0:
        print(f'  delay={delay:3d}: SER={ser:.4f}  best so far: delay={best_delay}, SER={best_ser:.6f}')

print(f'\nBest: delay={best_delay}, SER={best_ser:.6f}')
print(f'filter_length-1 = {pf.filter_length - 1}')
print(f'filter_length = {pf.filter_length}')
