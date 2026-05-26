import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from channel_model import WirelessChannel
from config import SystemConfig

config = SystemConfig()
print(f'Subcarriers: {config.N_SUBCARRIERS}')
print(f'fs = {config.N_SUBCARRIERS * 15000} Hz = {config.N_SUBCARRIERS * 15} kHz')

channel = WirelessChannel(config)
_, h_freq = channel.generate_channel(n_samples=0)

h0 = np.abs(h_freq[0, 0, :])
print(f'H[0,0,:] magnitude: min={h0.min():.3f}, max={h0.max():.3f}, std={h0.std():.3f}')
print(f'Frequency selectivity (std/mean): {h0.std()/h0.mean():.3f}')

print(f'delays: {channel.delays}')
print(f'delay indices: {[int(d*channel.fs) for d in channel.delays]}')
print(f'unique delay taps: {len(set(int(d*channel.fs) for d in channel.delays))}')
