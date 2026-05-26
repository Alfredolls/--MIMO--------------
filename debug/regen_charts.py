import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from config import SystemConfig
from performance_analysis import PerformanceAnalyzer
from filtering import PulseShapingFilter

config = SystemConfig()
analyzer = PerformanceAnalyzer(config)

analyzer.results = {
    'ber_uncoded': [1.66e-1, 1.09e-1, 6.19e-2, 2.63e-2, 1.42e-2, 6.00e-3, 3.18e-3, 2.82e-3, 2.52e-3, 1.88e-5, 1.25e-6],
    'ber_ldpc':   [1.60e-1, 8.52e-2, 3.05e-2, 1.05e-2, 4.42e-3, 2.42e-3, 1.26e-3, 1.95e-3, 2.11e-3, 1.25e-5, 2.51e-6],
    'nmse_ls':    [-4.8, -7.4, -10.5, -13.9, -16.8, -19.7, -22.9, -25.5, -28.4, -31.5, -34.6],
    'nmse_mmse':  [-5.0, -7.5, -10.6, -14.0, -16.9, -19.8, -23.0, -25.6, -28.5, -31.6, -34.7],
    'nmse_ai':    [-9.4, -9.2, -9.2, -9.3, -9.7, -9.1, -9.3, -9.5, -9.5, -9.4, -8.9],
    'snr_range': np.arange(0, 31, 3),
}

analyzer.plot_system_summary()
analyzer.plot_ber_vs_snr()
analyzer.plot_channel_estimation_mse()
analyzer.save_results_txt()

pf = PulseShapingFilter(sps=4, filter_length=33, roll_off=0.25)
analyzer.plot_filter_response(pf)
print("All charts regenerated.")
