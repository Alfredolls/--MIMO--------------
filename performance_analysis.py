"""
Performance Analysis Module
Publication-quality charts for MIMO-OFDM simulation results.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os

# ---- Global style ----
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.unicode_minus': False,
    'figure.dpi': 150,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

# Color palette (Tableau 10)
C = {
    'blue':   '#4C72B0',
    'red':    '#C44E52',
    'green':  '#55A868',
    'orange': '#DD8452',
    'purple': '#937860',
    'gray':   '#8C8C8C',
    'pink':   '#CC78BC',
    'teal':   '#64B5CD',
    'gold':   '#C9A946',
}


class PerformanceAnalyzer:

    def __init__(self, config):
        self.config = config
        self.output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
        self.results = {
            'snr_range': config.SNR_RANGE,
            'ber_uncoded': [],
            'ber_ldpc': [],
            'nmse_ls': [],
            'nmse_mmse': [],
            'nmse_ai': [],
        }

    # ================================================================
    def plot_ber_vs_snr(self, save=True):
        """BER vs SNR curve"""
        fig, ax = plt.subplots(figsize=(8, 5.5))
        snr = self.results['snr_range']

        if self.results['ber_uncoded']:
            ax.semilogy(snr, self.results['ber_uncoded'],
                       color=C['gray'], marker='o', ms=7, lw=1.2,
                       ls='--', label='未编码', zorder=3,
                       markerfacecolor='white', markeredgewidth=1.2)
        if self.results['ber_ldpc']:
            ax.semilogy(snr, self.results['ber_ldpc'],
                       color=C['blue'], marker='s', ms=8, lw=2.0,
                       ls='-', label='LDPC (R=1/2)', zorder=4,
                       markerfacecolor=C['blue'], markeredgewidth=0,
                       alpha=0.85)

        ax.set_xlabel('SNR (dB)', fontweight='bold')
        ax.set_ylabel('误比特率 (BER)', fontweight='bold')
        ax.set_title('MIMO-OFDM 系统误比特率性能', fontweight='bold', fontsize=13, pad=12)
        ax.legend(frameon=True, fancybox=True, framealpha=0.9, edgecolor='#cccccc',
                 loc='lower left')
        ax.set_ylim(5e-7, 0.5)
        ax.set_xlim(snr[0] - 1, snr[-1] + 1)

        ax.grid(True, which='major', ls='-', alpha=0.15, color='black')
        ax.grid(True, which='minor', ls=':', alpha=0.08, color='black')
        ax.minorticks_on()
        ax.set_facecolor('#fafafa')
        fig.patch.set_facecolor('white')

        fig.tight_layout()
        if save:
            path = os.path.join(self.output_dir, 'ber_vs_snr.png')
            fig.savefig(path)
            print(f"  BER curve saved: {path}")
        plt.close(fig)

    # ================================================================
    def plot_channel_estimation_mse(self, save=True):
        """Channel Estimation NMSE — LS vs MMSE vs AI"""
        fig, ax = plt.subplots(figsize=(8, 5.5))
        snr = self.results['snr_range']

        if self.results['nmse_ls']:
            ax.plot(snr, self.results['nmse_ls'],
                   color=C['red'], marker='o', ms=7, lw=1.8,
                   ls='-', label='LS', zorder=3,
                   markerfacecolor='white', markeredgewidth=1.5)
        if self.results['nmse_mmse']:
            ax.plot(snr, self.results['nmse_mmse'],
                   color=C['orange'], marker='s', ms=7, lw=1.8,
                   ls='--', label='MMSE', zorder=3,
                   markerfacecolor='white', markeredgewidth=1.2)
        if self.results['nmse_ai']:
            ax.plot(snr, self.results['nmse_ai'],
                   color=C['green'], marker='^', ms=9, lw=2.2,
                   ls='-', label='AI (ResNet+SE)', zorder=4,
                   markerfacecolor=C['green'], markeredgewidth=0,
                   alpha=0.85)

        # Crossover annotation
        ls_vals = self.results.get('nmse_ls', [])
        ai_vals = self.results.get('nmse_ai', [])
        if ls_vals and ai_vals:
            cross_snr = None
            for i in range(len(snr)):
                if ls_vals[i] <= ai_vals[i]:
                    cross_snr = snr[i]
                    break
            if cross_snr is not None and 0 < cross_snr < snr[-1]:
                ax.axvline(x=cross_snr, color='gray', ls=':', lw=1.2, alpha=0.6)
                y_mid = (ls_vals[list(snr).index(cross_snr)] + ai_vals[list(snr).index(cross_snr)]) / 2
                ax.annotate(f'交叉点\n~{cross_snr} dB',
                           xy=(cross_snr, y_mid),
                           xytext=(cross_snr + 3, y_mid - 5),
                           fontsize=8, color='gray', ha='center',
                           arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))

        ax.set_xlabel('SNR (dB)', fontweight='bold')
        ax.set_ylabel('NMSE (dB)', fontweight='bold')
        ax.set_title('信道估计 NMSE 性能对比', fontweight='bold', fontsize=13, pad=12)
        ax.legend(frameon=True, fancybox=True, framealpha=0.9, edgecolor='#cccccc')

        ax.grid(True, which='major', ls='-', alpha=0.15, color='black')
        ax.grid(True, which='minor', ls=':', alpha=0.08, color='black')
        ax.minorticks_on()
        ax.set_facecolor('#fafafa')
        fig.patch.set_facecolor('white')

        fig.tight_layout()
        if save:
            path = os.path.join(self.output_dir, 'channel_estimation_nmse.png')
            fig.savefig(path)
            print(f"  NMSE chart saved: {path}")
        plt.close(fig)

    # ================================================================
    def plot_filter_response(self, pulse_filter, save=True):
        """RRC Filter frequency response"""
        fig, ax = plt.subplots(figsize=(7, 5))
        h = pulse_filter._design_rrc()
        H = np.abs(np.fft.fftshift(np.fft.fft(h, 2048)))
        f = np.linspace(-0.5, 0.5, 2048)
        mag_db = 20 * np.log10(H / np.max(H) + 1e-10)

        ax.plot(f, mag_db, color=C['teal'], lw=2.0, label=f'RRC (α={pulse_filter.roll_off})')
        ax.fill_between(f, mag_db, -80, color=C['teal'], alpha=0.1)

        # Mask boundaries
        ax.axvline(x=-0.5 * (1 + pulse_filter.roll_off) / pulse_filter.sps,
                  color='gray', ls=':', lw=0.8, alpha=0.5)
        ax.axvline(x=0.5 * (1 + pulse_filter.roll_off) / pulse_filter.sps,
                  color='gray', ls=':', lw=0.8, alpha=0.5)

        ax.set_xlabel('归一化频率 (×π rad/sample)', fontweight='bold')
        ax.set_ylabel('幅度 (dB)', fontweight='bold')
        ax.set_xlabel('归一化频率 (×π rad/sample)', fontweight='bold')
        ax.set_ylabel('幅度 (dB)', fontweight='bold')
        ax.set_title(f'根升余弦滤波器频率响应  |  α={pulse_filter.roll_off},  过采样率={pulse_filter.sps},  {pulse_filter.filter_length} 抽头',
                    fontweight='bold', fontsize=11, pad=12)
        ax.set_ylim(-80, 5)
        ax.legend(frameon=True, fancybox=True)

        ax.grid(True, which='major', ls='-', alpha=0.15, color='black')
        ax.grid(True, which='minor', ls=':', alpha=0.08, color='black')
        ax.minorticks_on()
        ax.set_facecolor('#fafafa')
        fig.patch.set_facecolor('white')

        fig.tight_layout()
        if save:
            path = os.path.join(self.output_dir, 'filter_response.png')
            fig.savefig(path)
        plt.close(fig)

    # ================================================================
    def plot_system_summary(self, save=True):
        """4-in-1 system summary with consistent styling"""
        fig = plt.figure(figsize=(14, 10.5))
        snr = list(self.results['snr_range'])

        ls = self.results.get('nmse_ls', [])
        ai = self.results.get('nmse_ai', [])
        mmse = self.results.get('nmse_mmse', [])
        ber_ldpc = self.results.get('ber_ldpc', [])
        ber_unc = self.results.get('ber_uncoded', [])

        # ===== (1) BER — Top-Left =====
        ax1 = fig.add_subplot(2, 2, 1)
        if ber_unc:
            ax1.semilogy(snr, ber_unc, color=C['gray'], marker='o', ms=6, lw=1.0,
                        ls='--', label='未编码', markerfacecolor='white',
                        markeredgewidth=1.0, zorder=3)
        if ber_ldpc:
            ax1.semilogy(snr, ber_ldpc, color=C['blue'], marker='s', ms=7, lw=2.0,
                        ls='-', label='LDPC', markerfacecolor=C['blue'],
                        zorder=4, alpha=0.85)
        ax1.set_xlabel('SNR (dB)', fontweight='bold')
        ax1.set_ylabel('BER', fontweight='bold')
        ax1.set_title('(a)  BER 性能', fontweight='bold', fontsize=11, loc='left', pad=8)
        ax1.legend(frameon=True, fancybox=True, framealpha=0.9, edgecolor='#ccc',
                  loc='lower left')
        ax1.set_ylim(5e-7, 1)
        ax1.grid(True, which='major', ls='-', alpha=0.12, color='black')
        ax1.grid(True, which='minor', ls=':', alpha=0.06, color='black')
        ax1.minorticks_on()
        ax1.set_facecolor('#fafafa')

        # ===== (2) NMSE — Top-Right =====
        ax2 = fig.add_subplot(2, 2, 2)
        if ls:
            ax2.plot(snr, ls, color=C['red'], marker='o', ms=6, lw=1.6, ls='-',
                    label='LS', markerfacecolor='white', markeredgewidth=1.2, zorder=3)
        if mmse:
            ax2.plot(snr, mmse, color=C['orange'], marker='s', ms=6, lw=1.6,
                    ls='--', label='MMSE', markerfacecolor='white',
                    markeredgewidth=1.0, zorder=3)
        if ai:
            ax2.plot(snr, ai, color=C['green'], marker='^', ms=8, lw=2.2, ls='-',
                    label='AI (ResNet+SE)', markerfacecolor=C['green'],
                    zorder=4, alpha=0.85)
        ax2.set_xlabel('SNR (dB)', fontweight='bold')
        ax2.set_ylabel('NMSE (dB)', fontweight='bold')
        ax2.set_title('(b)  信道估计 NMSE', fontweight='bold', fontsize=11,
                     loc='left', pad=8)
        ax2.legend(frameon=True, fancybox=True, framealpha=0.9, edgecolor='#ccc')
        ax2.grid(True, which='major', ls='-', alpha=0.12, color='black')
        ax2.grid(True, which='minor', ls=':', alpha=0.06, color='black')
        ax2.minorticks_on()
        ax2.set_facecolor('#fafafa')

        # ===== (3) Bar comparison — Bottom-Left =====
        ax3 = fig.add_subplot(2, 2, 3)
        if ls and ai:
            mid = min(len(snr) - 1, 5)
            categories = [f'低 SNR ({snr[0]} dB)', f'中 SNR ({snr[mid]} dB)']
            x = np.arange(len(categories))
            w = 0.32
            b1 = ax3.bar(x - w/2, [ls[0], ls[mid]], w,
                        color=C['red'], alpha=0.85, edgecolor='white', linewidth=0.8,
                        label='LS', zorder=3)
            b2 = ax3.bar(x + w/2, [ai[0], ai[mid]], w,
                        color=C['green'], alpha=0.85, edgecolor='white', linewidth=0.8,
                        label='AI (ResNet+SE)', zorder=3)

            ax3.set_ylabel('NMSE (dB)', fontweight='bold')
            ax3.set_title('(c)  关键 SNR 点 LS vs AI 对比', fontweight='bold',
                         fontsize=11, loc='left', pad=8)
            ax3.set_xticks(x)
            ax3.set_xticklabels(categories, fontweight='bold')
            ax3.legend(frameon=True, fancybox=True, framealpha=0.9, edgecolor='#ccc',
                      fontsize=8, loc='lower left')

            # Value labels on bars
            for bars, vals in [(b1, [ls[0], ls[mid]]), (b2, [ai[0], ai[mid]])]:
                for bar, val in zip(bars, vals):
                    offset = 1.0 if val > 0 else -2.5
                    ax3.text(bar.get_x() + bar.get_width()/2, val + offset,
                            f'{val:.1f}', ha='center', fontsize=10, fontweight='bold')

            ax3.grid(True, which='major', ls='-', alpha=0.12, color='black', axis='y')
            ax3.set_facecolor('#fafafa')

        # ===== (4) Info panel — Bottom-Right =====
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.axis('off')
        ax4.set_facecolor('#fefefe')

        cross = None
        if ls and ai:
            for i in range(len(snr)):
                if ls[i] <= ai[i]:
                    cross = snr[i]
                    break

        # Single unified info panel
        sep = "─" * 42
        config_lines = (
            f"  MIMO: {self.config.N_TX}x{self.config.N_RX}  |  "
            f"OFDM: {self.config.N_SUBCARRIERS} 子载波, CP={self.config.N_CP}\n"
            f"  层数: {self.config.N_LAYERS}  |  "
            f"调制: {self.config.MOD_TYPE}  |  "
            f"编码: LDPC (N={self.config.LDPC_N}, R={self.config.LDPC_RATE})\n"
            f"  信道: {self.config.CHANNEL_TYPE} ({self.config.N_PATHS} 径)  |  "
            f"帧数/SNR: {self.config.N_FRAMES}\n"
            f"  AI 模型: ResNet + SE 注意力机制, 多 SNR 训练 (0-30 dB)"
        )

        perf_lines = ""
        if ls and ber_ldpc:
            perf_lines = (
                f"  AI 相对 LS 增益 @ {snr[0]}dB: +{ls[0]-ai[0]:.1f} dB  |  "
                f"LDPC 误码率 @ {snr[0]}dB: {ber_ldpc[0]:.2e}"
            )
            if cross:
                perf_lines += f"\n  LS-AI 交叉点: ~{cross} dB"
            perf_lines += f"\n  LDPC 误码率 @ {snr[-1]}dB: {ber_ldpc[-1]:.2e}"

        text = (
            f"系统配置\n{sep}\n{config_lines}\n\n"
            f"关键性能指标\n{sep}\n{perf_lines}"
        )

        ax4.text(0.05, 0.95, text, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='sans-serif',
                linespacing=1.3,
                bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8f8f8',
                         edgecolor='#cccccc', alpha=0.9))

        fig.suptitle('MIMO-OFDM 系统仿真 — 综合性能分析',
                    fontsize=15, fontweight='bold', y=0.99)

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.patch.set_facecolor('white')

        if save:
            path = os.path.join(self.output_dir, 'system_summary.png')
            fig.savefig(path)
            print(f"  Summary chart saved: {path}")
        plt.close(fig)

    # ================================================================
    def save_results_txt(self):
        path = os.path.join(self.output_dir, 'simulation_results.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("  MIMO-OFDM Wireless Link Simulation Results\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"System Config:\n")
            f.write(f"  MIMO: {self.config.N_TX}x{self.config.N_RX}\n")
            f.write(f"  OFDM: {self.config.N_SUBCARRIERS} SC, CP={self.config.N_CP}\n")
            f.write(f"  Modulation: {self.config.MOD_TYPE}\n")
            f.write(f"  Channel: {self.config.CHANNEL_TYPE}\n")
            f.write(f"  AI: {'Enabled' if self.config.AI_ENABLED else 'Disabled'}\n")
            f.write(f"\nFrames: {self.config.N_FRAMES}\n")
            f.write(f"SNR: {self.results['snr_range'].tolist()} dB\n\n")

            f.write("=" * 60 + "\n")
            f.write("  BER Results\n")
            f.write("=" * 60 + "\n")
            for i, snr in enumerate(self.results['snr_range']):
                line = f"  SNR={snr:3d}dB"
                if i < len(self.results['ber_ldpc']):
                    line += f" | LDPC: {self.results['ber_ldpc'][i]:.2e}"
                if i < len(self.results['ber_uncoded']):
                    line += f" | Uncoded: {self.results['ber_uncoded'][i]:.2e}"
                f.write(line + "\n")

            f.write("\n" + "=" * 60 + "\n")
            f.write("  Channel Estimation NMSE (dB)\n")
            f.write("=" * 60 + "\n")
            for i, snr in enumerate(self.results['snr_range']):
                line = f"  SNR={snr:3d}dB"
                if i < len(self.results['nmse_ls']):
                    line += f" | LS: {self.results['nmse_ls'][i]:.2f}"
                if i < len(self.results['nmse_mmse']):
                    line += f" | MMSE: {self.results['nmse_mmse'][i]:.2f}"
                if i < len(self.results['nmse_ai']):
                    line += f" | AI: {self.results['nmse_ai'][i]:.2f}"
                f.write(line + "\n")

        print(f"  Report saved: {path}")
