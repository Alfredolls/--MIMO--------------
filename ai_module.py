"""
AI模块：基于深度学习的信道估计
使用 ResNet + Squeeze-and-Excitation 注意力机制从接收导频估计CSI

模型架构 (2026 SOTA-inspired):
  - 将导频输入重塑为结构化特征图
  - 多个 SE-Residual 1D卷积块 提取频域-空间特征
  - Squeeze-and-Excitation 通道注意力自适应校准特征
  - 全局上下文聚合 → 输出全频带信道估计

对比传统LS/MMSE方法，展示AI在无线通信中的优势。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os


# ==================== 神经网络模块 ====================
class SELayer(nn.Module):
    """Squeeze-and-Excitation 通道注意力 (CVPR 2018, TPAMI 2019)

    对每个特征通道学习一个权重，自适应地强调有用通道、抑制无用通道。
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C, L)
        b, c, _ = x.shape
        y = x.mean(dim=2)  # global average pooling over length dim
        y = self.fc(y).view(b, c, 1)
        return x * y


class SEResBlock(nn.Module):
    """SE-Residual 1D卷积块

    两个 Conv1D + BN + ReLU，带 SE 注意力和残差连接。
    """
    def __init__(self, in_ch, out_ch, kernel_size=5, stride=1, reduction=4):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, 1, padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SELayer(out_ch, reduction)
        self.relu = nn.ReLU(inplace=True)

        # 1x1 conv for residual when channel dims change
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1, stride, bias=False) if in_ch != out_ch else nn.Identity()
        self.bn_shortcut = nn.BatchNorm1d(out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        identity = self.bn_shortcut(self.shortcut(x))

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += identity
        return self.relu(out)


class ChannelEstimationNet(nn.Module):
    """ResNet + SE 信道估计网络

    将接收导频重塑为结构化特征图，通过 SE-ResBlock 堆叠提取频域-
    空间相关特征，最后投影到全频带信道估计。

    输入: (B, input_dim)  扁平化导频实数向量
    输出: (B, output_dim) 全频带信道实数向量
    """
    def __init__(self, input_dim, output_dim, hidden_size=128):
        super().__init__()

        # 将扁平输入映射到结构化特征图: (B, C0, L)
        self.C0 = 16
        self.L0 = 256  # pilot positions along frequency axis
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, self.C0 * self.L0),
            nn.ReLU(inplace=True),
        )

        # SE-ResBlock 堆叠
        # 阶段1: 16→32
        self.stage1 = SEResBlock(16, 32, kernel_size=7, reduction=4)
        # 阶段2: 32→64, 下采样
        self.stage2 = nn.Sequential(
            SEResBlock(32, 64, kernel_size=5, stride=2, reduction=4),
            SEResBlock(64, 64, kernel_size=5, reduction=4),
        )
        # 阶段3: 64→128
        self.stage3 = nn.Sequential(
            SEResBlock(64, 128, kernel_size=3, stride=2, reduction=4),
            SEResBlock(128, 128, kernel_size=3, reduction=4),
        )

        # 全局特征聚合
        self.global_pool = nn.AdaptiveAvgPool1d(1)  # → (B, 128, 1)

        # 输出投影
        hidden_dim = 256
        self.output_proj = nn.Sequential(
            nn.Linear(128, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        # x: (B, input_dim)
        x = self.input_proj(x)
        x = x.view(-1, self.C0, self.L0)  # (B, 16, 256)

        x = self.stage1(x)   # (B, 32, 256)
        x = self.stage2(x)   # (B, 64, 64)
        x = self.stage3(x)   # (B, 128, 16)

        x = self.global_pool(x).squeeze(-1)  # (B, 128)
        x = self.output_proj(x)              # (B, output_dim)
        return x


class AIChannelEstimator:
    """
    AI信道估计器
    功能：训练/加载模型、使用神经网络进行信道估计
    """

    def __init__(self, config):
        self.config = config
        self.n_tx = config.N_TX
        self.n_rx = config.N_RX
        self.n_fft = config.N_SUBCARRIERS
        self.n_symbols = config.N_SYMBOLS
        self.pilot_spacing = config.PILOT_SPACING

        # 导频数量
        self.n_pilot_sc = self.n_fft // self.pilot_spacing
        self.n_pilot_sym = config.N_PILOT_SYMBOLS
        self.total_pilots = self.n_pilot_sc * self.n_pilot_sym

        # 输入维度: 每个导频位置的接收信号 (n_rx个天线)
        self.input_dim = 2 * self.n_rx * self.total_pilots
        # 输出维度: 全频带信道 (n_rx * n_tx * n_fft)
        self.output_dim = 2 * self.n_rx * self.n_tx * self.n_fft

        # 设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 创建或加载模型
        self.model = ChannelEstimationNet(
            self.input_dim, self.output_dim,
            hidden_size=config.AI_HIDDEN_SIZE
        ).to(self.device)

        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.AI_LR)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.AI_EPOCHS
        )

        self.is_trained = False
        self.model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            config.AI_MODEL_PATH
        )

    def _preprocess_input(self, rx_pilots):
        """
        预处理接收导频作为网络输入
        rx_pilots: shape (n_rx, total_pilots) 复数
        返回: shape (batch, input_dim) 实数tensor
        """
        if rx_pilots.ndim == 2:
            rx_pilots = rx_pilots.reshape(1, self.n_rx, -1)

        batch = rx_pilots.shape[0]
        # 分离实部和虚部
        real_part = np.real(rx_pilots)
        imag_part = np.imag(rx_pilots)
        features = np.concatenate([real_part, imag_part], axis=1).reshape(batch, -1)
        return torch.tensor(features, dtype=torch.float32).to(self.device)

    def _preprocess_target(self, H_true):
        """
        预处理真实信道作为训练目标
        H_true: shape (n_rx, n_tx, n_fft) 复数
        返回: shape (batch, output_dim) 实数tensor
        """
        if H_true.ndim == 3:
            H_true = H_true.reshape(1, *H_true.shape)

        batch = H_true.shape[0]
        # 分离实部和虚部
        real_part = np.real(H_true)
        imag_part = np.imag(H_true)
        targets = np.concatenate([real_part, imag_part], axis=1).reshape(batch, -1)
        return torch.tensor(targets, dtype=torch.float32).to(self.device)

    def _reconstruct_h_est(self, nn_output, batch_idx=0):
        """
        将网络输出重构为信道矩阵
        nn_output: torch tensor shape (batch, output_dim)
        返回: shape (n_rx, n_tx, n_fft) 复数信道估计
        """
        output = nn_output.detach().cpu().numpy()
        if output.ndim == 2:
            output = output[batch_idx]
        half = len(output) // 2
        real_part = output[:half].reshape(self.n_rx, self.n_tx, self.n_fft)
        imag_part = output[half:].reshape(self.n_rx, self.n_tx, self.n_fft)
        return real_part + 1j * imag_part

    def generate_training_data(self, channel_model, n_samples=10000, snr_db=None):
        """
        生成训练数据集 —— FDM正交导频 + 多SNR混合训练。

        每份样本随机抽取 SNR，让模型学会在不同噪声水平下估计信道。
        """
        if snr_db is None:
            snr_min = self.config.AI_TRAIN_SNR_MIN
            snr_max = self.config.AI_TRAIN_SNR_MAX
        else:
            snr_min = snr_max = snr_db

        n_pilot_sc = self.n_fft // self.pilot_spacing
        n_pilot_sym = self.config.N_PILOT_SYMBOLS
        pilot_per_tx = max(1, n_pilot_sc // self.n_tx)
        total_pilots_in = pilot_per_tx * n_pilot_sym * self.n_tx

        all_pilot_sc = np.arange(0, self.n_fft, self.pilot_spacing)

        X_data = []
        y_data = []

        for i in range(n_samples):
            # 随机 SNR (均匀分布)
            snr_val = np.random.uniform(snr_min, snr_max)

            # 生成信道
            _, H_freq = channel_model.generate_channel(n_samples=0)

            # 构建 FDM 正交导频
            rx_pilots = np.zeros((self.n_rx, total_pilots_in), dtype=complex)
            p_idx = 0
            for sym in range(n_pilot_sym):
                for tx in range(self.n_tx):
                    # 交错导频: 每个TX的导频均匀分布在整个频带
                    tx_pilots_sc = all_pilot_sc[tx::self.n_tx][:pilot_per_tx]
                    for sc in tx_pilots_sc:
                        tx_vec = np.zeros(self.n_tx, dtype=complex)
                        tx_vec[tx] = 1.0 + 0.0j
                        rx_pilots[:, p_idx] = H_freq[:, :, sc] @ tx_vec
                        p_idx += 1

            # 加噪声
            noise_power = 10 ** (-snr_val / 10)
            noise = np.sqrt(noise_power / 2) * (
                np.random.randn(*rx_pilots.shape) + 1j * np.random.randn(*rx_pilots.shape)
            )
            rx_pilots += noise

            X_data.append(self._preprocess_input(rx_pilots).cpu().numpy())
            y_data.append(self._preprocess_target(H_freq).cpu().numpy())

        return np.vstack(X_data), np.vstack(y_data)

    def train(self, channel_model, n_samples=5000, epochs=None, verbose=True):
        """
        训练AI信道估计模型
        """
        if epochs is None:
            epochs = self.config.AI_EPOCHS

        if verbose:
            print(f"\n{'='*60}")
            print(f"  开始训练AI信道估计模型 (Device: {self.device})")
            print(f"  训练样本: {n_samples}, Epochs: {epochs}")
            print(f"  SNR范围: {self.config.AI_TRAIN_SNR_MIN}-{self.config.AI_TRAIN_SNR_MAX} dB (随机均匀采样)")
            print(f"  网络结构: {self.input_dim} → {self.config.AI_HIDDEN_SIZE} → "
                  f"{self.config.AI_HIDDEN_SIZE*2} → {self.config.AI_HIDDEN_SIZE} → {self.output_dim}")
            print(f"{'='*60}")

        # 生成训练数据
        X_train, y_train = self.generate_training_data(
            channel_model, n_samples=n_samples
        )

        # 转为tensor
        X_train = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y_train = torch.tensor(y_train, dtype=torch.float32).to(self.device)

        # 划分训练/验证集
        split = int(0.8 * len(X_train))
        X_val, y_val = X_train[split:], y_train[split:]

        # 训练循环
        self.model.train()
        best_val_loss = float('inf')

        for epoch in range(epochs):
            self.optimizer.zero_grad()
            pred = self.model(X_train)
            loss = self.criterion(pred, y_train)
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            # 验证
            self.model.eval()
            with torch.no_grad():
                val_pred = self.model(X_val)
                val_loss = self.criterion(val_pred, y_val)
            self.model.train()

            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                self._save_model()
                self.is_trained = True

            if verbose and (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch+1:4d}/{epochs} | "
                      f"Train Loss: {loss.item():.6f} | "
                      f"Val Loss: {val_loss.item():.6f} | "
                      f"LR: {self.scheduler.get_last_lr()[0]:.6f}")

        if verbose:
            print(f"  训练完成! 最佳验证损失: {best_val_loss:.6f}")
            print(f"{'='*60}\n")

        self.is_trained = True
        return best_val_loss

    def estimate(self, rx_pilots):
        """
        使用AI进行信道估计
        rx_pilots: shape (n_rx, total_pilots) 接收导频 (复数)
        返回: shape (n_rx, n_tx, n_fft) 估计的频域信道
        """
        if not self.is_trained:
            raise RuntimeError("模型未训练，请先调用train()或load_model()")

        self.model.eval()
        with torch.no_grad():
            x = self._preprocess_input(rx_pilots)
            output = self.model(x)
            H_est = self._reconstruct_h_est(output)

        return H_est

    def _save_model(self):
        """保存模型权重"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'config': {
                'n_tx': self.n_tx,
                'n_rx': self.n_rx,
                'n_fft': self.n_fft,
                'hidden_size': self.config.AI_HIDDEN_SIZE,
            }
        }, self.model_path)

    def load_model(self):
        """加载预训练模型"""
        if os.path.exists(self.model_path):
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.is_trained = True
            print(f"  已加载预训练AI模型: {self.model_path}")
            return True
        else:
            print(f"  预训练模型不存在: {self.model_path}，需要先训练")
            return False

    def compute_nmse(self, H_true, H_est):
        """
        计算归一化均方误差 (NMSE)
        NMSE = ||H_est - H_true||^2 / ||H_true||^2
        """
        error = np.sum(np.abs(H_est - H_true)**2)
        power = np.sum(np.abs(H_true)**2)
        return 10 * np.log10(error / power + 1e-10)
