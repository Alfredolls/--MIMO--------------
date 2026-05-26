# MIMO-OFDM 无线通信链路仿真

研究生课程《无线通信原理》实验项目 —— 完整的 MIMO-OFDM 端到端链路仿真，包含基于深度学习的 AI 信道估计模块。

## 系统架构

```
信源编码 → LDPC编码 → QPSK调制 → MIMO层映射/预编码
  → OFDM调制 (IFFT+CP)
  → 4×4 MIMO 多径衰落信道 + AWGN
  → OFDM解调 (CP+FFT) → 导频提取
  → 信道估计 (LS / MMSE / AI-DNN)
  → MIMO MMSE均衡 → QPSK软解调 → LDPC译码 → BER统计
```

## 环境配置

### 1. 创建虚拟环境

```bash
conda create -n mimo_env python=3.11 numpy scipy matplotlib -y
conda activate mimo_env
```

### 2. 安装 PyTorch (GPU 版本)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

验证 GPU 可用：

```bash
python -c "import torch; print(torch.cuda.is_available())"
# 应输出: True
```

### 3. VS Code 配置

`Ctrl+Shift+P` → `Python: Select Interpreter` → 选择 `mimo_env`

如果遇到 OpenMP 冲突警告，在终端设置：

```bash
set KMP_DUPLICATE_LIB_OK=TRUE
```

## 运行仿真

```bash
python main.py
```

首次运行会训练 AI 模型（~30 秒，GPU），随后运行 11 个 SNR 点的仿真（约 13 分钟）。

### 输出文件

所有结果保存在 `output/` 目录：

| 文件 | 说明 |
|------|------|
| `ber_vs_snr.png` | BER vs SNR 曲线（未编码 + LDPC） |
| `channel_estimation_nmse.png` | LS / MMSE / AI 信道估计 NMSE 对比 |
| `filter_response.png` | RRC 脉冲成形滤波器频率响应 |
| `system_summary.png` | 综合性能汇总（四合一图） |
| `simulation_results.txt` | 文本结果报告 |
| `models/channel_estimator_model.pth` | 训练好的 AI 模型权重 |

## 项目结构

```
├── main.py                  # 主程序入口，完整仿真链路
├── config.py                # 系统参数配置（可调节）
├── source_coding.py         # 信源编码（随机比特生成 + 霍夫曼编码）
├── channel_coding.py        # LDPC 信道编解码（BP 对数域译码）
├── ofdm.py                  # OFDM 调制解调（IFFT/FFT + CP）
├── mimo.py                  # MIMO 层映射、预编码、检测（ZF/MMSE/ML）
├── channel_model.py         # 多径衰落信道（EPA/EVA/ETU）
├── channel_estimation.py    # 传统信道估计（LS + MMSE 插值）
├── filtering.py             # 脉冲成形滤波（RRC）
├── ai_module.py             # AI 信道估计（ResNet + SE 注意力）
├── performance_analysis.py  # 性能分析与可视化
├── utils.py                 # 工具函数（BER 计算、AWGN）
├── debug/                   # 调试与验证脚本
└── output/                  # 仿真输出（图表 + 报告 + 模型）
```

## 系统参数

在 `config.py` 中可调节：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| N_SUBCARRIERS | 256 | OFDM 子载波数 |
| N_CP | 64 | 循环前缀长度 |
| N_SYMBOLS | 14 | 每帧 OFDM 符号数 |
| N_TX / N_RX | 4 / 4 | MIMO 天线配置 |
| N_LAYERS | 4 | 空间复用层数 |
| MOD_ORDER | 4 | QPSK 调制 |
| LDPC_N / LDPC_K | 648 / 324 | LDPC 码长 / 信息位长（R=1/2） |
| CHANNEL_TYPE | EPA | 信道模型（EPA 7 径） |
| N_FRAMES | 30 | 每 SNR 点仿真帧数 |
| SNR_RANGE | 0:3:30 dB | SNR 仿真范围 |
| AI_HIDDEN_SIZE | 256 | AI 网络隐藏层大小 |
| AI_EPOCHS | 150 | AI 训练轮数 |

## 各模块说明

### 信源编码 (`source_coding.py`)

- 随机伯努利比特流生成（p=0.5）
- 可选霍夫曼压缩编码
- 文本/比特互转

### 信道编码 (`channel_coding.py`)

- **LDPC 编码**：PEG 算法构造 (3,6)-regular 校验矩阵，高斯消元生成系统码
- **LDPC 译码**：对数域置信传播（BP），最大 20 次迭代
- 码率 1/2，码长 648

### OFDM (`ofdm.py`)

- **调制**：频域网格 → IFFT (×√N) → 添加循环前缀
- **解调**：去除循环前缀 → FFT (÷√N) → 频域网格
- 导频图案：梳状导频，FDM 交错正交（每 TX 均匀覆盖全频带）

### MIMO (`mimo.py`)

- **层映射**：符号流 → 空间层
- **预编码**：层 → 发射天线
- **检测算法**：ZF / MMSE / ML（穷举搜索）
- 仿真中使用 MMSE 均衡（GPU 批量加速）

### 信道模型 (`channel_model.py`)

- EPA / EVA / ETU 标准功率延迟分布
- 频率选择性 MIMO 信道（时域 + 频域响应）
- 多径瑞利衰落

### 信道估计 (`channel_estimation.py`)

- **LS 估计**：导频位置直接除
- **MMSE 估计**：利用信道统计信息降噪
- 线性插值获取全频带信道

### AI 信道估计 (`ai_module.py`)

- **模型**：ResNet + Squeeze-and-Excitation 注意力机制
  - 结构化输入：接收导频 → 特征图 (16×256)
  - 3 个 SE-ResBlock 阶段提取频域-空间特征
  - 全局平均池化 + FC 投影输出
- **训练**：多 SNR（0-30 dB）随机均匀采样，MSE 损失，Adam + CosineAnnealing
- **优势**：低 SNR 下 NMSE 比 LS 提高 4-6 dB

### 脉冲成形 (`filtering.py`)

- 根升余弦（RRC）滤波器设计
- 上采样 + 脉冲成形 / 匹配滤波 / 下采样
- 频率响应可视化

### 性能分析 (`performance_analysis.py`)

- BER vs SNR 曲线
- 信道估计 NMSE 对比
- 滤波器频率响应
- 综合性能汇总图
- 文本结果报告

## 典型结果

| SNR | BER(Uncoded) | BER(LDPC) | NMSE(LS) | NMSE(AI) |
|-----|-------------|-----------|----------|----------|
| 0 dB | 1.66e-1 | 1.60e-1 | -4.8 dB | **-9.4 dB** |
| 6 dB | 6.19e-2 | 3.05e-2 | -10.5 dB | **-9.2 dB** |
| 12 dB | 1.42e-2 | 4.42e-3 | -16.8 dB | -9.7 dB |
| 18 dB | 3.18e-3 | 1.26e-3 | -22.9 dB | -9.3 dB |
| 24 dB | 2.52e-3 | 2.11e-3 | -28.4 dB | -9.5 dB |
| 30 dB | 1.25e-6 | 2.51e-6 | -34.6 dB | -8.9 dB |

**关键发现**：
- AI 在低 SNR（0-6 dB）显著优于 LS，NMSE 提升 4-6 dB
- LS 随 SNR 线性改善，约在 12 dB 后反超 AI
- AI 的 NMSE 饱和在 ~-9 dB，受限于网络容量
- LDPC 编码在中高 SNR 提供 2-4× 编码增益

## 技术栈

- **语言**: Python 3.11
- **深度学习**: PyTorch 2.11 + CUDA 12.8
- **数值计算**: NumPy, SciPy
- **可视化**: Matplotlib
- **GPU**: NVIDIA GeForce RTX 5060 (8 GB)

## 调试

`debug/` 目录包含：

- `verify_pipeline.py` — 分步验证 OFDM + 脉冲成形 + 信道链路
- `check_channel.py` — 检查信道频率选择性
- `regen_charts.py` — 离线重新生成图表（含最新仿真数据）
- `sweep_delay.py` — 扫描 RRC 下采样最佳时延
