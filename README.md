# Decoder-Only Transformer 中期作业
本仓库为《大模型基础与应用》课程中期作业的完整实现，**从零手工搭建了一个 Decoder-only Transformer 模型**，并在 Tiny Shakespeare 数据集上完成了字符级语言建模任务。

+ ✅ **纯手工实现**：未使用 `torch.nn.Transformer` 等高层封装。
+ ✅ **架构选择**：Decoder-only（符合作业“加 decoder block → 80–90 分”要求）。
+ ✅ **任务类型**：自回归字符级语言建模（Language Modeling）。
+ ✅ **数据集**：Tiny Shakespeare（约 1 MB，作业推荐“Ideal for first training test”）。
+ ✅ **训练环境**：仅需 CPU，内存占用低，适合本地验证。

## 📁 仓库结构
本项目严格遵循作业代码开源要求，目录组织如下：

```decoder-only-transformer-midterm-pu/
├── src/                  # 核心源代码
│   ├── model.py          # Decoder-only Transformer 模型实现
│   ├── data.py           # 数据加载与预处理
│   ├── train.py          # 一体化训练脚本（主实验 + 消融实验）
│   └── utils.py          # 工具函数（causal mask、位置编码等）
├── data/                 # 数据集目录
│   └── tiny_shakespeare.txt  # 原始数据（已包含，无需额外下载）
├── results/              # 实验结果输出目录
│   ├── loss_curve_ablation.png        # 消融实验对比图（原始）
│   ├── loss_curve_ablation_smoothed.png # 消融实验对比图（平滑后）
│   ├── train_losses_full.csv          # 主实验每个 batch 的 loss
│   └── train_losses_no_pe.csv         # 消融实验每个 batch 的 loss
│   ├── model_full.pth                 # 主实验训练好的模型
│   └── model_no_pe.pth                # 消融实验训练好的模型
├── scripts/              # 可执行脚本
│   ├── run.sh            # 重现实验的 exact 命令
│   └── plot_smoothed_loss.ipynb       # 生成平滑对比图的 Jupyter Notebook
├── requirements.txt      # Python 依赖列表
└── README.md             # 项目说明（含运行命令、硬件要求、GitHub 链接）
```
## ⚙️ 环境配置
### 创建 Conda 环境（Python 3.12）
```bash
conda create -n transformer python=3.12 -y
conda activate transformer
```
### 安装依赖
```bash
pip install -r requirements.txt
```
> `requirements.txt`** 内容**：  
`torch>=2.0.0`  
`matplotlib>=3.7.0`  
`numpy>=1.24.0`
>
## ▶️ 运行实验
### 重现实验（Exact Command）
```bash
bash scripts/run.sh
```
该脚本执行以下 **exact 命令**（含随机种子）：
```bash
python -m src.train --seed 42 --epochs 2 --batch_size 16 --block_size 64 --d_model 64 --num_heads 2
```
> 🔑 **说明**：  
所有超参数均使用 `src/train.py` 中的默认值，无需额外传参。
>
## 📊 实验结果
训练完成后，结果将自动保存至 `results/` 目录：
+ `loss_curve.png`：训练 loss 曲线（作业要求图表）
+ `train_losses.csv`：每 epoch 的 loss 数值（可用于报告表格）
+ `model.pth`：训练好的模型权重（可选）
## 💻 硬件要求
+ **设备**：仅需 CPU（无需 GPU）
+ **内存**：≥4 GB
+ **存储**：约 50 MB 可用空间
+ **预计运行时间**：约 2 小时（2 个 epoch，现代 CPU 如 Intel i5/i7）
## 📚 报告说明
完整技术报告（中文，≥5 页，LaTeX 编译）已单独提交 PDF，内容包括：
+ Transformer 动机与背景
+ 数学推导（含所有公式）
+ 关键代码片段（如 `scaled_dot_product_attention`）
+ 实验设置与超参数表
+ **消融实验**（有/无位置编码对比）
+ 结果分析与可视化
## 🔗 数据集来源
+ **Tiny Shakespeare**：  
[https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)  
（已包含在 `data/tiny_shakespeare.txt` 中，确保可复现）
## 📜 使用许可
本项目仅用于课程学习与非商业用途。

## 📌 注意
1. 确保 `scripts/run.sh` 内容为：
```bash
#!/bin/bash
python -m src.train --seed 42 --epochs 2 --batch_size 16 --block_size 64 --d_model 64 --num_heads 2
```
2. 确保 `data/tiny_shakespeare.txt` 存在于 `data/` 目录

