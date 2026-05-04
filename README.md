# Image Fusion — 多模态图像与红外光谱融合

基于深度学习的可见光与红外图像融合工具，适用于遥感和军事目标检测场景。

## 功能特性

- **多种融合方法**：小波变换 (DWT)、DenseFuse、SwinFusion
- **标准评估指标**：EN、SD、AG、MI、SSIM、VIF
- **TNO 数据集支持**：自动下载和预处理
- **命令行 & Notebook**：灵活的使用方式

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 下载 TNO 数据集
python data/download_tno.py

# 使用小波变换融合（无需训练）
python test.py --method wavelet --data_dir data/tno

# 训练 DenseFuse 模型
python train.py --model densefuse --epochs 100

# 评估所有方法
python evaluate.py --data_dir data/tno
```

## 项目结构

```
├── configs/          # 配置文件
├── data/             # 数据加载和下载
├── models/           # 融合模型实现
├── utils/            # 评估指标和可视化
├── train.py          # 训练脚本
├── test.py           # 推理脚本
├── evaluate.py       # 评估脚本
└── notebooks/        # 演示 Notebook
```

## 融合方法

| 方法 | 类型 | 需要训练 | 说明 |
|------|------|----------|------|
| Wavelet Fusion | 传统 | 否 | 基于离散小波变换的频域融合 |
| DenseFuse | 深度学习 | 是 | Encoder-Fusion-Decoder 架构 |
| SwinFusion | 深度学习 | 是 | 基于 Swin Transformer 的融合 |

## 评估指标

- **EN (Entropy)**: 信息量
- **SD (Standard Deviation)**: 对比度
- **AG (Average Gradient)**: 清晰度
- **MI (Mutual Information)**: 源图像信息保留
- **SSIM**: 结构相似性
- **VIF**: 视觉信息保真度

## License

MIT
