# 基于MNIST的自编码器对抗防御与可视化

## 项目概述

本项目通过自编码器（Autoencoder）实现对抗样本净化，验证防御效果。
使用MNIST数据集训练CNN自编码器和LeNet-5分类器，并使用FGSM攻击方法生成对抗样本，最终评估自编码器对抗防御的有效性。

## 项目目标

- **模型准备**: 训练CNN自编码器，在MNIST训练集上达到重构误差<0.02
- **攻击生成**: 使用FGSM(ε=0.3)在LeNet-5分类器上生成1000张对抗样本
- **防御评估**: 测试净化前后样本的分类准确率，并进行可视化分析

## 项目结构

```bash
GAN/
├── Autoencoder/                 # 自编码器相关文件
│   ├── checkpoints/            # 训练检查点
│   ├── result/                 # 训练结果
│   ├── __init__.py            # 模块初始化
│   └── trainer.py             # 自编码器训练脚本
├── clean_predict/              # 干净样本预测
│   ├── cleaned_data/          # 净化后的数据
│   ├── result/                # 预测结果
│   ├── clean.py              # 数据净化脚本
│   └── predict.py            # 预测脚本
├── dataset/                    # 数据集
│   └── MNIST/                 # MNIST数据集
├── FGSM/                      # FGSM攻击相关
│   ├── adversarial_data/      # 对抗样本数据
│   ├── result/               # FGSM攻击结果
│   ├── FGSM.py              # FGSM攻击实现
│   └── predict.py           # 对抗样本预测
├── LeNet_5/                   # LeNet-5分类器
│   ├── checkpoints/          # 模型检查点
│   ├── result/              # 训练结果
│   ├── __init__.py         # 模块初始化
│   ├── model.py            # LeNet-5模型定义
│   └── trainer.py          # LeNet-5训练脚本
└── README.md               # 项目说明文档
```

## 环境要求

```
pytorch >= 2.0.0
```

## 使用方法

### 1. 数据准备

MNIST数据集将自动下载到指定的目录下。

### 2. 训练LeNet-5分类器

```bash
cd LeNet_5
python trainer.py
```

训练后的模型将保存在`checkpoints/`目录下。

### 3. 训练自编码器

```bash
cd Autoencoder
python trainer.py
```

自编码器模型结构:
- **编码器**: Conv2D(1→8) → ReLU → Conv2D(8→16) → BatchNorm → ReLU → Conv2D(16→32) → ReLU → Flatten → Linear(288→128) → ReLU → Linear(128→encoded_dim)
- **解码器**: Linear(encoded_dim→128) → ReLU → Linear(128→288) → ReLU → Unflatten → ConvTranspose2D(32→16) → BatchNorm → ReLU → ConvTranspose2D(16→8) → BatchNorm → ReLU → ConvTranspose2D(8→1) → Sigmoid
- **目标**: 在训练集重构误差 < 0.02 并且训练20个epoch,保留在测试集上表现最好的模型

### 4. 生成对抗样本

```bash
cd FGSM
python FGSM.py
```

使用FGSM攻击方法生成1000张对抗样本:
- 扰动强度: ε = 0.3
- 攻击目标: LeNet-5分类器

### 5. 对抗样本净化

```bash
cd clean_predict
python clean.py
```

使用训练好的自编码器对对抗样本进行净化处理。

### 6. 防御效果评估

```bash
# 评估净化前的对抗样本
cd FGSM
python predict.py

# 评估净化后的样本
cd clean_predict
python predict.py
```

## 实验结果

### 定量结果

| 样本类型(1000个) | 分类准确率 | 攻击成功率 |
|-------------|-------|-------|
| 原始样本        | 100%  | -     |
| 对抗样本(FGSM)  | 44.3% | 55.7% |
| 净化后样本       | 80.9% | 19.1% |

![本地图片](./clean_predict/result/quantitative_results.png "指标图") 

### 可视化结果

项目生成3张可视化图像，共30个样本，包括:
- **原始样本**: 干净的MNIST手写数字
- **对抗样本**: 添加FGSM扰动后的样本
- **净化样本**: 经过自编码器重构的样本
- **热力图**: 展示像素差异分布

<div align="center">
  <img src="./clean_predict/result/heatmap_with_predictions_set_1.png" alt="热力图1" title="热力图1">
</div>
-
-
<div align="center">
  <img src="./clean_predict/result/heatmap_with_predictions_set_2.png" alt="热力图2" title="热力图2">
</div>
-
-
<div align="center">
  <img src="./clean_predict/result/heatmap_with_predictions_set_3.png" alt="热力图3" title="热力图3">
</div>

## 技术分析

### 自编码器防御原理

1. **重构机制**: 自编码器学习数据的主要特征，重构过程可以去除对抗扰动
2. **降维压缩**: 编码器将输入压缩到低维空间，丢失部分对抗信息，相当于去噪

### 防御局限性

<div align="center">
  <img src="./clean_predict/result/img.png" alt="示例" title="示例">
</div>

1. **精度损失-主要不足**: 净化过程会损失部分原始信息，影响分类精度，重构后反而分类错误，如图所示:
2. **强攻击脆弱性**: 面对更强的对抗攻击 效果有限
3. **计算开销**: 需要额外的前向传播过程，增加推理时间
4. **模型依赖性**: 防御效果依赖于自编码器的训练质量



