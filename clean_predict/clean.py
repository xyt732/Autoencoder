import torch
import torch.nn as nn
import numpy as np
import os
from torchvision import transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
from Autoencoder.trainer import ConvAutoencoder

import warnings
warnings.filterwarnings("ignore")

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# 加载自编码器模型
encoded_space_dim = 10
autoencoder = ConvAutoencoder(encoded_space_dim).to(device)
autoencoder_path = r'C:\Users\24174\Desktop\GAN\Autoencoder\checkpoints\mnist_autoencoder_best.pth'
autoencoder.load_state_dict(torch.load(autoencoder_path, map_location=device))
autoencoder.eval()
print("Autoencoder model loaded successfully")

# 加载对抗样本和原始样本
adversarial_images = np.load(r'C:\Users\24174\Desktop\GAN\FGSM\adversarial_data\adversarial_images.npy')
adversarial_labels = np.load(r'C:\Users\24174\Desktop\GAN\FGSM\adversarial_data\adversarial_labels.npy')
original_images = np.load(r'C:\Users\24174\Desktop\GAN\FGSM\adversarial_data\original_images.npy')
original_labels = np.load(r'C:\Users\24174\Desktop\GAN\FGSM\adversarial_data\original_labels.npy')

print(f"Loaded {len(adversarial_images)} adversarial samples")
print(f"Loaded {len(original_images)} original samples")


# 数据预处理函数
def preprocess_images(images):
    """将图像数据预处理为模型输入格式"""
    # 转换为float32并归一化到[0,1]
    images = images.astype(np.float32) / 255.0
    # 转换为Tensor并调整维度 (N, H, W) -> (N, 1, H, W)
    images = torch.from_numpy(images).unsqueeze(1)
    return images


# 生成净化样本
def clean_adversarial_samples(autoencoder, adversarial_images, batch_size=64):
    """使用自编码器净化对抗样本"""
    cleaned_images = []

    # 预处理图像
    adversarial_tensor = preprocess_images(adversarial_images).to(device)

    # 分批处理
    for i in tqdm(range(0, len(adversarial_images), batch_size), desc="Cleaning adversarial samples"):
        end_idx = min(i + batch_size, len(adversarial_images))
        batch_images = adversarial_tensor[i:end_idx]

        # 使用自编码器净化
        with torch.no_grad():
            cleaned_batch = autoencoder(batch_images)

        # 转换回numpy数组并去除批次维度
        cleaned_batch = cleaned_batch.cpu().squeeze().numpy()

        # 如果批次大小为1，需要确保维度正确
        if cleaned_batch.ndim == 2:
            cleaned_batch = np.expand_dims(cleaned_batch, 0)

        cleaned_images.extend(cleaned_batch)

    # 转换为0-255范围的uint8
    cleaned_images_uint8 = (np.array(cleaned_images) * 255).astype(np.uint8)
    return cleaned_images_uint8


# 生成净化样本
cleaned_images = clean_adversarial_samples(autoencoder, adversarial_images,batch_size=512)

# 保存净化样本
os.makedirs('./cleaned_data', exist_ok=True)
np.save('./cleaned_data/cleaned_images.npy', cleaned_images)
np.save('./cleaned_data/cleaned_labels.npy', adversarial_labels)  # 标签与对抗样本相同

print(f"Generated {len(cleaned_images)} cleaned samples")
print("Cleaned data saved in './cleaned_data/'")


# 可视化一些样本
def visualize_samples(original_images, adversarial_images, cleaned_images, labels, num_samples=5):
    """可视化原始样本、对抗样本和净化样本"""
    fig, axes = plt.subplots(3, num_samples, figsize=(15, 9))

    for i in range(num_samples):
        # 显示原始图像
        axes[0, i].imshow(original_images[i], cmap='gray')
        axes[0, i].set_title(f"Original: {labels[i]}")
        axes[0, i].axis('off')

        # 显示对抗图像
        axes[1, i].imshow(adversarial_images[i], cmap='gray')
        axes[1, i].set_title("Adversarial")
        axes[1, i].axis('off')

        # 显示净化图像
        axes[2, i].imshow(cleaned_images[i], cmap='gray')
        axes[2, i].set_title("Cleaned")
        axes[2, i].axis('off')

    plt.tight_layout()
    plt.savefig('./cleaned_data/sample_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


# 可视化一些样本
visualize_samples(original_images, adversarial_images, cleaned_images, original_labels)


# 计算重构误差
def calculate_reconstruction_error(original, reconstructed):
    """计算原始图像与重构图像之间的MSE误差"""
    mse = np.mean((original.astype(np.float32)/255 - reconstructed.astype(np.float32)/255) ** 2)
    return mse


# 计算平均重构误差
total_error = 0
for i in range(len(original_images)):
    total_error += calculate_reconstruction_error(original_images[i], cleaned_images[i])
avg_error = total_error / len(original_images)

print(f"Average reconstruction error: {avg_error:.6f}")

# 保存重构误差
with open('./cleaned_data/reconstruction_error.txt', 'w') as f:
    f.write(f"Average reconstruction error: {avg_error:.6f}\n")
    f.write(f"Number of samples: {len(original_images)}\n")

print("Reconstruction error saved to './cleaned_data/reconstruction_error.txt'")