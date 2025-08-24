import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import numpy as np
import os
from LeNet_5.model import LeNet5
import matplotlib.pyplot as plt

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 归一化参数（与训练时一致）
mean = 0.1307
std = 0.3081

# 加载预训练的LeNet-5模型
model = LeNet5().to(device)
model_path = r'C:\Users\24174\Desktop\GAN\LeNet_5\checkpoints\lenet5_best.pth'
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# 加载对抗样本和原始样本
adversarial_images = np.load('./adversarial_data/adversarial_images.npy')
adversarial_labels = np.load('./adversarial_data/adversarial_labels.npy')
original_images = np.load('./adversarial_data/original_images.npy')
original_labels = np.load('./adversarial_data/original_labels.npy')

print(f"Loaded {len(adversarial_images)} adversarial samples")
print(f"Loaded {len(original_images)} original samples")

# 数据预处理转换
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((mean,), (std,))
])


# 评估函数
def evaluate_model(images, labels, model, device, description):
    """
    评估模型在给定数据集上的准确率

    参数:
    images: 图像数据 (numpy数组)
    labels: 标签数据 (numpy数组)
    model: 要评估的模型
    device: 设备
    description: 数据集描述
    """
    correct = 0
    total = len(images)

    # 创建一个进度条
    from tqdm import tqdm

    for i in tqdm(range(total), desc=f"Evaluating {description}"):
        # 获取图像和标签
        image = images[i]
        label = labels[i]

        # 将图像转换为Tensor并添加批次维度
        image_tensor = transform(image).unsqueeze(0).to(device)
        label_tensor = torch.tensor([label]).to(device)

        # 预测
        with torch.no_grad():
            output = model(image_tensor)
            pred = output.argmax(dim=1)

            # 检查预测是否正确
            if pred.item() == label_tensor.item():
                correct += 1

    accuracy = 100 * correct / total
    print(f"{description} accuracy: {accuracy:.2f}%")
    return accuracy, correct, total


# 评估模型在原始样本上的准确率
orig_acc, orig_correct, orig_total = evaluate_model(
    original_images, original_labels, model, device, "Original samples"
)

# 评估模型在对抗样本上的准确率
adv_acc, adv_correct, adv_total = evaluate_model(
    adversarial_images, adversarial_labels, model, device, "Adversarial samples"
)

# 计算攻击成功率
attack_success_rate = 100 * (orig_correct - adv_correct) / orig_correct
print(f"Attack success rate: {attack_success_rate:.2f}%")


# 可视化一些样本
def visualize_samples(original_images, adversarial_images, labels, num_samples=5):
    """
    可视化原始样本和对应的对抗样本

    参数:
    original_images: 原始图像数组
    adversarial_images: 对抗图像数组
    labels: 标签数组
    num_samples: 要可视化的样本数量
    """
    fig, axes = plt.subplots(2, num_samples, figsize=(15, 6))

    for i in range(num_samples):
        # 显示原始图像
        axes[0, i].imshow(original_images[i], cmap='gray')
        axes[0, i].set_title(f"Original: {labels[i]}")
        axes[0, i].axis('off')

        # 显示对抗图像
        axes[1, i].imshow(adversarial_images[i], cmap='gray')

        # 预测对抗样本的标签
        image_tensor = transform(adversarial_images[i]).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(image_tensor)
            pred = output.argmax(dim=1).item()

        axes[1, i].set_title(f"Adversarial: {pred}")
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig('./adversarial_data/sample_comparison.png')
    plt.show()


# 可视化一些样本
visualize_samples(original_images, adversarial_images, original_labels)

# 保存结果到文件
with open('./result/evaluation_results.txt', 'w') as f:
    f.write("Model Evaluation Results\n")
    f.write("=======================\n\n")
    f.write(f"Model: {model_path}\n")
    f.write(f"Device: {device}\n\n")
    f.write(f"Original samples accuracy: {orig_acc:.2f}% ({orig_correct}/{orig_total})\n")
    f.write(f"Adversarial samples accuracy: {adv_acc:.2f}% ({adv_correct}/{adv_total})\n")
    f.write(f"Attack success rate: {attack_success_rate:.2f}%\n")

print("Evaluation completed. Results saved to './adversarial_data/evaluation_results.txt'")