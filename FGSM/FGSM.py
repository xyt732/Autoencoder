import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from LeNet_5.model import LeNet5
import numpy as np
import os

import warnings

warnings.filterwarnings("ignore")

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 超参数
epsilon = 0.3  # 扰动大小
num_samples = 1000  # 生成1000个对抗样本

# 归一化参数（与训练时一致）
mean = 0.1307
std = 0.3081

# 加载MNIST测试集 - 使用与训练时相同的预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((mean,), (std,))  # 归一化
])

test_dataset = datasets.MNIST(
    root=r'C:\Users\24174\Desktop\GAN\dataset', train=False, download=False, transform=transform)

test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=1, shuffle=False)

# 加载预训练的LeNet-5模型
model = LeNet5().to(device)
model_path = r'C:\Users\24174\Desktop\GAN\LeNet_5\checkpoints\lenet5_best.pth'  # 模型参数保存路径
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# 评估模型准确率
correct = 0
total = 0
with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)
print(f'Model accuracy on test set: {100 * correct / total}%')


# FGSM攻击函数
def fgsm_attack(image, epsilon, data_grad):
    # 获取梯度的符号方向
    sign_data_grad = data_grad.sign()
    # 生成对抗样本
    perturbed_image = image + epsilon * sign_data_grad
    # 将像素值裁剪到合理范围内
    # 由于使用了归一化，我们需要考虑归一化后的范围
    # 归一化后的像素值范围大约是 [-0.4242, 2.8215] (基于均值0.1307和标准差0.3081)
    perturbed_image = torch.clamp(perturbed_image, -0.4242, 2.8215)

    return perturbed_image


# 生成对抗样本
adversarial_images = []
adversarial_labels = []
original_images = []
original_labels = []

# 遍历测试数据加载器，直到生成足够数量的对抗样本
for i, (data, target) in enumerate(test_loader):
    # 当生成的样本数量达到指定数量时，停止循环
    if len(adversarial_images) >= num_samples:
        break

    # 将数据和目标标签移动到指定设备
    data, target = data.to(device), target.to(device)
    # 设置输入数据需要计算梯度，以便后续进行反向传播
    data.requires_grad = True
    # 将数据输入模型，获取预测输出
    output = model(data)
    # 获取模型的初始预测结果（预测类别）
    init_pred = output.argmax(dim=1, keepdim=True)

    # 如果模型已经错误分类，则跳过这个样本
    if init_pred.item() != target.item():
        continue

    # 计算损失函数：使用交叉熵损失
    loss = F.cross_entropy(output, target)
    # 清零模型参数的梯度
    model.zero_grad()
    # 反向传播，计算损失相对于输入数据的梯度
    loss.backward()
    # 获取输入数据的梯度
    data_grad = data.grad.data
    # 使用FGSM方法生成对抗样本
    perturbed_data = fgsm_attack(data, epsilon, data_grad)

    # 将生成的对抗样本从GPU移动到CPU，转换为numpy数组，并去除批次维度
    adversarial_images.append(perturbed_data.cpu().detach().squeeze().numpy())
    # 保存对应的标签（同样移动到CPU并转换为numpy数组）
    adversarial_labels.append(target.cpu().numpy())
    # 保存原始样本（用于后续比较和可视化）
    original_images.append(data.cpu().detach().squeeze().numpy())
    # 保存原始标签
    original_labels.append(target.cpu().numpy())

    # 打印进度
    if len(adversarial_images) % 100 == 0:
        print(f'Generated {len(adversarial_images)} adversarial samples')

# 反归一化并转换为0-255范围的uint8
adversarial_images_unnorm = [(img * std) + mean for img in adversarial_images]
adversarial_images_uint8 = (np.array(adversarial_images_unnorm) * 255).astype(np.uint8)
adversarial_labels = np.array(adversarial_labels)

original_images_unnorm = [(img * std) + mean for img in original_images]
original_images_uint8 = (np.array(original_images_unnorm) * 255).astype(np.uint8)
original_labels = np.array(original_labels)

# 保存对抗样本和标签
os.makedirs('./adversarial_data', exist_ok=True)
np.save('./adversarial_data/adversarial_images.npy', adversarial_images_uint8)
np.save('./adversarial_data/adversarial_labels.npy', adversarial_labels)
np.save('./adversarial_data/original_images.npy', original_images_uint8)
np.save('./adversarial_data/original_labels.npy', original_labels)

print(f"Generated {len(adversarial_images)} adversarial samples")
print("Adversarial data saved in './adversarial_data/'")