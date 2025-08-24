import torch
import torch.nn as nn
import numpy as np
import os
from LeNet_5.model import LeNet5
import matplotlib.pyplot as plt
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore")

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 加载预训练的LeNet-5模型
lenet_model = LeNet5().to(device)
lenet_path = r'C:\Users\24174\Desktop\GAN\LeNet_5\checkpoints\lenet5_best.pth'
lenet_model.load_state_dict(torch.load(lenet_path, map_location=device))
lenet_model.eval()
print("LeNet-5 model loaded successfully")

# 归一化参数（与训练时一致）
mean = 0.1307
std = 0.3081

# 加载所有样本
original_images = np.load(r'C:\Users\24174\Desktop\GAN\FGSM\adversarial_data\original_images.npy')
original_labels = np.load(r'C:\Users\24174\Desktop\GAN\FGSM\adversarial_data\original_labels.npy')
adversarial_images = np.load(r'C:\Users\24174\Desktop\GAN\FGSM\adversarial_data\adversarial_images.npy')
adversarial_labels = np.load(r'C:\Users\24174\Desktop\GAN\FGSM\adversarial_data\adversarial_labels.npy')
cleaned_images = np.load(r'C:\Users\24174\Desktop\GAN\clean_predict\cleaned_data\cleaned_images.npy')
cleaned_labels = np.load(r'C:\Users\24174\Desktop\GAN\clean_predict\cleaned_data\cleaned_labels.npy')

# 修复标签格式 - 将形状从 (N, 1) 转换为 (N,)
original_labels = original_labels.squeeze()
adversarial_labels = adversarial_labels.squeeze()
cleaned_labels = cleaned_labels.squeeze()

print(f"Loaded {len(original_images)} original samples")
print(f"Loaded {len(adversarial_images)} adversarial samples")
print(f"Loaded {len(cleaned_images)} cleaned samples")


# 数据预处理函数
def preprocess_images(images):
    """将图像数据预处理为模型输入格式"""
    # 转换为float32并归一化到[0,1]
    images = images.astype(np.float32) / 255.0
    # 应用与LeNet5训练时相同的归一化
    images = (images - mean) / std
    # 转换为Tensor并调整维度 (N, H, W) -> (N, 1, H, W)
    images = torch.from_numpy(images).unsqueeze(1)
    return images


# 评估函数
def evaluate_model(images, labels, model, device, description, batch_size=64):
    """评估模型在给定数据集上的准确率"""
    # 预处理图像
    images_tensor = preprocess_images(images).to(device)
    labels_tensor = torch.from_numpy(labels).to(device)

    correct = 0
    total = len(images)
    print(f'len({description}): {len(images)}')

    # 分批处理
    for i in tqdm(range(0, total, batch_size), desc=f"Evaluating {description}"):
        # 获取当前批次
        end_idx = min(i + batch_size, total)
        batch_images = images_tensor[i:end_idx]
        batch_labels = labels_tensor[i:end_idx]

        # 预测
        with torch.no_grad():
            outputs = model(batch_images)
            preds = outputs.argmax(dim=1)
            correct += (preds == batch_labels).sum().item()

    print(f'{description} correct: {correct}')
    accuracy = 100 * correct / total
    print(f"{description} accuracy: {accuracy:.2f}% ({correct}/{total})")
    return accuracy, correct, total


batch_size = 512

print(f"Using batch size: {batch_size}")

# 评估模型在原始样本上的准确率
orig_acc, orig_correct, orig_total = evaluate_model(
    original_images, original_labels, lenet_model, device, "Original samples", batch_size
)

# 评估模型在对抗样本上的准确率
adv_acc, adv_correct, adv_total = evaluate_model(
    adversarial_images, adversarial_labels, lenet_model, device, "Adversarial samples", batch_size
)

# 评估模型在净化样本上的准确率
cleaned_acc, cleaned_correct, cleaned_total = evaluate_model(
    cleaned_images, cleaned_labels, lenet_model, device, "Cleaned samples", batch_size
)

# 计算攻击成功率和防御成功率
'''
    攻击成功率 = (原始正确分类样本数 - 对抗样本正确分类数) / 原始正确分类样本数 × 100%
    防御成功率 = (净化后正确分类的对抗样本数 - 对抗样本正确分类数) / (原始样本正确分类数 - 对抗样本正确分类数) × 100%
    防御效率 = (净化后正确分类的对抗样本数 - 对抗样本正确分类数) / 原始样本正确分类数 × 100%
'''
attack_success_rate = 100 * (orig_correct - adv_correct) / orig_correct
defense_success_rate = 100 * (cleaned_correct - adv_correct) / (orig_correct - adv_correct)
defense_efficiency = 100 * (cleaned_correct - adv_correct) / orig_correct

print(f"Attack success rate: {attack_success_rate:.2f}%")
print(f"Defense success rate: {defense_success_rate:.2f}%")
print(f"Defense efficiency: {defense_efficiency:.2f}%")


# 创建热力图可视化，并在热力图中加入预测结果
def create_heatmaps_with_predictions(original_images, adversarial_images, cleaned_images, labels, model, device,
                                    num_samples=5, save_path=None):
    """创建原始-攻击-净化样本的像素差异热力图，并显示预测结果"""
    # 随机选择不同的样本索引
    indices = np.random.choice(len(original_images), num_samples, replace=False)

    fig, axes = plt.subplots(3, num_samples, figsize=(15, 9))
    if num_samples == 1:
        axes = axes.reshape(3, 1)  # 确保单样本时axes形状正确

    for i, idx in enumerate(indices):
        # 预处理图像
        orig_img = preprocess_images(np.array([original_images[idx]])).to(device)
        adv_img = preprocess_images(np.array([adversarial_images[idx]])).to(device)
        cleaned_img = preprocess_images(np.array([cleaned_images[idx]])).to(device)

        # 预测
        with torch.no_grad():
            orig_pred = model(orig_img).argmax(dim=1).item()
            adv_pred = model(adv_img).argmax(dim=1).item()
            cleaned_pred = model(cleaned_img).argmax(dim=1).item()

        # 计算差异
        adv_diff = np.abs(original_images[idx].astype(np.float32) - adversarial_images[idx].astype(np.float32))
        defense_diff = np.abs(adversarial_images[idx].astype(np.float32) - cleaned_images[idx].astype(np.float32))

        # 显示原始图像
        axes[0, i].imshow(original_images[idx], cmap='gray')
        axes[0, i].set_title(f"Original\nTrue: {labels[idx]}, Pred: {orig_pred}", fontsize=10)
        axes[0, i].axis('off')

        # 显示对抗扰动热力图
        im = axes[1, i].imshow(adv_diff, cmap='hot')
        axes[1, i].set_title(f"Adversarial Noise\nPred: {adv_pred}", fontsize=10)
        axes[1, i].axis('off')
        plt.colorbar(im, ax=axes[1, i], fraction=0.046, pad=0.04)

        # 显示净化效果热力图
        im = axes[2, i].imshow(defense_diff, cmap='cool')
        axes[2, i].set_title(f"Defense Effect\nPred: {cleaned_pred}", fontsize=10)
        axes[2, i].axis('off')
        plt.colorbar(im, ax=axes[2, i], fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


# 确保结果目录存在
os.makedirs('./result', exist_ok=True)

# 生成三组不同的热力图可视化
for i in range(3):
    print(f"Generating heatmap visualization set {i + 1}")

    # 可视化热力图
    create_heatmaps_with_predictions(
        original_images,
        adversarial_images,
        cleaned_images,
        original_labels,
        lenet_model,
        device,
        num_samples=10,
        save_path=f'./result/heatmap_with_predictions_set_{i + 1}.png'
    )

# 保存评估结果
with open('./result/evaluation_results.txt', 'w') as f:
    f.write("Autoencoder Defense Evaluation Results\n")
    f.write("=====================================\n\n")
    f.write(f"Model: {lenet_path}\n")
    f.write(f"Autoencoder: {r'C:\Users\24174\Desktop\GAN\Autoencoder\checkpoints\mnist_autoencoder.pth'}\n")
    f.write(f"Device: {device}\n\n")
    f.write(f"Original samples accuracy: {orig_acc:.2f}% ({orig_correct}/{orig_total})\n")
    f.write(f"Adversarial samples accuracy: {adv_acc:.2f}% ({adv_correct}/{adv_total})\n")
    f.write(f"Cleaned samples accuracy: {cleaned_acc:.2f}% ({cleaned_correct}/{cleaned_total})\n\n")
    f.write(f"Attack success rate: {attack_success_rate:.2f}%\n")
    f.write(f"Defense success rate: {defense_success_rate:.2f}%\n")
    f.write(f"Defense efficiency: {defense_efficiency:.2f}%\n\n")
    f.write("Note:\n")
    f.write(
        "- Attack success rate: Percentage of correctly classified original samples that were misclassified as adversarial\n")
    f.write(
        "- Defense success rate: Percentage of successfully attacked samples that were correctly classified after cleaning\n")
    f.write("- Defense efficiency: Overall improvement in accuracy due to defense\n")

print("Evaluation completed. Results saved to './result/evaluation_results.txt'")


# 生成定量结果表
def generate_results_table(orig_acc, adv_acc, cleaned_acc, attack_success_rate, defense_success_rate,
                           defense_efficiency):
    """生成定量结果表"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis('tight')
    ax.axis('off')

    table_data = [
        ["Metric", "Value"],
        ["Original Accuracy", f"{orig_acc:.2f}%"],
        ["Adversarial Accuracy", f"{adv_acc:.2f}%"],
        ["Cleaned Accuracy", f"{cleaned_acc:.2f}%"],
        ["Attack Success Rate", f"{attack_success_rate:.2f}%"],
        ["Defense Success Rate", f"{defense_success_rate:.2f}%"],
        ["Defense Efficiency", f"{defense_efficiency:.2f}%"]
    ]

    table = ax.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    plt.title("Autoencoder Defense Performance", fontsize=14)
    plt.savefig('./result/quantitative_results.png', dpi=300, bbox_inches='tight')
    plt.show()


# 生成定量结果表
generate_results_table(orig_acc, adv_acc, cleaned_acc, attack_success_rate, defense_success_rate, defense_efficiency)