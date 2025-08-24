import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import logging
import os
from datetime import datetime

import warnings
warnings.filterwarnings("ignore")

# 定义编码器模型
class Encoder(nn.Module):
    def __init__(self, encoded_space_dim):
        super().__init__()

        # 卷积部分
        self.encoder_cnn = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1),  # [batch, 1, 28, 28] -> [batch, 8, 14, 14]
            nn.ReLU(True),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),  # [batch, 8, 14, 14] -> [batch, 16, 7, 7]
            nn.BatchNorm2d(16),  # 16 通道数
            nn.ReLU(True),
            nn.Conv2d(16, 32, 3, stride=2, padding=0),  # [batch, 16, 7, 7] -> [batch, 32, 3, 3]
            nn.ReLU(True)
        )

        # 展平层：将多维特征图转换为一维向量，以便输入全连接层
        # [batch, 32, 3, 3] -> [batch, 32*3*3=288]
        self.flatten = nn.Flatten(start_dim=1)

        # 线性部分
        self.encoder_lin = nn.Sequential(
            nn.Linear(3 * 3 * 32, 128),  # [batch, 288] -> [batch, 128]
            nn.ReLU(True),
            nn.Linear(128, encoded_space_dim)  # [batch, 128] -> [batch, encoded_space_dim]
        )

    def forward(self, x):
        x = self.encoder_cnn(x)
        x = self.flatten(x)
        x = self.encoder_lin(x)
        return x


# 定义解码器模型
class Decoder(nn.Module):
    def __init__(self, encoded_space_dim):
        super().__init__()
        self.decoder_lin = nn.Sequential(
            nn.Linear(encoded_space_dim, 128),  # [batch, encoded_space_dim] -> [batch, 128]
            nn.ReLU(True),
            nn.Linear(128, 3 * 3 * 32),  # [batch, 128] -> [batch, 288]
            nn.ReLU(True)
        )

        # 解展平层：将一维向量转换为多维特征图
        # [batch, 288] -> [batch, 32, 3, 3]
        self.unflatten = nn.Unflatten(dim=1, unflattened_size=(32, 3, 3))

        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 3, stride=2, output_padding=0),  # [batch, 32, 3, 3] -> [batch, 16, 7, 7]
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 8, 3, stride=2, padding=1, output_padding=1),
            # [batch, 16, 7, 7] -> [batch, 8, 14, 14]
            nn.BatchNorm2d(8),
            nn.ReLU(True),
            nn.ConvTranspose2d(8, 1, 3, stride=2, padding=1, output_padding=1)
            # [batch, 8, 14, 14] -> [batch, 1, 28, 28]
        )

    def forward(self, x):
        x = self.decoder_lin(x)
        x = self.unflatten(x)
        x = self.decoder_conv(x)
        x = torch.sigmoid(x)
        return x


# 定义自编码器模型
class ConvAutoencoder(nn.Module):
    def __init__(self, encoded_space_dim):
        super(ConvAutoencoder, self).__init__()
        self.encoder = Encoder(encoded_space_dim)
        self.decoder = Decoder(encoded_space_dim)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# 定义图像展示函数
def plot_ae_outputs(encoder, decoder, test_dataset, device, n=5):
    plt.figure(figsize=(10, 4.5))
    for i in range(n):
        ax = plt.subplot(2, n, i + 1)
        img = test_dataset[i][0].unsqueeze(0).to(device)
        encoder.eval()
        decoder.eval()
        with torch.no_grad():
            rec_img = decoder(encoder(img))
        plt.imshow(img.cpu().squeeze().numpy(), cmap='gist_gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n // 2:
            ax.set_title('Original images')
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(rec_img.cpu().squeeze().numpy(), cmap='gist_gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == n // 2:
            ax.set_title('Reconstructed images')
    return plt


def main():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 定义超参数
    batch_size = 512
    learning_rate = 1e-3
    num_epochs = 20
    encoded_space_dim = 10  # 编码器输出维度

    # 创建结果和日志目录
    result_dir = r'C:\Users\24174\Desktop\GAN\Autoencoder\result'
    checkpoint_dir = r'C:\Users\24174\Desktop\GAN\Autoencoder\checkpoints'
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 设置日志
    log_file = os.path.join(result_dir, f'training_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger()

    # 数据预处理
    # 输入图片 [1,28,28]
    # transforms.ToTensor() 将像素值从[0, 255]缩放到[0, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        # transforms.Normalize((0.1307,), (0.3081,))   #  自编码器可以不进行归一化 如果进行归一化,后面的结果记得做反归一化
    ])

    # 加载MNIST数据集
    train_dataset = torchvision.datasets.MNIST(
        root=r'C:\Users\24174\Desktop\GAN\dataset', train=True, transform=transform, download=False
    )
    test_dataset = torchvision.datasets.MNIST(
        root=r'C:\Users\24174\Desktop\GAN\dataset', train=False, transform=transform, download=False
    )

    # 统计数据集大小
    logger.info(f"Training set size: {len(train_dataset)} images")
    logger.info(f"Test set size: {len(test_dataset)} images")

    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset, batch_size=batch_size, shuffle=False
    )

    # 初始化模型
    model = ConvAutoencoder(encoded_space_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 训练模型
    train_losses = []
    test_losses = []
    best_test_loss = float('inf')
    best_epoch = 0

    logger.info("Training autoencoder...")
    logger.info(f"Batch size: {batch_size}, Learning rate: {learning_rate}, Epochs: {num_epochs}")
    logger.info(f"Encoded space dimension: {encoded_space_dim}")

    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        for data in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
            img, _ = data
            img = img.to(device)

            # 前向传播
            output = model(img)
            loss = criterion(output, img)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * img.size(0)

        # 计算平均训练损失
        train_loss = train_loss / len(train_loader.dataset)
        train_losses.append(train_loss)

        # 测试阶段
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for data in test_loader:
                img, _ = data
                img = img.to(device)
                output = model(img)
                loss = criterion(output, img)
                test_loss += loss.item() * img.size(0)

        # 计算平均测试损失
        test_loss = test_loss / len(test_loader.dataset)
        test_losses.append(test_loss)

        logger.info(f"Epoch [{epoch + 1}/{num_epochs}], Train Loss: {train_loss:.6f}, Test Loss: {test_loss:.6f}")

        # 保存测试集上最好的模型
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_epoch = epoch + 1
            best_model_path = os.path.join(checkpoint_dir, 'mnist_autoencoder_best.pth')
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"New best model saved with test loss: {test_loss:.6f}")

    # 最佳模型
    logger.info(f"Best model was at epoch {best_epoch} with test loss: {best_test_loss:.6f}")

    # 加载最佳模型
    model.load_state_dict(torch.load(best_model_path))
    logger.info(f"Loaded best model from epoch {best_epoch}")

    # 绘制训练过程
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.title('Autoencoder Training')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    plot_path = os.path.join(result_dir, 'autoencoder_training.png')
    plt.savefig(plot_path)
    logger.info(f"Training plot saved as '{plot_path}'")
    plt.show()

    # 使用图像展示函数
    plt_obj = plot_ae_outputs(model.encoder, model.decoder, test_dataset, device, n=10)
    examples_path = os.path.join(result_dir, 'examples.png')
    plt_obj.savefig(examples_path)
    logger.info(f"Examples plot saved as '{examples_path}'")
    plt_obj.show()

    # 计算最终的重构误差
    final_train_loss = train_losses[-1]
    logger.info(f"Final Training Loss: {final_train_loss:.6f}")
    logger.info(f"Final Test Loss: {test_losses[-1]:.6f}")
    logger.info(f"Best Test Loss: {best_test_loss:.6f}")

    # 检查是否达到目标
    if final_train_loss < 0.02:
        logger.info("Autoencoder trained successfully with reconstruction error < 0.02")
    else:
        logger.info("Autoencoder did not reach the target, may need further training or architecture adjustment")


if __name__ == "__main__":
    main()