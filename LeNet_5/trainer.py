import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import logging
import os
import time
from datetime import datetime
from model import LeNet5
import argparse
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore")


# 设置日志
def setup_logging(log_save_path):
    """设置日志配置"""
    # 创建日志目录如果不存在
    if not os.path.exists(log_save_path):
        os.makedirs(log_save_path)

    # 生成带时间戳的日志文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f'{log_save_path}/training_{timestamp}.log'

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


# 加载和预处理数据
def load_data(batch_size=128, dataset_path=r'C:\Users\24174\Desktop\GAN\dataset'):
    """加载MNIST数据集"""
    logger.info(f"Loading MNIST dataset with batch size: {batch_size}...")

    # 数据转换
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 加载训练集
    train_dataset = datasets.MNIST(
        root=dataset_path,
        train=True,
        download=False,
        transform=transform
    )

    # 加载测试集
    test_dataset = datasets.MNIST(
        root=dataset_path,
        train=False,
        download=False,
        transform=transform
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")

    return train_loader, test_loader


# 训练函数
def train(model, device, train_loader, optimizer, criterion, epoch):
    """训练一个epoch"""
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    # 使用tqdm创建进度条
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{total_epochs}', unit='batch')

    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)

        # 清零梯度
        optimizer.zero_grad()

        # 前向传播
        output = model(data)

        # 计算损失
        loss = criterion(output, target)

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        # 统计信息
        train_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        # 更新进度条描述
        pbar.set_postfix({
            'Loss': f'{loss.item():.6f}',
            'Acc': f'{100. * correct / total:.2f}%'
        })

    # 计算平均损失和准确率
    avg_loss = train_loss / len(train_loader)
    accuracy = 100. * correct / total

    logger.info(f'Epoch: {epoch} Training - Average loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')

    return avg_loss, accuracy


# 测试函数
def test(model, device, test_loader, criterion):
    """测试模型"""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    # 使用tqdm创建进度条
    pbar = tqdm(test_loader, desc='Testing', unit='batch')

    with torch.no_grad():
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            output = model(data)

            # 计算损失
            test_loss += criterion(output, target).item()

            # 统计准确率
            _, predicted = output.max(1)  # 取最大值
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            # 更新进度条描述
            pbar.set_postfix({
                'Acc': f'{100. * correct / total:.2f}%'
            })

    # 计算平均损失和准确率
    avg_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / total

    logger.info(f'Test - Average loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')

    return avg_loss, accuracy


# 主训练函数
def main(total_epochs=50, start_test_epoch=10, batch_size=128,
         model_save_path='models', log_save_path='logs', dataset_path=r'C:\Users\24174\Desktop\GAN\dataset'):
    """主训练函数

    Args:
        total_epochs: 总训练轮数
        start_test_epoch: 开始测试的epoch
        batch_size: 批处理大小
        model_save_path: 模型保存路径
        log_save_path: 日志保存路径
        dataset_path: 数据集路径
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # 加载数据
    train_loader, test_loader = load_data(batch_size=batch_size, dataset_path=dataset_path)

    # 创建模型
    model = LeNet5().to(device)
    logger.info("Model created:")
    logger.info(str(model))

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()    # 包含 softmax
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 创建模型保存目录
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path)

    # 初始化最佳准确率
    best_acc = 0
    best_epoch = 0

    # 训练循环
    for epoch in range(1, total_epochs + 1):
        # 训练
        train_loss, train_acc = train(model, device, train_loader, optimizer, criterion, epoch)

        # 从指定epoch开始测试
        if epoch >= start_test_epoch:
            # 测试
            test_loss, test_acc = test(model, device, test_loader, criterion)

            # 保存最佳模型
            if test_acc > best_acc:
                best_acc = test_acc
                best_epoch = epoch
                best_model_path = os.path.join(model_save_path, 'lenet5_best.pth')
                torch.save(model.state_dict(), best_model_path)
                logger.info(f"Epoch {epoch}: New best model saved with test accuracy: {test_acc:.2f}%")
        else:
            logger.info(f"Epoch {epoch}: Skipping test (start test epoch: {start_test_epoch})")

    # 加载并评估最佳模型
    logger.info("Loading best model for final evaluation...")
    best_model = LeNet5().to(device)
    best_model_path = os.path.join(model_save_path, 'lenet5_best.pth')
    best_model.load_state_dict(torch.load(best_model_path))

    # 最终评估
    final_loss, final_acc = test(best_model, device, test_loader, criterion)
    logger.info(f"Best model from epoch {best_epoch} - Test accuracy: {final_acc:.2f}%")


    return best_model, final_acc


if __name__ == "__main__":
    # 添加命令行参数解析
    parser = argparse.ArgumentParser(description='Train LeNet-5 on MNIST')
    parser.add_argument('--total_epochs', type=int, default=20, help='Total number of training epochs')
    parser.add_argument('--start_test_epoch', type=int, default=10, help='Epoch to start testing')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size for training')
    parser.add_argument('--model_save_path', type=str, default=r'C:\Users\24174\Desktop\GAN\LeNet_5\checkpoints',
                        help='Path to save trained models')
    parser.add_argument('--log_save_path', type=str, default=r'C:\Users\24174\Desktop\GAN\LeNet_5\result',
                        help='Path to save training logs')
    parser.add_argument('--dataset_path', type=str, default=r'C:\Users\24174\Desktop\GAN\dataset',
                        help='Path to MNIST dataset')
    args = parser.parse_args()

    # 将total_epochs设为全局变量，以便在train函数中使用
    global total_epochs
    total_epochs = args.total_epochs

    # 设置日志
    logger = setup_logging(args.log_save_path)

    logger.info("Starting LeNet-5 training process...")
    logger.info(f"Model save path: {args.model_save_path}")
    logger.info(f"Log save path: {args.log_save_path}")
    logger.info(f"Dataset path: {args.dataset_path}")

    try:
        # 开始计时
        start_time = time.time()

        # 训练模型
        model, final_acc = main(
            total_epochs=args.total_epochs,
            start_test_epoch=args.start_test_epoch,
            batch_size=args.batch_size,
            model_save_path=args.model_save_path,
            log_save_path=args.log_save_path,
            dataset_path=args.dataset_path
        )

        # 计算总训练时间
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        logger.info(f"Final test accuracy: {final_acc:.2f}%")

    except Exception as e:
        logger.error(f"Training failed with error: {str(e)}")
        raise e