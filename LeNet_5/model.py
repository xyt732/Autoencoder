import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.gaussian_process.kernels import RBF

'''
    LeNet5
    激活函数选择:
        原论文使用的是 tanh激活函数(非线性) 而现代实现一般使用relu(线性)
        因为 FGSM论文的目的是 训练非线性模型 所以,这里使用tanh激活函数
    池化选择:
        原始论文使用 平均池化
'''
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        # 输入通道为1
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5)

        self.pool1 = nn.AvgPool2d(2, 2)

        self.conv2 = nn.Conv2d(6, 16, 5)

        self.pool2 = nn.AvgPool2d(2, 2)

        # 计算全连接层的输入尺寸
        # 对于MNIST (1,28,28):
        # conv1: (1,28,28) -> (6,24,24)
        # pool1: (6,24,24) -> (6,12,12)
        # conv2: (6,12,12) -> (16,8,8)
        # pool2: (16,8,8) -> (16,4,4)
        self.fc1 = nn.Linear(16*4*4, 120)  # 16*4*4
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = F.tanh(self.conv1(x))     # 输入(1,28,28) -> 输出(6,24,24)
        x = self.pool1(x)             # 输出(6,12,12)
        x = F.tanh(self.conv2(x))     # 输出(16,8,8)
        x = self.pool2(x)             # 输出(16,4,4)
        x = x.view(-1, 16*4*4)        # 修改为16*4*4
        x = F.tanh(self.fc1(x))       # 输出120
        x = F.tanh(self.fc2(x))       # 输出84
        x = self.fc3(x)               # 输出10
        return x

if __name__ == '__main__':
    net = LeNet5()

    x = torch.randn(1, 1, 28, 28)
    output = net(x)

    print(output.shape)