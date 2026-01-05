"""
MNIST CNN模型
论文Section VI.A: 两层CNN,包含批归一化和ReLU激活
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTCNN(nn.Module):
    """
    MNIST两层CNN模型

    论文描述:
    - 第一层: 32个3×3卷积核 + BatchNorm + ReLU
    - 第二层: 64个3×3卷积核 + BatchNorm + ReLU
    - 任务特定头部: 128单元全连接层 + 10分类输出层
    """

    def __init__(self, num_classes: int = 10):
        """
        Args:
            num_classes: 分类类别数 (MNIST为10)
        """
        super(MNISTCNN, self).__init__()

        self.num_classes = num_classes

        # 共享卷积层
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)

        # 任务特定分类头
        # 输入尺寸: 28x28 -> 14x14 -> 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, 1, 28, 28)

        Returns:
            logits: 输出logits (batch_size, num_classes)
        """
        # 第一层卷积
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)  # 28x28 -> 14x14

        # 第二层卷积
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)  # 14x14 -> 7x7

        # 展平
        x = x.view(x.size(0), -1)  # (batch, 64*7*7)

        # 全连接层
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

    def get_parameters(self):
        """获取模型参数(用于聚合)"""
        return {name: param.data.clone() for name, param in self.named_parameters()}

    def set_parameters(self, parameters):
        """设置模型参数(从服务器接收)"""
        for name, param in self.named_parameters():
            if name in parameters:
                param.data = parameters[name].clone()


class MNISTMultiTaskCNN(nn.Module):
    """
    多任务MNIST CNN模型
    每个任务(数字)有独立的分类头,共享特征提取器
    """

    def __init__(self, num_tasks: int = 10, num_classes: int = 10):
        """
        Args:
            num_tasks: 任务数量 (MNIST为10个数字)
            num_classes: 每个任务的分类类别数
        """
        super(MNISTMultiTaskCNN, self).__init__()

        self.num_tasks = num_tasks
        self.num_classes = num_classes

        # 共享卷积层
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)

        # 为每个任务创建独立的分类头
        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(64 * 7 * 7, 128),
                nn.ReLU(),
                nn.Dropout(0.25),
                nn.Linear(128, num_classes)
            )
            for _ in range(num_tasks)
        ])

    def forward(self, x, task_id: int = None):
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, 1, 28, 28)
            task_id: 任务ID (0-9)

        Returns:
            logits: 输出logits (batch_size, num_classes)
        """
        # 共享特征提取
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 任务特定分类
        if task_id is not None:
            x = self.task_heads[task_id](x)
        else:
            # 如果没有指定任务,使用第一个头(用于单任务场景)
            x = self.task_heads[0](x)

        return x

    def get_task_parameters(self, task_id: int):
        """获取指定任务的参数"""
        params = {}

        # 共享层参数
        for name, param in self.named_parameters():
            if 'task_heads' not in name:
                params[f'shared.{name}'] = param.data.clone()

        # 任务特定参数
        for name, param in self.task_heads[task_id].named_parameters():
            params[f'head.{name}'] = param.data.clone()

        return params

    def set_task_parameters(self, task_id: int, parameters):
        """设置指定任务的参数"""
        # 设置共享层参数
        for name, param in self.named_parameters():
            if 'task_heads' not in name:
                key = f'shared.{name}'
                if key in parameters:
                    param.data = parameters[key].clone()

        # 设置任务特定参数
        for name, param in self.task_heads[task_id].named_parameters():
            key = f'head.{name}'
            if key in parameters:
                param.data = parameters[key].clone()


def create_mnist_model(model_type: str = 'single', **kwargs):
    """
    创建MNIST模型的工厂函数

    Args:
        model_type: 模型类型 ('single' or 'multitask')
        **kwargs: 模型参数

    Returns:
        model: PyTorch模型
    """
    if model_type == 'single':
        return MNISTCNN(**kwargs)
    elif model_type == 'multitask':
        return MNISTMultiTaskCNN(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


class MNISTBoneCNN(nn.Module):
    """
    FedBone兼容的MNIST CNN模型

    结构:
    - base: 特征提取器 (conv层)
    - classifier: 分类头 (fc层)
    """

    def __init__(self, num_classes: int = 10):
        super(MNISTBoneCNN, self).__init__()

        self.num_classes = num_classes

        # Bone (特征提取器)
        self.base = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Head (分类器)
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.base(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    # 测试模型
    print("=== Testing MNIST CNN ===")

    model = MNISTCNN(num_classes=10)
    print(model)

    # 计算参数量
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {num_params:,}")

    # 测试前向传播
    batch_size = 16
    x = torch.randn(batch_size, 1, 28, 28)
    logits = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {logits.shape}")

    # 测试参数操作
    params = model.get_parameters()
    print(f"\nNumber of parameter tensors: {len(params)}")
    print(f"Parameter names: {list(params.keys())[:5]}...")

    # 测试多任务模型
    print("\n=== Testing MNIST MultiTask CNN ===")

    multi_model = MNISTMultiTaskCNN(num_tasks=10, num_classes=10)
    print(multi_model)

    num_params = sum(p.numel() for p in multi_model.parameters())
    print(f"\nTotal parameters: {num_params:,}")

    # 测试不同任务
    for task_id in range(3):
        logits = multi_model(x, task_id=task_id)
        print(f"Task {task_id} output shape: {logits.shape}")

    print("\n✓ All tests passed!")
