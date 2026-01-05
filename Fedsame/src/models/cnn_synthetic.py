"""
Simple CNN Model for Synthetic Dataset
根据论文Section VI.A实现用于合成数据的简单CNN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    简单CNN模型用于合成数据集

    论文描述(Section VI.A):
    - 两个共享卷积层 (16和32个3×3卷积核)
    - 任务特定的全连接头部 (64单元层 + 输出层)
    """

    def __init__(self, input_dim: int = 3, num_classes: int = 2, hidden_dim: int = 64):
        """
        Args:
            input_dim: 输入特征维度 (论文中为3)
            num_classes: 分类类别数 (二分类为2)
            hidden_dim: 隐藏层维度
        """
        super(SimpleCNN, self).__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes

        # 共享特征提取器
        # 由于输入是3维向量,我们使用全连接层而不是卷积层
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )

        # 任务特定的分类头
        self.task_head = nn.Sequential(
            nn.Linear(64, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, input_dim)

        Returns:
            logits: 输出logits (batch_size, num_classes)
        """
        # 共享特征提取
        features = self.shared_layers(x)

        # 任务特定分类
        logits = self.task_head(features)

        return logits

    def get_parameters(self):
        """获取模型参数(用于聚合)"""
        return {name: param.data.clone() for name, param in self.named_parameters()}

    def set_parameters(self, parameters):
        """设置模型参数(从服务器接收)"""
        for name, param in self.named_parameters():
            if name in parameters:
                param.data = parameters[name].clone()

    def get_gradients(self):
        """获取梯度"""
        grads = {}
        for name, param in self.named_parameters():
            if param.grad is not None:
                grads[name] = param.grad.data.clone()
        return grads


class MultiTaskCNN(nn.Module):
    """
    多任务CNN模型
    每个任务有独立的分类头,共享特征提取器
    """

    def __init__(self, input_dim: int = 3, num_tasks: int = 4, num_classes: int = 2):
        """
        Args:
            input_dim: 输入特征维度
            num_tasks: 任务数量
            num_classes: 每个任务的分类类别数
        """
        super(MultiTaskCNN, self).__init__()

        self.input_dim = input_dim
        self.num_tasks = num_tasks
        self.num_classes = num_classes

        # 共享特征提取器
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )

        # 为每个任务创建独立的分类头
        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, num_classes)
            )
            for _ in range(num_tasks)
        ])

    def forward(self, x, task_id):
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, input_dim)
            task_id: 任务ID (0 to num_tasks-1)

        Returns:
            logits: 输出logits (batch_size, num_classes)
        """
        # 共享特征提取
        features = self.shared_layers(x)

        # 任务特定分类
        logits = self.task_heads[task_id](features)

        return logits

    def get_task_parameters(self, task_id):
        """获取指定任务的参数"""
        params = {}

        # 共享层参数
        for name, param in self.shared_layers.named_parameters():
            params[f'shared.{name}'] = param.data.clone()

        # 任务特定参数
        for name, param in self.task_heads[task_id].named_parameters():
            params[f'head.{name}'] = param.data.clone()

        return params

    def set_task_parameters(self, task_id, parameters):
        """设置指定任务的参数"""
        # 设置共享层参数
        for name, param in self.shared_layers.named_parameters():
            key = f'shared.{name}'
            if key in parameters:
                param.data = parameters[key].clone()

        # 设置任务特定参数
        for name, param in self.task_heads[task_id].named_parameters():
            key = f'head.{name}'
            if key in parameters:
                param.data = parameters[key].clone()


def create_model(model_type: str = 'simple', **kwargs):
    """
    创建模型的工厂函数

    Args:
        model_type: 模型类型 ('simple' or 'multitask')
        **kwargs: 模型参数

    Returns:
        model: PyTorch模型
    """
    if model_type == 'simple':
        return SimpleCNN(**kwargs)
    elif model_type == 'multitask':
        return MultiTaskCNN(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # 测试模型
    print("=== Testing SimpleCNN ===")

    model = SimpleCNN(input_dim=3, num_classes=2)
    print(model)

    # 测试前向传播
    batch_size = 16
    x = torch.randn(batch_size, 3)
    logits = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {logits.shape}")

    # 测试参数获取和设置
    params = model.get_parameters()
    print(f"\nNumber of parameters: {len(params)}")
    print(f"Parameter names: {list(params.keys())}")

    # 测试多任务模型
    print("\n=== Testing MultiTaskCNN ===")

    multi_model = MultiTaskCNN(input_dim=3, num_tasks=4, num_classes=2)
    print(multi_model)

    # 测试不同任务
    for task_id in range(4):
        logits = multi_model(x, task_id)
        print(f"Task {task_id} output shape: {logits.shape}")
