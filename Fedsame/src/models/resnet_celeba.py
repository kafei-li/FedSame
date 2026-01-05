"""
CelebA ResNet-18模型
论文Section VI.A: 使用预训练ResNet-18作为骨干网络,冻结前16层
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict


class CelebAResNet(nn.Module):
    """
    CelebA多任务ResNet模型

    论文描述:
    - 预训练ResNet-18骨干网络
    - 冻结前16层权重
    - 为40个任务各配备独立的分类头(512单元层 + Sigmoid输出)
    """

    def __init__(self, num_tasks: int = 40, freeze_layers: int = 16, pretrained: bool = True):
        """
        Args:
            num_tasks: 任务数量 (CelebA为40个属性)
            freeze_layers: 冻结的层数
            pretrained: 是否使用预训练权重
        """
        super(CelebAResNet, self).__init__()

        self.num_tasks = num_tasks
        self.freeze_layers = freeze_layers

        # 加载预训练的ResNet-18
        resnet = models.resnet18(pretrained=pretrained)

        # 移除最后的全连接层,保留特征提取部分
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # 冻结前N层
        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)

        # 为每个任务创建独立的分类头
        # ResNet-18的最后特征维度是512
        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, 1),  # 二元分类
                nn.Sigmoid()
            )
            for _ in range(num_tasks)
        ])

    def _freeze_layers(self, num_layers: int):
        """冻结ResNet的前N层"""
        layers = list(self.backbone.children())
        for i, layer in enumerate(layers[:num_layers]):
            for param in layer.parameters():
                param.requires_grad = False

    def forward(self, x, task_ids=None):
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, 3, 224, 224)
            task_ids: 任务ID列表或单个任务ID

        Returns:
            outputs: 如果task_ids是列表,返回字典 {task_id: logits}
                    如果task_ids是单个ID,返回该任务的logits
                    如果task_ids为None,返回所有任务的输出字典
        """
        # 共享骨干网络特征提取
        features = self.backbone(x)
        features = features.view(features.size(0), -1)  # (batch, 512)

        # 任务特定分类
        if task_ids is None:
            # 返回所有任务的输出
            outputs = {}
            for task_id in range(self.num_tasks):
                outputs[task_id] = self.task_heads[task_id](features)
            return outputs

        elif isinstance(task_ids, list):
            # 返回指定任务列表的输出
            outputs = {}
            for task_id in task_ids:
                outputs[task_id] = self.task_heads[task_id](features)
            return outputs

        else:
            # 返回单个任务的输出
            return self.task_heads[task_ids](features)

    def get_task_parameters(self, task_id: int) -> Dict[str, torch.Tensor]:
        """获取指定任务的参数"""
        params = {}

        # 骨干网络参数(共享)
        for name, param in self.backbone.named_parameters():
            params[f'backbone.{name}'] = param.data.clone()

        # 任务特定参数
        for name, param in self.task_heads[task_id].named_parameters():
            params[f'head.{name}'] = param.data.clone()

        return params

    def set_task_parameters(self, task_id: int, parameters: Dict[str, torch.Tensor]):
        """设置指定任务的参数"""
        # 设置骨干网络参数
        for name, param in self.backbone.named_parameters():
            key = f'backbone.{name}'
            if key in parameters:
                param.data = parameters[key].clone()

        # 设置任务特定参数
        for name, param in self.task_heads[task_id].named_parameters():
            key = f'head.{name}'
            if key in parameters:
                param.data = parameters[key].clone()

    def get_parameters(self) -> Dict[str, torch.Tensor]:
        """获取所有模型参数"""
        return {name: param.data.clone() for name, param in self.named_parameters()}

    def set_parameters(self, parameters: Dict[str, torch.Tensor]):
        """设置所有模型参数"""
        for name, param in self.named_parameters():
            if name in parameters:
                param.data = parameters[name].clone()


def create_celeba_model(num_tasks: int = 40, freeze_layers: int = 16, pretrained: bool = True):
    """
    创建CelebA模型的工厂函数

    Args:
        num_tasks: 任务数量
        freeze_layers: 冻结的层数
        pretrained: 是否使用预训练权重

    Returns:
        model: PyTorch模型
    """
    return CelebAResNet(
        num_tasks=num_tasks,
        freeze_layers=freeze_layers,
        pretrained=pretrained
    )


if __name__ == "__main__":
    # 测试模型
    print("=== Testing CelebA ResNet ===")

    model = CelebAResNet(num_tasks=40, freeze_layers=16, pretrained=False)
    print(model)

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {frozen_params:,}")

    # 测试前向传播
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224)

    # 测试单个任务
    print(f"\n=== Test single task ===")
    output = model(x, task_ids=0)
    print(f"Input shape: {x.shape}")
    print(f"Task 0 output shape: {output.shape}")

    # 测试多个任务
    print(f"\n=== Test multiple tasks ===")
    outputs = model(x, task_ids=[0, 1, 2])
    for task_id, output in outputs.items():
        print(f"Task {task_id} output shape: {output.shape}")

    # 测试所有任务
    print(f"\n=== Test all tasks ===")
    all_outputs = model(x)
    print(f"Number of tasks: {len(all_outputs)}")
    print(f"First task output shape: {all_outputs[0].shape}")

    # 测试参数操作
    print(f"\n=== Test parameter operations ===")
    params = model.get_task_parameters(0)
    print(f"Number of parameter tensors for task 0: {len(params)}")
    print(f"Parameter names (first 5): {list(params.keys())[:5]}")

    print("\n✓ All tests passed!")
