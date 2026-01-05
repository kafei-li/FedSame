"""
Federated Learning Client
实现客户端的本地训练逻辑
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional
import copy


class Client:
    """
    联邦学习客户端

    负责:
    1. 接收全局模型
    2. 在本地数据上训练
    3. 上传模型更新
    """

    def __init__(
        self,
        client_id: int,
        task_id: int,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        device: str = 'cpu'
    ):
        """
        Args:
            client_id: 客户端ID
            task_id: 任务ID
            model: 本地模型
            train_loader: 训练数据加载器
            test_loader: 测试数据加载器(可选)
            device: 计算设备
        """
        self.client_id = client_id
        self.task_id = task_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device

        # 用于存储梯度信息
        self.gradient_magnitude = 0.0
        self.last_gradients = {}  # 存储最后一次训练的梯度

    def receive_model(self, global_parameters: Dict[str, torch.Tensor]):
        """
        接收全局模型参数

        Args:
            global_parameters: 全局模型参数字典
        """
        for name, param in self.model.named_parameters():
            if name in global_parameters:
                param.data = global_parameters[name].clone().to(self.device)

    def local_train(
        self,
        num_epochs: int,
        learning_rate: float,
        optimizer_type: str = 'sgd'
    ) -> Dict[str, torch.Tensor]:
        """
        本地训练

        Args:
            num_epochs: 本地训练轮数
            learning_rate: 学习率
            optimizer_type: 优化器类型

        Returns:
            updated_parameters: 更新后的模型参数
        """
        self.model.train()

        # 创建优化器
        if optimizer_type == 'sgd':
            optimizer = optim.SGD(self.model.parameters(), lr=learning_rate)
        elif optimizer_type == 'adam':
            optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")

        criterion = nn.CrossEntropyLoss()

        # 本地训练
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data = data.to(self.device)

                # 处理不同类型的标签
                if isinstance(target, dict):
                    # CelebA多任务场景：target是字典 {task_id: labels}
                    target = {k: v.to(self.device) for k, v in target.items()}
                else:
                    # MNIST单任务场景：target是张量
                    target = target.to(self.device)

                optimizer.zero_grad()

                # 前向传播和计算损失
                if isinstance(target, dict):
                    # 多任务：只计算当前客户端负责的任务的损失
                    task_ids = getattr(self, 'task_ids', [self.task_id])
                    output = self.model(data, task_ids=task_ids)

                    loss = 0
                    for task_id in task_ids:
                        if task_id in target:
                            task_output = output[task_id] if isinstance(output, dict) else output
                            task_target = target[task_id].float().view(-1, 1)
                            # CelebA是二元分类，使用BCELoss
                            loss += nn.BCELoss()(task_output, task_target)
                    loss = loss / len(task_ids) if len(task_ids) > 0 else loss
                else:
                    # 单任务：使用交叉熵损失
                    output = self.model(data)
                    loss = criterion(output, target)

                loss.backward()

                # 在最后一个epoch的最后一个batch保存梯度
                if epoch == num_epochs - 1 and batch_idx == len(self.train_loader) - 1:
                    self._save_gradients()

                optimizer.step()

                epoch_loss += loss.item()

        # 计算梯度幅度(用于服务器端的加权聚合)
        self.gradient_magnitude = self._compute_gradient_magnitude()

        # 返回更新后的参数
        updated_parameters = {}
        for name, param in self.model.named_parameters():
            updated_parameters[name] = param.data.clone()

        return updated_parameters

    def _save_gradients(self):
        """保存当前的梯度（只保存backbone/共享层，排除task-specific heads）"""
        self.last_gradients = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                # 只保存共享层的梯度，排除task_heads等任务特定层
                if 'task_heads' not in name and 'task_head' not in name:
                    self.last_gradients[name] = param.grad.data.clone()

        # Debug: 首次打印梯度keys
        if not hasattr(self, '_grad_keys_printed'):
            print(f"[Client {self.client_id}] Saved {len(self.last_gradients)} gradient keys")
            if len(self.last_gradients) > 0:
                print(f"  Sample keys: {list(self.last_gradients.keys())[:3]}")
            else:
                # 打印所有参数看看为什么没有梯度
                all_params = list(self.model.named_parameters())[:5]
                print(f"  All params (first 5): {[(n, p.grad is not None) for n, p in all_params]}")
            self._grad_keys_printed = True

    def get_gradients(self) -> Dict[str, torch.Tensor]:
        """获取最后一次训练的梯度"""
        return self.last_gradients

    def _compute_gradient_magnitude(self) -> float:
        """
        计算梯度的L2范数

        Returns:
            gradient_magnitude: 梯度幅度
        """
        total_norm = 0.0
        for param in self.model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        return total_norm

    def evaluate(self) -> Dict[str, float]:
        """
        在测试集上评估模型

        Returns:
            metrics: 评估指标字典
        """
        if self.test_loader is None:
            return {'accuracy': 0.0, 'loss': 0.0, 'correct': 0, 'total': 0}

        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in self.test_loader:
                data = data.to(self.device)

                # 处理不同类型的标签
                if isinstance(target, dict):
                    # CelebA多任务场景
                    target = {k: v.to(self.device) for k, v in target.items()}
                else:
                    # MNIST单任务场景
                    target = target.to(self.device)

                # 前向传播和计算损失
                if isinstance(target, dict):
                    # 多任务评估
                    task_ids = getattr(self, 'task_ids', [self.task_id])
                    output = self.model(data, task_ids=task_ids)
                    batch_loss = 0
                    batch_correct = 0
                    batch_total = 0

                    for task_id in task_ids:
                        if task_id in target:
                            task_output = output[task_id] if isinstance(output, dict) else output
                            task_target = target[task_id].float().view(-1, 1)

                            # 二元分类损失
                            task_loss = nn.BCELoss()(task_output, task_target)
                            batch_loss += task_loss.item()

                            # 准确率：>0.5为正例
                            task_pred = (task_output > 0.5).float()
                            batch_correct += task_pred.eq(task_target).sum().item()
                            batch_total += task_target.size(0)

                    total_loss += batch_loss / len(task_ids) if len(task_ids) > 0 else 0
                    correct += batch_correct
                    total += batch_total
                else:
                    # 单任务评估
                    output = self.model(data)
                    criterion = nn.CrossEntropyLoss()
                    loss = criterion(output, target)
                    total_loss += loss.item()

                    pred = output.argmax(dim=1)
                    correct += pred.eq(target).sum().item()
                    total += target.size(0)

        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / len(self.test_loader) if len(self.test_loader) > 0 else 0.0

        return {
            'accuracy': accuracy,
            'loss': avg_loss,
            'correct': correct,
            'total': total
        }

    def evaluate_quick(self, num_samples: int = 100) -> Dict[str, float]:
        """
        快速评估：只使用部分测试样本

        Args:
            num_samples: 使用的测试样本数量

        Returns:
            metrics: 评估指标字典
        """
        if self.test_loader is None:
            return {'accuracy': 0.0, 'loss': 0.0, 'correct': 0, 'total': 0}

        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0
        samples_processed = 0

        with torch.no_grad():
            for data, target in self.test_loader:
                # 检查是否已经处理够了样本
                if samples_processed >= num_samples:
                    break

                data = data.to(self.device)

                # 处理不同类型的标签
                if isinstance(target, dict):
                    # CelebA多任务场景
                    target = {k: v.to(self.device) for k, v in target.items()}
                else:
                    # MNIST单任务场景
                    target = target.to(self.device)

                # 前向传播和计算损失
                if isinstance(target, dict):
                    # 多任务评估
                    task_ids = getattr(self, 'task_ids', [self.task_id])
                    output = self.model(data, task_ids=task_ids)
                    batch_loss = 0
                    batch_correct = 0
                    batch_total = 0

                    for task_id in task_ids:
                        if task_id in target:
                            task_output = output[task_id] if isinstance(output, dict) else output
                            task_target = target[task_id].float().view(-1, 1)

                            # 二元分类损失
                            task_loss = nn.BCELoss()(task_output, task_target)
                            batch_loss += task_loss.item()

                            # 准确率：>0.5为正例
                            task_pred = (task_output > 0.5).float()
                            batch_correct += task_pred.eq(task_target).sum().item()
                            batch_total += task_target.size(0)

                    total_loss += batch_loss / len(task_ids) if len(task_ids) > 0 else 0
                    correct += batch_correct
                    total += batch_total
                else:
                    # 单任务评估
                    output = self.model(data)
                    criterion = nn.CrossEntropyLoss()
                    loss = criterion(output, target)
                    total_loss += loss.item()

                    pred = output.argmax(dim=1)
                    correct += pred.eq(target).sum().item()
                    total += target.size(0)

                samples_processed += data.size(0)

        accuracy = correct / total if total > 0 else 0.0
        num_batches = min(len(self.test_loader), (num_samples + self.test_loader.batch_size - 1) // self.test_loader.batch_size)
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        return {
            'accuracy': accuracy,
            'loss': avg_loss,
            'correct': correct,
            'total': total
        }

    def get_model_parameters(self) -> Dict[str, torch.Tensor]:
        """
        获取模型参数

        Returns:
            parameters: 模型参数字典
        """
        parameters = {}
        for name, param in self.model.named_parameters():
            parameters[name] = param.data.clone()
        return parameters

    def get_num_samples(self) -> int:
        """
        获取训练样本数量

        Returns:
            num_samples: 样本数量
        """
        return len(self.train_loader.dataset)


class ClientManager:
    """
    客户端管理器

    负责管理所有客户端
    """

    def __init__(self):
        self.clients = {}

    def add_client(self, client: Client):
        """添加客户端"""
        self.clients[client.client_id] = client

    def get_client(self, client_id: int) -> Optional[Client]:
        """获取指定客户端"""
        return self.clients.get(client_id)

    def get_clients_by_task(self, task_id: int) -> list:
        """获取执行指定任务的所有客户端"""
        return [
            client for client in self.clients.values()
            if client.task_id == task_id
        ]

    def get_all_clients(self) -> list:
        """获取所有客户端"""
        return list(self.clients.values())

    def get_num_clients(self) -> int:
        """获取客户端总数"""
        return len(self.clients)


if __name__ == "__main__":
    # 测试客户端
    print("=== Testing Client ===")

    from src.models.cnn_synthetic import SimpleCNN
    from src.data.synthetic_generator import SyntheticDataset
    import numpy as np

    # 创建模型
    model = SimpleCNN(input_dim=3, num_classes=2)

    # 创建数据
    X_train = np.random.randn(100, 3)
    y_train = np.random.randint(0, 2, 100)
    train_dataset = SyntheticDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    X_test = np.random.randn(50, 3)
    y_test = np.random.randint(0, 2, 50)
    test_dataset = SyntheticDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 创建客户端
    client = Client(
        client_id=0,
        task_id=0,
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device='cpu'
    )

    print(f"Client ID: {client.client_id}")
    print(f"Task ID: {client.task_id}")
    print(f"Num samples: {client.get_num_samples()}")

    # 本地训练
    print("\n=== Local Training ===")
    updated_params = client.local_train(num_epochs=2, learning_rate=0.01)
    print(f"Updated parameters: {len(updated_params)} tensors")
    print(f"Gradient magnitude: {client.gradient_magnitude:.4f}")

    # 评估
    print("\n=== Evaluation ===")
    metrics = client.evaluate()
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Loss: {metrics['loss']:.4f}")

    # 测试客户端管理器
    print("\n=== Testing ClientManager ===")
    manager = ClientManager()
    manager.add_client(client)
    print(f"Total clients: {manager.get_num_clients()}")
    print(f"Clients for task 0: {len(manager.get_clients_by_task(0))}")
