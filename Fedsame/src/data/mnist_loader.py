"""
MNIST数据加载器
实现Non-IID数据划分,模拟数据向特定数字类别倾斜
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from typing import Dict, List, Tuple
import os


class MNISTDataLoader:
    """
    MNIST数据加载器

    论文设置(Section VI.A):
    - 50个客户端
    - 每个客户端约1200个样本
    - Non-IID: 数据向特定数字类别倾斜
    """

    def __init__(
        self,
        data_dir: str = "data/MNIST",
        num_clients: int = 50,
        alpha_dirichlet: float = 0.1,
        seed: int = 42
    ):
        """
        Args:
            data_dir: MNIST数据目录
            num_clients: 客户端数量
            alpha_dirichlet: Dirichlet参数,控制Non-IID程度
            seed: 随机种子
        """
        self.data_dir = data_dir
        self.num_clients = num_clients
        self.alpha_dirichlet = alpha_dirichlet
        self.seed = seed

        np.random.seed(seed)
        torch.manual_seed(seed)

        # 加载MNIST数据
        self.train_dataset, self.test_dataset = self._load_mnist()

        # 划分数据给客户端
        self.client_train_indices = self._create_non_iid_split(
            self.train_dataset, num_clients, alpha_dirichlet
        )

        # 为每个客户端分配任务(每个客户端一个数字识别任务)
        self.client_task_mapping = self._assign_tasks_to_clients()

    def _load_mnist(self) -> Tuple[Dataset, Dataset]:
        """加载MNIST数据集"""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        train_dataset = datasets.MNIST(
            root=self.data_dir,
            train=True,
            download=False,
            transform=transform
        )

        test_dataset = datasets.MNIST(
            root=self.data_dir,
            train=False,
            download=False,
            transform=transform
        )

        return train_dataset, test_dataset

    def _create_non_iid_split(
        self,
        dataset: Dataset,
        num_clients: int,
        alpha: float
    ) -> Dict[int, List[int]]:
        """
        使用Dirichlet分布创建Non-IID数据划分

        Args:
            dataset: MNIST数据集
            num_clients: 客户端数量
            alpha: Dirichlet参数

        Returns:
            client_indices: {client_id: [sample_indices]}
        """
        # 按类别组织数据索引
        num_classes = 10
        class_indices = {i: [] for i in range(num_classes)}

        for idx, (_, label) in enumerate(dataset):
            class_indices[label].append(idx)

        # 使用Dirichlet分布为每个客户端分配数据
        client_indices = {i: [] for i in range(num_clients)}

        for class_id in range(num_classes):
            indices = class_indices[class_id]
            np.random.shuffle(indices)

            # 使用Dirichlet分布生成每个客户端的数据比例
            proportions = np.random.dirichlet([alpha] * num_clients)
            proportions = (np.cumsum(proportions) * len(indices)).astype(int)[:-1]

            # 根据比例划分数据
            splits = np.split(indices, proportions)

            for client_id, split in enumerate(splits):
                client_indices[client_id].extend(split)

        # 打乱每个客户端的数据
        for client_id in range(num_clients):
            np.random.shuffle(client_indices[client_id])

        return client_indices

    def _assign_tasks_to_clients(self) -> Dict[int, int]:
        """
        为客户端分配任务

        每个客户端的任务是识别数据分布最多的数字
        但所有客户端实际上都执行10分类任务
        """
        client_task_mapping = {}

        for client_id in range(self.num_clients):
            # 统计该客户端数据的标签分布
            indices = self.client_train_indices[client_id]
            labels = [self.train_dataset[idx][1] for idx in indices]
            label_counts = np.bincount(labels, minlength=10)

            # 任务ID为最多的标签
            task_id = np.argmax(label_counts)
            client_task_mapping[client_id] = int(task_id)

        return client_task_mapping

    def get_client_dataloader(
        self,
        client_id: int,
        batch_size: int = 32,
        train: bool = True
    ) -> DataLoader:
        """
        获取客户端的数据加载器

        Args:
            client_id: 客户端ID
            batch_size: 批大小
            train: 是否为训练集

        Returns:
            dataloader: PyTorch数据加载器
        """
        if train:
            indices = self.client_train_indices[client_id]
            dataset = Subset(self.train_dataset, indices)
            shuffle = True
        else:
            # 测试集:所有客户端使用完整的全局测试集
            # 这样可以公平评估每个客户端在所有类别上的泛化性能
            dataset = self.test_dataset
            shuffle = False

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=4,
            pin_memory=True
        )

        return dataloader

    def get_statistics(self) -> Dict:
        """获取数据集统计信息"""
        stats = {
            'num_clients': self.num_clients,
            'total_train_samples': len(self.train_dataset),
            'total_test_samples': len(self.test_dataset),
            'client_train_samples': {},
            'client_label_distribution': {}
        }

        for client_id in range(self.num_clients):
            indices = self.client_train_indices[client_id]
            stats['client_train_samples'][client_id] = len(indices)

            # 统计标签分布
            labels = [self.train_dataset[idx][1] for idx in indices]
            label_counts = np.bincount(labels, minlength=10)
            stats['client_label_distribution'][client_id] = label_counts.tolist()

        return stats

    def visualize_distribution(self, save_path: str = None):
        """可视化客户端数据分布"""
        import matplotlib.pyplot as plt
        import seaborn as sns

        # 收集所有客户端的标签分布
        distributions = np.zeros((self.num_clients, 10))

        for client_id in range(self.num_clients):
            indices = self.client_train_indices[client_id]
            labels = [self.train_dataset[idx][1] for idx in indices]
            label_counts = np.bincount(labels, minlength=10)
            distributions[client_id] = label_counts

        # 归一化
        distributions = distributions / (distributions.sum(axis=1, keepdims=True) + 1e-8)

        # 绘制热力图
        plt.figure(figsize=(12, 8))
        sns.heatmap(
            distributions,
            cmap='YlOrRd',
            xticklabels=range(10),
            yticklabels=[f'Client {i}' if i % 5 == 0 else '' for i in range(self.num_clients)],
            cbar_kws={'label': 'Proportion'}
        )
        plt.xlabel('Digit Class')
        plt.ylabel('Client ID')
        plt.title(f'MNIST Non-IID Distribution (α={self.alpha_dirichlet})')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Distribution plot saved to {save_path}")

        plt.close()


def create_mnist_clients(
    data_loader: MNISTDataLoader,
    model_class,
    batch_size: int = 32,
    device: str = 'cpu'
) -> List:
    """
    创建MNIST客户端

    Args:
        data_loader: MNIST数据加载器
        model_class: 模型类
        batch_size: 批大小
        device: 计算设备

    Returns:
        clients: 客户端列表
    """
    from src.federated.client import Client

    clients = []

    for client_id in range(data_loader.num_clients):
        # 获取数据加载器
        train_loader = data_loader.get_client_dataloader(
            client_id, batch_size=batch_size, train=True
        )
        test_loader = data_loader.get_client_dataloader(
            client_id, batch_size=batch_size, train=False
        )

        # 创建模型
        model = model_class()

        # 获取任务ID
        task_id = data_loader.client_task_mapping[client_id]

        # 创建客户端
        client = Client(
            client_id=client_id,
            task_id=task_id,
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device
        )

        clients.append(client)

    return clients


if __name__ == "__main__":
    # 测试MNIST数据加载器
    print("=== Testing MNIST Data Loader ===")

    loader = MNISTDataLoader(
        data_dir="../../data/MNIST",
        num_clients=50,
        alpha_dirichlet=0.1,
        seed=42
    )

    # 统计信息
    stats = loader.get_statistics()
    print(f"\nTotal clients: {stats['num_clients']}")
    print(f"Total train samples: {stats['total_train_samples']}")
    print(f"Total test samples: {stats['total_test_samples']}")

    # 显示前5个客户端的信息
    print("\nFirst 5 clients:")
    for client_id in range(5):
        num_samples = stats['client_train_samples'][client_id]
        dist = stats['client_label_distribution'][client_id]
        task_id = loader.client_task_mapping[client_id]
        print(f"  Client {client_id}: {num_samples} samples, Task {task_id}, Distribution: {dist}")

    # 测试数据加载
    train_loader = loader.get_client_dataloader(0, batch_size=32, train=True)
    test_loader = loader.get_client_dataloader(0, batch_size=32, train=False)

    print(f"\nClient 0 train batches: {len(train_loader)}")
    print(f"Client 0 test batches: {len(test_loader)}")

    # 测试一个batch
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}, Labels: {labels[:10]}")
        break

    # 可视化分布
    os.makedirs("../../outputs/test", exist_ok=True)
    loader.visualize_distribution("../../outputs/test/mnist_distribution.png")

    print("\n✓ MNIST data loader test passed!")
