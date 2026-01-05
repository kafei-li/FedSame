"""
CelebA数据加载器
实现100客户端,每客户端随机分配3-5个二元属性分类任务
"""

import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from typing import Dict, List, Tuple
import os


class CelebAMultiTaskDataset(Dataset):
    """
    CelebA多任务数据集

    论文设置(Section VI.A):
    - 40个二元属性分类任务
    - 100个客户端
    - 每个客户端随机分配3-5个任务
    """

    def __init__(
        self,
        data_dir: str,
        attr_file: str,
        partition_file: str,
        split: str = 'train',
        task_ids: List[int] = None,
        transform=None,
        client_images: List[str] = None
    ):
        """
        Args:
            data_dir: CelebA图片目录
            attr_file: 属性文件路径
            partition_file: 数据集划分文件
            split: 数据集划分 ('train', 'val', 'test')
            task_ids: 任务ID列表(如果为None则使用所有任务)
            transform: 数据增强
            client_images: 该客户端的图片列表（用于划分数据）
        """
        self.data_dir = data_dir
        self.split = split
        self.task_ids = task_ids
        self.transform = transform
        self.client_images = client_images

        # 加载属性数据
        self.attr_data = self._load_attributes(attr_file)

        # 加载划分信息
        self.partition_data = self._load_partition(partition_file)

        # 获取当前划分的图片列表
        if client_images is not None:
            # 如果指定了客户端图片列表，使用该列表
            self.image_files = client_images
        else:
            # 否则使用全部数据
            self.image_files = self._get_split_images()

    def _load_attributes(self, attr_file: str) -> pd.DataFrame:
        """加载CelebA属性文件"""
        # 读取属性文件
        # 第一行是总数,第二行是属性名,从第三行开始是数据
        with open(attr_file, 'r') as f:
            lines = f.readlines()

        # 解析属性名
        attr_names = lines[1].strip().split()

        # 解析数据
        data = []
        for line in lines[2:]:
            parts = line.strip().split()
            if len(parts) > 0:
                filename = parts[0]
                attrs = [int(x) for x in parts[1:]]
                # 将-1转换为0 (负例)
                attrs = [1 if x == 1 else 0 for x in attrs]
                data.append([filename] + attrs)

        # 创建DataFrame
        df = pd.DataFrame(data, columns=['filename'] + attr_names)

        return df

    def _load_partition(self, partition_file: str) -> Dict[str, int]:
        """加载数据集划分信息"""
        partition_dict = {}
        with open(partition_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    filename, partition = parts
                    partition_dict[filename] = int(partition)

        return partition_dict

    def _get_split_images(self) -> List[str]:
        """获取当前划分的图片列表"""
        # 0: train, 1: val, 2: test
        split_map = {'train': 0, 'val': 1, 'test': 2}
        split_id = split_map.get(self.split, 0)

        images = []
        for filename in self.attr_data['filename']:
            if self.partition_data.get(filename, 0) == split_id:
                images.append(filename)

        return images

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        """
        返回:
            image: 图片张量
            labels: 任务标签字典 {task_id: label}
        """
        filename = self.image_files[idx]

        # 加载图片
        img_path = os.path.join(self.data_dir, filename)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        # 获取标签
        row = self.attr_data[self.attr_data['filename'] == filename].iloc[0]
        attr_names = list(self.attr_data.columns[1:])  # 跳过filename列

        if self.task_ids is None:
            # 返回所有任务的标签
            labels = {i: int(row[attr_names[i]]) for i in range(len(attr_names))}
        else:
            # 只返回指定任务的标签
            labels = {task_id: int(row[attr_names[task_id]]) for task_id in self.task_ids}

        return image, labels


class CelebADataLoader:
    """
    CelebA数据加载器

    论文设置:
    - 100个客户端
    - 40个二元属性任务
    - 每个客户端随机分配3-5个任务
    """

    def __init__(
        self,
        data_dir: str = "data/celeba",
        num_clients: int = 100,
        num_tasks: int = 40,
        min_tasks_per_client: int = 3,
        max_tasks_per_client: int = 5,
        seed: int = 42
    ):
        """
        Args:
            data_dir: CelebA数据目录
            num_clients: 客户端数量
            num_tasks: 任务数量（从40个属性中选择前N个）
            min_tasks_per_client: 每客户端最少任务数
            max_tasks_per_client: 每客户端最多任务数
            seed: 随机种子
        """
        self.data_dir = data_dir
        self.img_dir = os.path.join(data_dir, "Img", "img_align_celeba")
        self.attr_file = os.path.join(data_dir, "Anno", "list_attr_celeba.txt")
        self.partition_file = os.path.join(data_dir, "Eval", "list_eval_partition.txt")

        self.num_clients = num_clients
        self.num_tasks = num_tasks  # CelebA有40个属性，可配置使用前N个
        self.min_tasks_per_client = min_tasks_per_client
        self.max_tasks_per_client = max_tasks_per_client
        self.seed = seed

        np.random.seed(seed)

        # 先加载数据集划分信息，用于划分客户端数据
        self._load_data_partition()

        # 为客户端分配任务
        self.client_task_mapping = self._assign_tasks_to_clients()

        # 为客户端划分数据（每个client只有部分图片）
        self.client_data_mapping = self._assign_data_to_clients()

        # 定义数据变换
        self.train_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        self.test_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def _load_data_partition(self):
        """加载训练集图片列表"""
        # 读取属性文件获取所有图片名
        with open(self.attr_file, 'r') as f:
            lines = f.readlines()[2:]  # 跳过前两行

        # 读取划分信息
        partition_dict = {}
        with open(self.partition_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    filename, partition = parts
                    partition_dict[filename] = int(partition)

        # 只保留训练集图片 (partition == 0)
        self.train_images = []
        for line in lines:
            filename = line.strip().split()[0]
            if partition_dict.get(filename, -1) == 0:
                self.train_images.append(filename)

        print(f"  Total training images: {len(self.train_images)}")

    def _assign_tasks_to_clients(self) -> Dict[int, List[int]]:
        """为每个客户端随机分配3-5个任务"""
        client_task_mapping = {}

        for client_id in range(self.num_clients):
            # 随机决定任务数量
            num_tasks = np.random.randint(
                self.min_tasks_per_client,
                self.max_tasks_per_client + 1
            )

            # 随机选择任务
            tasks = np.random.choice(
                self.num_tasks,
                size=num_tasks,
                replace=False
            ).tolist()

            client_task_mapping[client_id] = tasks

        return client_task_mapping

    def _assign_data_to_clients(self) -> Dict[int, List[str]]:
        """将训练数据划分给各个客户端（每个client只有部分图片）"""
        # 打乱图片顺序
        np.random.shuffle(self.train_images)

        # 计算每个client的数据量（平均分配）
        samples_per_client = len(self.train_images) // self.num_clients

        client_data_mapping = {}
        for client_id in range(self.num_clients):
            start_idx = client_id * samples_per_client
            end_idx = start_idx + samples_per_client

            # 最后一个client获得剩余的所有数据
            if client_id == self.num_clients - 1:
                end_idx = len(self.train_images)

            client_data_mapping[client_id] = self.train_images[start_idx:end_idx]

        print(f"  Samples per client: ~{samples_per_client}")

        return client_data_mapping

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
        # 获取该客户端的任务
        task_ids = self.client_task_mapping[client_id]

        # 获取该客户端的数据（训练集才划分数据，测试集用全量）
        client_images = self.client_data_mapping[client_id] if train else None

        # 创建数据集
        split = 'train' if train else 'test'
        transform = self.train_transform if train else self.test_transform

        dataset = CelebAMultiTaskDataset(
            data_dir=self.img_dir,
            attr_file=self.attr_file,
            partition_file=self.partition_file,
            split=split,
            task_ids=task_ids,
            transform=transform,
            client_images=client_images
        )

        # 创建数据加载器
        # 注意：100个client会创建大量子进程，降低num_workers避免资源耗尽
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train,
            num_workers=2,  # 降低到2避免过多进程
            pin_memory=True,
            persistent_workers=False  # 禁用以释放资源
        )

        return dataloader

    def get_statistics(self) -> Dict:
        """获取数据集统计信息"""
        stats = {
            'num_clients': self.num_clients,
            'num_tasks': self.num_tasks,
            'client_task_mapping': self.client_task_mapping,
            'task_distribution': {}
        }

        # 统计每个任务被分配给了多少客户端
        task_counts = np.zeros(self.num_tasks)
        for client_id, tasks in self.client_task_mapping.items():
            for task_id in tasks:
                task_counts[task_id] += 1

        stats['task_distribution'] = task_counts.tolist()

        return stats


def create_celeba_clients(
    data_loader: CelebADataLoader,
    model_class,
    batch_size: int = 32,
    device: str = 'cpu'
) -> List:
    """
    创建CelebA客户端

    注意: 由于CelebA的特殊性,每个客户端可能有多个任务
    这里我们为每个客户端创建一个client,但client可以处理多个任务

    Args:
        data_loader: CelebA数据加载器
        model_class: 模型类
        batch_size: 批大小
        device: 计算设备

    Returns:
        clients: 客户端列表
    """
    from src.federated.client import Client

    clients = []

    for client_id in range(data_loader.num_clients):
        # 只创建train_loader，test_loader按需创建（节省内存）
        train_loader = data_loader.get_client_dataloader(
            client_id, batch_size=batch_size, train=True
        )

        # 恢复test_loader创建
        test_loader = data_loader.get_client_dataloader(
            client_id, batch_size=batch_size, train=False
        )

        # 获取任务列表
        task_ids = data_loader.client_task_mapping[client_id]

        # 创建模型
        model = model_class(num_tasks=data_loader.num_tasks)

        # 为简化,我们使用客户端的第一个任务作为主任务ID
        main_task_id = task_ids[0]

        # 创建客户端
        client = Client(
            client_id=client_id,
            task_id=main_task_id,
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device
        )

        # 存储该客户端的所有任务ID
        client.task_ids = task_ids

        clients.append(client)

    return clients


if __name__ == "__main__":
    # 测试CelebA数据加载器
    print("=== Testing CelebA Data Loader ===")

    loader = CelebADataLoader(
        data_dir="../../data/celeba",
        num_clients=100,
        min_tasks_per_client=3,
        max_tasks_per_client=5,
        seed=42
    )

    # 统计信息
    stats = loader.get_statistics()
    print(f"\nTotal clients: {stats['num_clients']}")
    print(f"Total tasks: {stats['num_tasks']}")

    # 显示前5个客户端的任务分配
    print("\nFirst 5 clients task assignment:")
    for client_id in range(5):
        tasks = loader.client_task_mapping[client_id]
        print(f"  Client {client_id}: Tasks {tasks}")

    # 统计每个任务的客户端分布
    task_dist = stats['task_distribution']
    print(f"\nTask distribution (clients per task):")
    print(f"  Mean: {np.mean(task_dist):.1f}")
    print(f"  Min: {int(np.min(task_dist))}")
    print(f"  Max: {int(np.max(task_dist))}")

    print("\n✓ CelebA data loader structure created!")
    print("Note: Actual data loading requires images to be extracted.")
