"""
Synthetic Dataset Generator for FedSame
根据论文Section VI.A严格实现合成数据集生成
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict
import os
import pickle


class SyntheticDataGenerator:
    """
    合成数据集生成器

    论文参数:
    - 4个任务 (K=4)
    - 20个客户端 (N=20, 每个任务5个客户端)
    - 数据从多元高斯分布采样: N(μ_k, Σ_k)
    """

    def __init__(
        self,
        num_tasks: int = 4,
        num_clients: int = 20,
        samples_per_client: int = 500,
        input_dim: int = 3,
        num_classes: int = 2,
        alpha_dirichlet: float = 0.1,
        seed: int = 42
    ):
        """
        Args:
            num_tasks: 任务数量 (论文中K=4)
            num_clients: 客户端数量 (论文中N=20)
            samples_per_client: 每个客户端的样本数
            input_dim: 输入维度 (论文中为3维)
            num_classes: 分类类别数
            alpha_dirichlet: Dirichlet参数,控制Non-IID程度
            seed: 随机种子
        """
        self.num_tasks = num_tasks
        self.num_clients = num_clients
        self.samples_per_client = samples_per_client
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.alpha_dirichlet = alpha_dirichlet
        self.seed = seed

        np.random.seed(seed)
        torch.manual_seed(seed)

        # 生成任务的均值向量和协方差矩阵
        self.task_means = self._generate_task_means()
        self.task_covariances = self._generate_task_covariances()

        # 为每个任务生成固定的分类权重，确保一致性
        self.task_classifiers = self._generate_task_classifiers()

        # 计算真实的任务相似度矩阵
        self.omega_true = self._compute_true_similarity_matrix()

        # 分配任务给客户端
        self.client_task_mapping = self._assign_tasks_to_clients()

    def _generate_task_means(self) -> np.ndarray:
        """
        生成任务的均值向量
        论文公式: μ_k = [cos(2πk/4), sin(2πk/4), 0] + U(-0.2, 0.2)
        """
        means = np.zeros((self.num_tasks, self.input_dim))

        for k in range(self.num_tasks):
            angle = 2 * np.pi * k / self.num_tasks
            means[k, 0] = np.cos(angle)
            means[k, 1] = np.sin(angle)
            means[k, 2] = 0.0

            # 添加均匀噪声
            noise = np.random.uniform(-0.2, 0.2, size=self.input_dim)
            means[k] += noise

        return means

    def _generate_task_covariances(self) -> List[np.ndarray]:
        """
        生成任务的协方差矩阵
        论文公式 (16):
        Σ_k = 0.5*I_3 + 0.5*E_3  if k ≡ 0 (mod 2)
        Σ_k = I_3 + 0.2*E_3      otherwise

        其中 I_3 是单位矩阵, E_3 是全1矩阵
        """
        covariances = []
        I3 = np.eye(self.input_dim)
        E3 = np.ones((self.input_dim, self.input_dim))

        for k in range(self.num_tasks):
            if k % 2 == 0:
                # 偶数任务
                cov = 0.5 * I3 + 0.5 * E3
            else:
                # 奇数任务
                cov = I3 + 0.2 * E3
            covariances.append(cov)

        return covariances

    def _generate_task_classifiers(self) -> np.ndarray:
        """
        为每个任务生成固定的分类权重
        确保相同任务的客户端使用相同的分类边界
        任务之间有相似性，但又有差异
        """
        classifiers = np.zeros((self.num_tasks, self.input_dim))

        # 生成基础分类器
        base_classifier = np.random.randn(self.input_dim) * 0.5

        for k in range(self.num_tasks):
            # 每个任务的分类器是基础分类器 + 小的噪声
            # 这样任务之间有相似性但又有差异
            noise = np.random.randn(self.input_dim) * 0.2
            classifiers[k] = base_classifier + noise

        return classifiers

    def _compute_true_similarity_matrix(self) -> np.ndarray:
        """
        计算真实的任务相似度矩阵 Ω_true
        论文公式 (17):
        Ω_kp = exp(-(μ_k - μ_p)^T (Σ_k + Σ_p)^{-1} (μ_k - μ_p) / 2)

        使用马氏距离(Mahalanobis distance)
        """
        omega = np.zeros((self.num_tasks, self.num_tasks))

        for k in range(self.num_tasks):
            for p in range(self.num_tasks):
                if k == p:
                    omega[k, p] = 1.0
                else:
                    # 计算均值差
                    mean_diff = self.task_means[k] - self.task_means[p]

                    # 计算协方差和的逆
                    cov_sum = self.task_covariances[k] + self.task_covariances[p]
                    cov_sum_inv = np.linalg.inv(cov_sum)

                    # 计算马氏距离
                    mahalanobis = mean_diff.T @ cov_sum_inv @ mean_diff

                    # 转换为相似度
                    omega[k, p] = np.exp(-mahalanobis / 2.0)

        return omega

    def _assign_tasks_to_clients(self) -> Dict[int, int]:
        """
        分配任务给客户端
        论文设置: 20个客户端, 每个任务5个客户端
        """
        clients_per_task = self.num_clients // self.num_tasks
        client_task_mapping = {}

        client_id = 0
        for task_id in range(self.num_tasks):
            for _ in range(clients_per_task):
                client_task_mapping[client_id] = task_id
                client_id += 1

        return client_task_mapping

    def generate_client_data(self, client_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        为指定客户端生成数据

        Args:
            client_id: 客户端ID

        Returns:
            X: 特征数据 (samples_per_client, input_dim)
            y: 标签数据 (samples_per_client,)
        """
        task_id = self.client_task_mapping[client_id]

        # 从任务对应的高斯分布中采样
        mean = self.task_means[task_id]
        cov = self.task_covariances[task_id]

        X = np.random.multivariate_normal(
            mean,
            cov,
            size=self.samples_per_client
        )

        # 生成标签: 使用任务固定的分类权重 + 噪声
        weights = self.task_classifiers[task_id]
        logits = X @ weights

        # 添加标签噪声，使分类更加困难
        label_noise = np.random.normal(0, 1.0, size=len(logits))
        noisy_logits = logits + label_noise

        y = (noisy_logits > 0).astype(np.int64)

        return X, y

    def generate_all_data(self) -> Dict[int, Dict[str, np.ndarray]]:
        """
        生成所有客户端的数据

        Returns:
            client_data: {client_id: {'X': X, 'y': y, 'task_id': task_id}}
        """
        client_data = {}

        for client_id in range(self.num_clients):
            X, y = self.generate_client_data(client_id)
            task_id = self.client_task_mapping[client_id]

            client_data[client_id] = {
                'X': X,
                'y': y,
                'task_id': task_id
            }

        return client_data

    def save_data(self, save_dir: str):
        """保存生成的数据"""
        os.makedirs(save_dir, exist_ok=True)

        # 生成所有数据
        client_data = self.generate_all_data()

        # 保存元信息
        meta_info = {
            'num_tasks': self.num_tasks,
            'num_clients': self.num_clients,
            'samples_per_client': self.samples_per_client,
            'input_dim': self.input_dim,
            'num_classes': self.num_classes,
            'task_means': self.task_means,
            'task_covariances': self.task_covariances,
            'omega_true': self.omega_true,
            'client_task_mapping': self.client_task_mapping
        }

        with open(os.path.join(save_dir, 'meta_info.pkl'), 'wb') as f:
            pickle.dump(meta_info, f)

        # 保存客户端数据
        with open(os.path.join(save_dir, 'client_data.pkl'), 'wb') as f:
            pickle.dump(client_data, f)

        print(f"✓ Synthetic data saved to {save_dir}")
        print(f"  - Ω_true shape: {self.omega_true.shape}")
        print(f"  - Task pairs (T1, T3) similarity: {self.omega_true[0, 2]:.3f}")
        print(f"  - Task pairs (T2, T4) similarity: {self.omega_true[1, 3]:.3f}")
        print(f"  - Task pairs (T1, T2) similarity: {self.omega_true[0, 1]:.3f}")


class SyntheticDataset(Dataset):
    """PyTorch Dataset wrapper for synthetic data"""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_synthetic_data(data_dir: str) -> Tuple[Dict, Dict]:
    """
    加载合成数据

    Returns:
        client_data: 客户端数据字典
        meta_info: 元信息字典
    """
    with open(os.path.join(data_dir, 'meta_info.pkl'), 'rb') as f:
        meta_info = pickle.load(f)

    with open(os.path.join(data_dir, 'client_data.pkl'), 'rb') as f:
        client_data = pickle.load(f)

    return client_data, meta_info


if __name__ == "__main__":
    # 测试数据生成
    print("=== Testing Synthetic Data Generator ===")

    generator = SyntheticDataGenerator(
        num_tasks=4,
        num_clients=20,
        samples_per_client=500,
        input_dim=3,
        alpha_dirichlet=0.1,
        seed=42
    )

    # 显示真实相似度矩阵
    print("\n真实任务相似度矩阵 Ω_true:")
    print(generator.omega_true)

    # 保存数据
    save_dir = "../../data/synthetic"
    generator.save_data(save_dir)

    # 测试加载
    client_data, meta_info = load_synthetic_data(save_dir)
    print(f"\n✓ Loaded {len(client_data)} clients' data")
    print(f"  Client 0: X shape {client_data[0]['X'].shape}, task {client_data[0]['task_id']}")
