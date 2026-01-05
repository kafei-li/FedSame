"""
FedSame: Bayesian Similarity-Aware Federated Multi-Task Learning
实现论文的核心算法
"""

import torch
import numpy as np
from typing import Dict, List, Tuple
import copy


class FedSameServer:
    """
    FedSame服务器端

    核心功能:
    1. 任务模型聚合(基于梯度幅度加权)
    2. 贝叶斯更新任务相似度矩阵
    3. 基于相似度的加权聚合
    4. 个性化模型分发
    """

    def __init__(
        self,
        num_tasks: int,
        alpha_prior: float = 2.0,
        beta_prior: float = 2.0,
        observation_impact: float = 2.0,  # 减小观测影响，让Ω值更大
        epsilon: float = 1e-6,
        device: str = 'cpu'
    ):
        """
        Args:
            num_tasks: 任务数量
            alpha_prior: Beta分布的α先验参数
            beta_prior: Beta分布的β先验参数
            observation_impact: 观测影响因子 m
            epsilon: 平滑项,避免除零
            device: 计算设备
        """
        self.num_tasks = num_tasks
        self.observation_impact = observation_impact
        self.epsilon = epsilon
        self.device = device

        # 初始化任务相似度矩阵 Ω
        self.omega = np.eye(num_tasks, dtype=np.float32)

        # 初始化Beta分布参数
        self.alpha = np.ones((num_tasks, num_tasks), dtype=np.float32) * alpha_prior
        self.beta = np.ones((num_tasks, num_tasks), dtype=np.float32) * beta_prior

        # 存储每个任务的全局模型参数
        self.task_models = {}  # {task_id: parameters}

        # 存储每个任务的梯度信息（用于计算任务相似度）
        self.task_gradients = {}  # {task_id: gradient_dict}

        # 梯度指数移动平均（用于平滑单轮波动）
        self.task_gradient_ema = {}  # {task_id: ema_gradient_dict}
        self.ema_decay = 0.85  # EMA衰减系数，0.85表示当前轮占15%，历史占85%

        # 历史记录
        self.omega_history = []  # 用于追踪相似度矩阵的演化

        # Best Omega保存
        self.best_omega = None  # 最佳相似度矩阵
        self.best_omega_pearson = -1.0  # 最佳Pearson相关系数
        self.best_omega_round = 0  # 最佳矩阵出现的轮数

    def aggregate_task_models(
        self,
        task_id: int,
        client_updates: List[Dict[str, torch.Tensor]],
        gradient_magnitudes: List[float],
        client_gradients: List[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        聚合任务模型(基于梯度幅度加权)

        论文公式(3): ω_k = Σ_{i∈C_k} λ_{i,k} · ω_{i,k}
        其中 λ_{i,k} = exp(-||∇_i||) / Σ exp(-||∇_i||)

        Args:
            task_id: 任务ID
            client_updates: 客户端上传的模型参数列表
            gradient_magnitudes: 对应的梯度幅度列表
            client_gradients: 客户端梯度列表（用于计算任务相似度）

        Returns:
            aggregated_params: 聚合后的任务模型参数
        """
        if len(client_updates) == 0:
            return self.task_models.get(task_id, {})

        # 计算聚合权重(基于梯度幅度)
        weights = np.array([np.exp(-grad_mag) for grad_mag in gradient_magnitudes])
        weights = weights / (weights.sum() + self.epsilon)

        # 加权聚合参数
        aggregated_params = {}
        for param_name in client_updates[0].keys():
            weighted_sum = torch.zeros_like(client_updates[0][param_name])
            for i, client_params in enumerate(client_updates):
                weighted_sum += weights[i] * client_params[param_name]
            aggregated_params[param_name] = weighted_sum

        # 更新任务模型
        self.task_models[task_id] = aggregated_params

        # 聚合梯度（如果提供了）
        if client_gradients is not None and len(client_gradients) > 0:
            aggregated_grads = {}
            for param_name in client_gradients[0].keys():
                weighted_sum = torch.zeros_like(client_gradients[0][param_name])
                for i, client_grads in enumerate(client_gradients):
                    if param_name in client_grads:
                        weighted_sum += weights[i] * client_grads[param_name]
                aggregated_grads[param_name] = weighted_sum

            self.task_gradients[task_id] = aggregated_grads

            # 更新梯度EMA（指数移动平均）
            if task_id not in self.task_gradient_ema:
                # 第一次：直接使用当前梯度
                self.task_gradient_ema[task_id] = {
                    k: v.clone() for k, v in aggregated_grads.items()
                }
            else:
                # 后续：EMA更新
                for param_name in aggregated_grads.keys():
                    if param_name in self.task_gradient_ema[task_id]:
                        self.task_gradient_ema[task_id][param_name] = (
                            self.ema_decay * self.task_gradient_ema[task_id][param_name] +
                            (1 - self.ema_decay) * aggregated_grads[param_name]
                        )

        return aggregated_params

    def compute_gradient_ema_similarity(
        self,
        task_k: int,
        task_p: int
    ) -> float:
        """
        计算两个任务的梯度EMA之间的余弦相似度

        **关键改进**: 使用梯度的指数移动平均而非单轮梯度
        - 平滑单轮波动，更稳定可靠
        - 梯度方向反映任务优化趋势

        Args:
            task_k: 任务k的ID
            task_p: 任务p的ID

        Returns:
            similarity: 梯度EMA余弦相似度 [0, 1]
        """
        # 检查梯度EMA是否存在
        if task_k not in self.task_gradient_ema or task_p not in self.task_gradient_ema:
            # 如果没有梯度EMA，返回中等相似度
            return 0.5

        grads_k = self.task_gradient_ema[task_k]
        grads_p = self.task_gradient_ema[task_p]

        # 只提取共享层的梯度（排除task_heads等任务特定层）
        # 注意：client已经过滤了task_heads，这里只是double check
        # 修复：不要求特定命名(shared_layers)，只排除task-specific层即可
        shared_grads_k = {k: v for k, v in grads_k.items()
                         if 'task_heads' not in k and 'task_head' not in k}
        shared_grads_p = {k: v for k, v in grads_p.items()
                         if 'task_heads' not in k and 'task_head' not in k}

        # 确保两个梯度字典有相同的key
        common_keys = set(shared_grads_k.keys()) & set(shared_grads_p.keys())
        if len(common_keys) == 0:
            # Debug: 打印一次以诊断问题
            if not hasattr(self, '_common_keys_debug_printed'):
                print(f"\n[FedSame] WARNING: No common gradient keys between task {task_k} and {task_p}!")
                print(f"  Task {task_k} has {len(shared_grads_k)} grad keys")
                print(f"  Task {task_p} has {len(shared_grads_p)} grad keys")
                if len(shared_grads_k) > 0:
                    print(f"  Task {task_k} sample keys: {list(shared_grads_k.keys())[:3]}")
                if len(shared_grads_p) > 0:
                    print(f"  Task {task_p} sample keys: {list(shared_grads_p.keys())[:3]}")
                self._common_keys_debug_printed = True
            # 如果没有共同的梯度，返回中等相似度
            return 0.5

        shared_grads_k = {k: shared_grads_k[k] for k in common_keys}
        shared_grads_p = {k: shared_grads_p[k] for k in common_keys}

        # 将梯度展平为向量（按相同顺序）
        sorted_keys = sorted(common_keys)
        vec_k = torch.cat([shared_grads_k[k].flatten() for k in sorted_keys])
        vec_p = torch.cat([shared_grads_p[k].flatten() for k in sorted_keys])

        # 计算余弦相似度
        dot_product = torch.dot(vec_k, vec_p)
        norm_k = torch.norm(vec_k)
        norm_p = torch.norm(vec_p)

        cosine_sim = dot_product / (norm_k * norm_p + self.epsilon)

        # 正确映射：将[-1, 1]线性映射到[0, 1]
        # cosine = +1 → similarity = 1.0 (高度相似)
        # cosine =  0 → similarity = 0.5 (中等相似)
        # cosine = -1 → similarity = 0.0 (不相似)
        similarity = (cosine_sim + 1.0) / 2.0
        similarity = torch.clamp(similarity, min=0.0, max=1.0)

        return similarity.item()

    def update_best_omega(self, current_pearson: float, round_idx: int):
        """
        更新最佳Ω矩阵（如果当前Pearson相关系数更高）

        Args:
            current_pearson: 当前的Pearson相关系数
            round_idx: 当前轮数
        """
        if current_pearson > self.best_omega_pearson:
            self.best_omega = self.omega.copy()
            self.best_omega_pearson = current_pearson
            self.best_omega_round = round_idx

    def use_best_omega(self):
        """使用保存的最佳Ω矩阵（如果存在）"""
        if self.best_omega is not None:
            self.omega = self.best_omega.copy()

    def bayesian_update_similarity(self, round_idx: int = 0):
        """
        贝叶斯更新任务相似度矩阵

        **核心方法**: 使用梯度EMA余弦相似度

        论文Algorithm 1的核心步骤:
        1. 计算任务间的梯度EMA余弦相似度 cos(θ_kp)
        2. 更新Beta分布参数:
           α_kp ← α_kp + cos(θ_kp) · m
           β_kp ← β_kp + (1 - cos(θ_kp)) · m
        3. 计算新的相似度矩阵:
           Ω_kp ← α_kp / (α_kp + β_kp)

        Args:
            round_idx: 当前轮数（用于控制是否继续更新）
        """
        for k in range(self.num_tasks):
            for p in range(self.num_tasks):
                if k == p:
                    # 对角线元素为1
                    self.omega[k, p] = 1.0
                    continue

                # 只在前100轮更新相似度矩阵（训练早期梯度信号更准确）
                if round_idx < 100:
                    # 计算梯度EMA相似度
                    grad_sim = self.compute_gradient_ema_similarity(k, p)

                    # 贝叶斯更新Beta参数
                    self.alpha[k, p] += grad_sim * self.observation_impact
                    self.beta[k, p] += (1.0 - grad_sim) * self.observation_impact

                # 计算新的相似度(Beta分布的期望)
                self.omega[k, p] = self.alpha[k, p] / (
                    self.alpha[k, p] + self.beta[k, p]
                )

        # 保存历史
        self.omega_history.append(self.omega.copy())

    def weighted_aggregation(self, task_id: int) -> Dict[str, torch.Tensor]:
        """
        基于任务相似度的加权聚合

        论文公式(7): ω_k^t = Σ_{p=1}^K Ω_kp · ω_p^{t-1}

        Args:
            task_id: 目标任务ID

        Returns:
            personalized_params: 个性化模型参数
        """
        if task_id not in self.task_models:
            return {}

        personalized_params = {}

        # 获取任务k的相似度权重
        similarity_weights = self.omega[task_id]
        similarity_weights = similarity_weights / (similarity_weights.sum() + self.epsilon)

        # 加权聚合所有任务的模型
        for param_name in self.task_models[task_id].keys():
            weighted_sum = torch.zeros_like(self.task_models[task_id][param_name])

            for p in range(self.num_tasks):
                if p in self.task_models:
                    weighted_sum += similarity_weights[p] * self.task_models[p][param_name]

            personalized_params[param_name] = weighted_sum

        return personalized_params

    def get_personalized_model(self, task_id: int, round_idx: int = 0) -> Dict[str, torch.Tensor]:
        """
        获取个性化模型(用于分发给客户端)

        Args:
            task_id: 任务ID
            round_idx: 当前训练轮数

        Returns:
            personalized_model: 个性化模型参数
        """
        # 初期阶段(前20轮)只使用任务自己的模型，避免过早融合
        if round_idx < 20:
            return self.task_models.get(task_id, {})

        # 后期阶段使用加权聚合
        return self.weighted_aggregation(task_id)

    def get_similarity_matrix(self) -> np.ndarray:
        """获取当前的任务相似度矩阵"""
        return self.omega.copy()

    def get_similarity_history(self) -> List[np.ndarray]:
        """获取相似度矩阵的历史"""
        return self.omega_history

    def save_state(self, filepath: str):
        """保存服务器状态"""
        state = {
            'omega': self.omega,
            'alpha': self.alpha,
            'beta': self.beta,
            'task_models': {k: {name: param.cpu().numpy() for name, param in v.items()}
                           for k, v in self.task_models.items()},
            'omega_history': self.omega_history
        }
        np.save(filepath, state, allow_pickle=True)

    def load_state(self, filepath: str):
        """加载服务器状态"""
        state = np.load(filepath, allow_pickle=True).item()
        self.omega = state['omega']
        self.alpha = state['alpha']
        self.beta = state['beta']
        self.omega_history = state['omega_history']

        # 恢复任务模型
        self.task_models = {}
        for k, v in state['task_models'].items():
            self.task_models[k] = {
                name: torch.from_numpy(param).to(self.device)
                for name, param in v.items()
            }


class FedSameTrainer:
    """
    FedSame训练器

    协调服务器和客户端的训练流程
    """

    def __init__(
        self,
        server: FedSameServer,
        clients: List,
        num_rounds: int,
        local_epochs: int,
        learning_rate: float,
        client_fraction: float = 0.8,
        device: str = 'cpu'
    ):
        """
        Args:
            server: FedSame服务器
            clients: 客户端列表
            num_rounds: 训练轮数
            local_epochs: 本地训练轮数
            learning_rate: 学习率
            client_fraction: 每轮参与训练的客户端比例
            device: 计算设备
        """
        self.server = server
        self.clients = clients
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.client_fraction = client_fraction
        self.device = device

        # 按任务分组客户端
        self.task_clients = {}
        for client in clients:
            task_id = client.task_id
            if task_id not in self.task_clients:
                self.task_clients[task_id] = []
            self.task_clients[task_id].append(client)

        # 记录每轮参与训练的客户端
        self.round_participated_clients = {}

    def train_round(self, round_idx: int) -> Dict:
        """
        执行一轮训练

        Returns:
            round_metrics: 本轮的评估指标
        """
        # 1. 选择参与的客户端(80%)
        selected_clients = self._select_clients()
        # 记录参与的客户端（用于快速评估）
        self.round_participated_clients[round_idx] = selected_clients
        print(f"\nRound {round_idx + 1}: Training {len(selected_clients)} clients...")

        # 2. 按任务组织客户端更新
        task_updates = {task_id: [] for task_id in self.task_clients.keys()}
        task_gradient_mags = {task_id: [] for task_id in self.task_clients.keys()}
        task_client_gradients = {task_id: [] for task_id in self.task_clients.keys()}

        # 3. 本地训练
        for idx, client in enumerate(selected_clients):
            if (idx + 1) % 20 == 0 or idx == 0:
                print(f"  Training client {idx + 1}/{len(selected_clients)}...")
            # 接收个性化模型
            personalized_model = self.server.get_personalized_model(client.task_id, round_idx)
            if personalized_model:
                client.receive_model(personalized_model)

            # 本地训练
            updated_params = client.local_train(
                num_epochs=self.local_epochs,
                learning_rate=self.learning_rate
            )

            # 收集更新
            task_updates[client.task_id].append(updated_params)
            task_gradient_mags[client.task_id].append(client.gradient_magnitude)
            task_client_gradients[client.task_id].append(client.get_gradients())

        # 4. 任务模型聚合（包括梯度）
        for task_id, updates in task_updates.items():
            if len(updates) > 0:
                self.server.aggregate_task_models(
                    task_id,
                    updates,
                    task_gradient_mags[task_id],
                    task_client_gradients[task_id]
                )

        # 5. 贝叶斯更新相似度矩阵
        self.server.bayesian_update_similarity(round_idx)

        # 6. 评估
        metrics = self._evaluate_clients()

        return metrics

    def _select_clients(self) -> List:
        """随机选择参与训练的客户端"""
        num_selected = max(1, int(len(self.clients) * self.client_fraction))
        return np.random.choice(self.clients, num_selected, replace=False).tolist()

    def _evaluate_clients(self) -> Dict:
        """评估所有客户端"""
        total_correct = 0
        total_samples = 0
        task_metrics = {}

        for client in self.clients:
            metrics = client.evaluate()
            total_correct += metrics['correct']
            total_samples += metrics['total']

            task_id = client.task_id
            if task_id not in task_metrics:
                task_metrics[task_id] = {'correct': 0, 'total': 0}
            task_metrics[task_id]['correct'] += metrics['correct']
            task_metrics[task_id]['total'] += metrics['total']

        # 计算整体和各任务准确率
        overall_accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        for task_id in task_metrics:
            correct = task_metrics[task_id]['correct']
            total = task_metrics[task_id]['total']
            task_metrics[task_id]['accuracy'] = correct / total if total > 0 else 0.0

        return {
            'overall_accuracy': overall_accuracy,
            'task_metrics': task_metrics,
            'total_correct': total_correct,
            'total_samples': total_samples
        }

    def get_participated_clients(self, round_idx: int) -> List:
        """
        获取指定轮次参与训练的客户端列表

        Args:
            round_idx: 轮次索引

        Returns:
            participated_clients: 参与训练的客户端列表
        """
        return self.round_participated_clients.get(round_idx, [])


if __name__ == "__main__":
    # 测试FedSame服务器
    print("=== Testing FedSame Server ===")

    server = FedSameServer(
        num_tasks=4,
        alpha_prior=2.0,
        beta_prior=2.0,
        observation_impact=10.0
    )

    print(f"Initial Ω matrix:\n{server.get_similarity_matrix()}")

    # 测试模型参数
    dummy_params1 = {
        'layer1.weight': torch.randn(10, 5),
        'layer1.bias': torch.randn(10)
    }
    dummy_params2 = {
        'layer1.weight': torch.randn(10, 5),
        'layer1.bias': torch.randn(10)
    }

    # 测试余弦相似度
    cos_sim = server.compute_cosine_similarity(dummy_params1, dummy_params2)
    print(f"\nCosine similarity between models: {cos_sim:.4f}")

    # 模拟聚合
    server.task_models[0] = dummy_params1
    server.task_models[1] = dummy_params2

    # 贝叶斯更新
    server.bayesian_update_similarity()
    print(f"\nUpdated Ω matrix:\n{server.get_similarity_matrix()}")
