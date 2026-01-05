"""
MOCHA: Multi-Task Learning Approach for Communication-efficient Federated Learning
论文: Federated Multi-Task Learning (Smith et al., 2017)

核心思想:
1. 每个客户端/任务维护自己的个性化模型
2. 使用任务关系矩阵Ω来建模任务间的相似度
3. 目标函数: min Σ_i L_i(w_i) + λ||W||_{tr}
   - L_i: 任务i的本地损失
   - ||W||_{tr}: 迹范数正则化，鼓励低秩结构（相似任务共享知识）
4. 通过交替优化来求解
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List


class MOCHAServer:
    """
    MOCHA服务器端

    维护每个任务的个性化模型，通过多任务学习框架关联相似任务
    """

    def __init__(
        self,
        num_tasks: int,
        device: str = 'cpu',
        lambda_reg: float = 0.01
    ):
        """
        Args:
            num_tasks: 任务数量
            device: 计算设备
            lambda_reg: 正则化系数（控制任务间共享程度）
        """
        self.num_tasks = num_tasks
        self.device = device
        self.lambda_reg = lambda_reg

        # 每个任务的个性化模型
        self.task_models = {}  # {task_id: model_params}

        # 任务关系矩阵（初始化为单位矩阵）
        self.omega = torch.eye(num_tasks, device=device)

    def initialize_task_models(self, task_id: int, model_params: Dict[str, torch.Tensor]):
        """初始化任务模型"""
        self.task_models[task_id] = {k: v.clone() for k, v in model_params.items()}

    def aggregate_models(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        client_weights: Dict[int, float] = None
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        MOCHA聚合：使用任务相似度加权聚合

        对于任务i，其更新后的模型为：
        w_i = Σ_j ω_ij * w_j

        Args:
            client_updates: {task_id: model_params}
            client_weights: {task_id: weight}（暂时不使用）

        Returns:
            aggregated_models: {task_id: aggregated_params}
        """
        if len(client_updates) == 0:
            return self.task_models

        # 初始化任务模型（第一轮）
        for task_id, params in client_updates.items():
            if task_id not in self.task_models:
                self.initialize_task_models(task_id, params)

        # 更新任务关系矩阵
        self._update_task_relationships(client_updates)

        # 使用任务关系矩阵聚合模型
        aggregated_models = {}
        for task_i in client_updates.keys():
            aggregated_params = {}

            for param_name in client_updates[task_i].keys():
                # 检查数据类型
                first_param = client_updates[task_i][param_name]
                if first_param.dtype in [torch.float32, torch.float64, torch.float16]:
                    # 对任务i，使用关系矩阵加权其他任务的参数
                    weighted_sum = None
                    for task_j, task_params in client_updates.items():
                        weight = self.omega[task_i, task_j].item()
                        if weighted_sum is None:
                            weighted_sum = weight * task_params[param_name]
                        else:
                            weighted_sum += weight * task_params[param_name]

                    aggregated_params[param_name] = weighted_sum
                else:
                    # 整数类型参数直接使用当前任务的
                    aggregated_params[param_name] = first_param.clone()

            aggregated_models[task_i] = aggregated_params
            self.task_models[task_i] = aggregated_params

        return aggregated_models

    def _update_task_relationships(self, client_updates: Dict[int, Dict[str, torch.Tensor]]):
        """
        更新任务关系矩阵

        基于模型参数的余弦相似度计算任务间相似度
        """
        task_ids = list(client_updates.keys())
        n_tasks = len(task_ids)

        if n_tasks <= 1:
            return

        # 将每个任务的参数展平成向量
        task_vectors = []
        for task_id in task_ids:
            params = client_updates[task_id]
            param_vec = torch.cat([
                p.flatten() for p in params.values()
                if p.dtype in [torch.float32, torch.float64, torch.float16]
            ])
            task_vectors.append(param_vec)

        # 计算余弦相似度矩阵
        similarity_matrix = torch.zeros(n_tasks, n_tasks, device=self.device)
        for i in range(n_tasks):
            for j in range(n_tasks):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                else:
                    # 余弦相似度
                    cos_sim = torch.nn.functional.cosine_similarity(
                        task_vectors[i].unsqueeze(0),
                        task_vectors[j].unsqueeze(0)
                    )
                    similarity_matrix[i, j] = torch.abs(cos_sim)

        # 归一化为概率分布
        row_sums = similarity_matrix.sum(dim=1, keepdim=True)
        similarity_matrix = similarity_matrix / (row_sums + 1e-8)

        # 更新omega矩阵（平滑更新）
        momentum = 0.9
        for i, task_i in enumerate(task_ids):
            for j, task_j in enumerate(task_ids):
                old_val = self.omega[task_i, task_j]
                new_val = similarity_matrix[i, j]
                self.omega[task_i, task_j] = momentum * old_val + (1 - momentum) * new_val

    def get_task_model(self, task_id: int) -> Dict[str, torch.Tensor]:
        """获取指定任务的模型"""
        return self.task_models.get(task_id, None)


class MOCHATrainer:
    """
    MOCHA训练器
    """

    def __init__(
        self,
        server: MOCHAServer,
        clients: List,
        num_rounds: int,
        local_epochs: int,
        learning_rate: float,
        client_fraction: float = 0.8,
        device: str = 'cpu'
    ):
        self.server = server
        self.clients = clients
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.client_fraction = client_fraction
        self.device = device

        # 按任务分组客户端（MOCHA中每个客户端就是一个任务）
        self.task_clients = {}
        for client in clients:
            task_id = client.task_id
            if task_id not in self.task_clients:
                self.task_clients[task_id] = []
            self.task_clients[task_id].append(client)

    def train_round(self, round_idx: int) -> Dict:
        """
        执行一轮MOCHA训练

        每个任务/客户端：
        1. 接收基于任务相似度聚合的个性化模型
        2. 本地训练
        3. 上传模型参数
        4. 服务器更新任务关系矩阵并聚合
        """
        # 1. 选择参与的客户端
        selected_clients = self._select_clients()
        print(f"\nRound {round_idx + 1}: Training {len(selected_clients)} clients...")

        # 2. 分发个性化模型（每个任务有自己的模型）
        for client in selected_clients:
            task_model = self.server.get_task_model(client.task_id)
            if task_model:
                client.receive_model(task_model)

        # 3. 本地训练并收集更新
        client_updates = {}  # {task_id: model_params}
        for idx, client in enumerate(selected_clients):
            if (idx + 1) % 20 == 0 or idx == 0:
                print(f"  Training client {idx + 1}/{len(selected_clients)}...")

            # 本地训练
            updated_params = client.local_train(
                num_epochs=self.local_epochs,
                learning_rate=self.learning_rate
            )

            # 收集更新（每个任务的更新）
            client_updates[client.task_id] = updated_params

        # 4. MOCHA聚合：基于任务相似度更新每个任务的模型
        self.server.aggregate_models(client_updates)

        # 5. 评估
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
