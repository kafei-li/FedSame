"""
MAS: Towards Resource-Efficient Federated Multiple-Task Learning
论文: MAS: Towards Resource-Efficient Federated Multiple-Task Learning (ICCV 2023)

核心思想:
1. Merge阶段: 将多个FL任务合并为一个all-in-one的多任务架构
2. 测量任务亲和度: 在训练过程中基于模型参数相似度测量任务间的亲和度
3. Split阶段: 根据任务亲和度将all-in-one任务分割为多个任务组
4. 动态聚合: 组内(intra-group)和组间(inter-group)分别进行动态聚合

优势:
- 减少通信开销 (通过任务分组)
- 提高资源效率 (2x训练速度, 40%能耗降低)
- 动态适应任务关系变化
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from copy import deepcopy
from sklearn.cluster import AgglomerativeClustering


class MASServer:
    """
    MAS服务器端

    核心功能:
    1. 维护任务分组信息
    2. 计算任务亲和度矩阵
    3. 执行组内和组间聚合
    4. 动态调整任务分组
    """

    def __init__(
        self,
        num_tasks: int,
        device: str = 'cpu',
        affinity_threshold: float = 0.7,
        merge_rounds: int = 5,
        split_enabled: bool = True
    ):
        """
        Args:
            num_tasks: 任务数量
            device: 计算设备
            affinity_threshold: 任务亲和度阈值(用于分组)
            merge_rounds: 初始merge阶段的轮数
            split_enabled: 是否启用split机制
        """
        self.num_tasks = num_tasks
        self.device = device
        self.affinity_threshold = affinity_threshold
        self.merge_rounds = merge_rounds
        self.split_enabled = split_enabled

        # 任务模型参数 {task_id: model_params}
        self.task_models = {}

        # 任务亲和度矩阵 [num_tasks, num_tasks]
        self.affinity_matrix = torch.eye(num_tasks, device=device)

        # 任务分组信息 {group_id: [task_ids]}
        # 初始状态: 所有任务在一个组(all-in-one)
        self.task_groups = {0: list(range(num_tasks))}

        # 记录当前轮次(用于判断是否需要split)
        self.current_round = 0

    def initialize_task_model(self, task_id: int, model_params: Dict[str, torch.Tensor]):
        """初始化任务模型"""
        self.task_models[task_id] = {k: v.clone() for k, v in model_params.items()}

    def update_affinity_matrix(self, client_updates: Dict[int, Dict[str, torch.Tensor]]):
        """
        基于模型参数更新任务亲和度矩阵

        使用余弦相似度测量任务间的亲和度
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
                    # 使用绝对值(只考虑相似程度,不考虑方向)
                    similarity_matrix[i, j] = torch.abs(cos_sim).item()

        # 归一化为概率分布(每行和为1)
        row_sums = similarity_matrix.sum(dim=1, keepdim=True)
        similarity_matrix = similarity_matrix / (row_sums + 1e-8)

        # 平滑更新(EMA)
        momentum = 0.7
        for i, task_i in enumerate(task_ids):
            for j, task_j in enumerate(task_ids):
                old_affinity = self.affinity_matrix[task_i, task_j]
                self.affinity_matrix[task_i, task_j] = \
                    momentum * old_affinity + (1 - momentum) * similarity_matrix[i, j]

    def split_tasks_by_affinity(self):
        """
        基于任务亲和度矩阵进行任务分组(Split阶段)

        使用层次聚类算法根据亲和度矩阵分组
        """
        if not self.split_enabled or self.current_round < self.merge_rounds:
            return

        # 将亲和度矩阵转换为距离矩阵 (distance = 1 - affinity)
        affinity_np = self.affinity_matrix.cpu().numpy()
        distance_matrix = 1.0 - affinity_np

        # 使用层次聚类
        # distance_threshold 越小,分组越多
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=1.0 - self.affinity_threshold,
            metric='precomputed',
            linkage='average'
        )

        labels = clustering.fit_predict(distance_matrix)

        # 更新任务分组
        new_groups = {}
        for task_id, group_id in enumerate(labels):
            if group_id not in new_groups:
                new_groups[group_id] = []
            new_groups[group_id].append(task_id)

        self.task_groups = new_groups

    def intra_group_aggregation(
        self,
        group_tasks: List[int],
        client_updates: Dict[int, Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        组内聚合 (Intra-group Aggregation)

        对同一组内的任务模型进行加权平均
        使用任务亲和度作为权重
        """
        # 过滤出本组内有更新的任务
        available_tasks = [t for t in group_tasks if t in client_updates]

        if len(available_tasks) == 0:
            return None

        # 计算组内任务的平均亲和度作为权重
        weights = {}
        total_weight = 0.0

        for task_i in available_tasks:
            # 任务i与组内其他任务的平均亲和度
            affinity_sum = sum(
                self.affinity_matrix[task_i, task_j].item()
                for task_j in available_tasks
            )
            weight = affinity_sum / len(available_tasks)
            weights[task_i] = weight
            total_weight += weight

        # 归一化权重
        for task_id in weights:
            weights[task_id] /= (total_weight + 1e-8)

        # 加权聚合
        aggregated_params = {}
        first_task = available_tasks[0]

        for param_name in client_updates[first_task].keys():
            first_param = client_updates[first_task][param_name]

            if first_param.dtype in [torch.float32, torch.float64, torch.float16]:
                weighted_sum = sum(
                    client_updates[task_id][param_name] * weights[task_id]
                    for task_id in available_tasks
                )
                aggregated_params[param_name] = weighted_sum
            else:
                # 整数类型参数使用第一个任务的
                aggregated_params[param_name] = first_param.clone()

        return aggregated_params

    def inter_group_aggregation(
        self,
        task_id: int,
        intra_group_models: Dict[int, Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        组间聚合 (Inter-group Aggregation)

        为每个任务聚合来自不同组的模型
        权重基于任务与组的亲和度
        """
        # 计算任务与每个组的亲和度
        group_affinities = {}
        for group_id, group_model in intra_group_models.items():
            if group_model is None:
                continue

            # 计算任务task_id与该组中所有任务的平均亲和度
            group_tasks = self.task_groups[group_id]
            affinity = sum(
                self.affinity_matrix[task_id, other_task].item()
                for other_task in group_tasks
            ) / len(group_tasks)

            group_affinities[group_id] = affinity

        # 归一化权重
        total_affinity = sum(group_affinities.values()) + 1e-8
        group_weights = {gid: aff / total_affinity for gid, aff in group_affinities.items()}

        # 加权聚合不同组的模型
        personalized_params = {}
        first_group_id = list(intra_group_models.keys())[0]

        for param_name in intra_group_models[first_group_id].keys():
            first_param = intra_group_models[first_group_id][param_name]

            if first_param.dtype in [torch.float32, torch.float64, torch.float16]:
                weighted_sum = sum(
                    intra_group_models[gid][param_name] * group_weights[gid]
                    for gid in intra_group_models.keys()
                    if intra_group_models[gid] is not None
                )
                personalized_params[param_name] = weighted_sum
            else:
                personalized_params[param_name] = first_param.clone()

        return personalized_params

    def aggregate_models(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        current_round: int
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        MAS聚合流程

        1. 更新任务亲和度矩阵
        2. (可选)根据亲和度进行任务分组
        3. 组内聚合
        4. 组间聚合生成个性化模型
        """
        self.current_round = current_round

        # 初始化任务模型(第一轮)
        for task_id, params in client_updates.items():
            if task_id not in self.task_models:
                self.initialize_task_model(task_id, params)

        # 1. 更新任务亲和度矩阵
        self.update_affinity_matrix(client_updates)

        # 2. 动态分组(Split阶段)
        self.split_tasks_by_affinity()

        # 3. 组内聚合
        intra_group_models = {}
        for group_id, group_tasks in self.task_groups.items():
            group_model = self.intra_group_aggregation(group_tasks, client_updates)
            intra_group_models[group_id] = group_model

        # 4. 为每个任务生成个性化模型
        # 简化版: 直接基于亲和度加权聚合(类似MOCHA)
        personalized_models = {}

        for task_i in client_updates.keys():
            personalized_params = {}

            for param_name in client_updates[task_i].keys():
                first_param = client_updates[task_i][param_name]

                if first_param.dtype in [torch.float32, torch.float64, torch.float16]:
                    # 使用亲和度矩阵加权聚合(affinity matrix已经归一化,每行和为1)
                    weighted_sum = None

                    for task_j in client_updates.keys():
                        weight = self.affinity_matrix[task_i, task_j].item()
                        if weighted_sum is None:
                            weighted_sum = weight * client_updates[task_j][param_name]
                        else:
                            weighted_sum += weight * client_updates[task_j][param_name]

                    # 直接使用加权和(不需要再归一化)
                    personalized_params[param_name] = weighted_sum
                else:
                    personalized_params[param_name] = first_param.clone()

            personalized_models[task_i] = personalized_params
            self.task_models[task_i] = personalized_params

        return personalized_models

    def get_task_model(self, task_id: int) -> Optional[Dict[str, torch.Tensor]]:
        """获取指定任务的模型"""
        return self.task_models.get(task_id, None)

    def get_task_groups(self) -> Dict[int, List[int]]:
        """获取当前任务分组信息"""
        return self.task_groups


class MASTrainer:
    """
    MAS训练器
    """

    def __init__(
        self,
        server: MASServer,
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

        # 按任务分组客户端
        self.task_clients = {}
        for client in clients:
            task_id = client.task_id
            if task_id not in self.task_clients:
                self.task_clients[task_id] = []
            self.task_clients[task_id].append(client)

    def train_round(self, round_idx: int) -> Dict:
        """
        执行一轮MAS训练

        流程:
        1. 选择参与客户端
        2. 分发个性化模型
        3. 本地训练
        4. MAS聚合(组内+组间)
        5. 评估
        """
        # 1. 选择参与的客户端
        selected_clients = self._select_clients()
        print(f"\nRound {round_idx + 1}: Training {len(selected_clients)} clients...")

        # 2. 分发个性化模型
        for client in selected_clients:
            task_model = self.server.get_task_model(client.task_id)
            if task_model:
                client.receive_model(task_model)

        # 3. 本地训练并收集更新
        client_updates = {}
        for idx, client in enumerate(selected_clients):
            if (idx + 1) % 20 == 0 or idx == 0:
                print(f"  Training client {idx + 1}/{len(selected_clients)}...")

            updated_params = client.local_train(
                num_epochs=self.local_epochs,
                learning_rate=self.learning_rate
            )

            client_updates[client.task_id] = updated_params

        # 4. MAS聚合
        self.server.aggregate_models(client_updates, round_idx)

        # 5. 评估
        metrics = self._evaluate_clients()

        # 打印分组信息(每5轮)
        if (round_idx + 1) % 5 == 0:
            groups = self.server.get_task_groups()
            print(f"  [MAS] Current task groups: {groups}")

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
