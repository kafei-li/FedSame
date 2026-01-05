"""
FedEM: Federated Expectation-Maximization
论文: Federated Multi-Task Learning under a Mixture of Distributions (Marfoq et al., 2021)

核心思想:
1. 每个客户端维护多个learner（局部模型）
2. 使用EM算法：
   - E-step: 更新样本权重（每个样本属于每个learner的概率）
   - M-step: 基于加权样本更新learner参数
3. 服务端聚合所有客户端的learner
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple
from copy import deepcopy


class FedEMServer:
    """
    FedEM服务器端

    核心功能:
    1. 维护多个全局learner
    2. 聚合所有客户端的learner参数
    3. 分发全局learner给客户端
    """

    def __init__(
        self,
        num_learners: int = 3,
        device: str = 'cpu'
    ):
        """
        Args:
            num_learners: learner数量
            device: 计算设备
        """
        self.num_learners = num_learners
        self.device = device

        # 存储全局learner参数
        self.global_learners = [None] * num_learners

    def aggregate_learners(
        self,
        client_learners: List[List[Dict[str, torch.Tensor]]],
        client_weights: List[float] = None
    ):
        """
        聚合所有客户端的learner参数

        Args:
            client_learners: 客户端learner列表 [[learner1, learner2, ...], ...]
            client_weights: 客户端权重（按数据量加权）
        """
        if client_weights is None:
            client_weights = [1.0 / len(client_learners)] * len(client_learners)

        # 对每个learner分别聚合
        for learner_idx in range(self.num_learners):
            aggregated_params = {}

            # 收集所有客户端的该learner参数
            learner_params_list = [
                client_learners[client_idx][learner_idx]
                for client_idx in range(len(client_learners))
            ]

            # 加权平均
            for param_name in learner_params_list[0].keys():
                # 检查数据类型
                first_param = learner_params_list[0][param_name]
                if first_param.dtype in [torch.float32, torch.float64, torch.float16]:
                    weighted_sum = sum(
                        learner_params_list[i][param_name] * client_weights[i]
                        for i in range(len(client_learners))
                    )
                    aggregated_params[param_name] = weighted_sum
                else:
                    # 对于整数类型，取第一个
                    aggregated_params[param_name] = first_param.clone()

            self.global_learners[learner_idx] = aggregated_params

    def get_global_learners(self) -> List[Dict[str, torch.Tensor]]:
        """获取全局learner参数"""
        return deepcopy(self.global_learners)


class FedEMClient:
    """
    FedEM客户端

    核心功能:
    1. 维护多个learner
    2. E-step: 更新样本对learner的分配概率
    3. M-step: 基于加权样本训练learner
    """

    def __init__(
        self,
        model: nn.Module,
        num_learners: int,
        train_loader,
        test_loader,
        device: str = 'cpu',
        client_id: int = 0
    ):
        self.num_learners = num_learners
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.client_id = client_id

        # 初始化多个learner（深拷贝模型）
        self.learners = [deepcopy(model).to(device) for _ in range(num_learners)]

        # learner权重（混合系数）
        self.learner_weights = torch.ones(num_learners) / num_learners

        # 样本权重矩阵 [num_samples, num_learners]
        self.data_sample_weights = None

    def receive_learners(self, global_learners: List[Dict[str, torch.Tensor]]):
        """接收服务端的全局learner"""
        for idx, learner in enumerate(self.learners):
            learner.load_state_dict(global_learners[idx])

    def e_step(self):
        """
        E-step: 更新样本权重（batch处理版本，避免OOM）

        计算每个样本属于每个learner的后验概率
        p(z=k|x) ∝ π_k * p(x|learner_k)
        """
        # 首先统计总样本数
        total_samples = 0
        for x, y in self.train_loader:
            total_samples += len(x)

        # 初始化损失矩阵
        all_losses = torch.zeros(total_samples, self.num_learners, device='cpu')  # 先在CPU上

        # 批处理计算每个learner的损失
        sample_idx = 0
        for x, y in self.train_loader:
            x = x.to(self.device)

            # 处理标签
            if isinstance(y, dict):
                first_task = list(y.keys())[0]
                y = y[first_task].to(self.device)
            else:
                y = y.to(self.device)

            batch_size = len(x)

            # 对每个learner计算损失
            for learner_idx, learner in enumerate(self.learners):
                learner.eval()
                with torch.no_grad():
                    outputs = learner(x)
                    # 如果是多任务输出，取第一个任务
                    if isinstance(outputs, dict):
                        first_task_out = list(outputs.keys())[0]
                        outputs = outputs[first_task_out]

                    # 判断是二元分类还是多类分类
                    if outputs.shape[1] == 1:
                        # CelebA二元分类：使用BCELoss
                        targets = y.float().view(-1, 1)
                        losses = nn.functional.binary_cross_entropy(
                            outputs, targets, reduction='none'
                        ).squeeze()
                    else:
                        # 多类分类：使用CrossEntropyLoss
                        losses = nn.functional.cross_entropy(
                            outputs, y, reduction='none'
                        )

                    # 保存到CPU避免GPU内存累积
                    all_losses[sample_idx:sample_idx+batch_size, learner_idx] = losses.cpu()

            sample_idx += batch_size

        # 将损失矩阵移到GPU计算后验概率
        all_losses = all_losses.to(self.device)

        # 计算后验概率: softmax(log(π_k) - loss_k)
        # 损失越小，概率越大
        log_weights = torch.log(self.learner_weights + 1e-8).to(self.device)
        log_probs = log_weights.unsqueeze(0) - all_losses
        self.data_sample_weights = torch.softmax(log_probs, dim=1)

        # 更新learner权重（混合系数）
        self.learner_weights = self.data_sample_weights.mean(dim=0).cpu()

    def m_step(
        self,
        num_epochs: int,
        learning_rate: float
    ):
        """
        M-step: 基于加权样本训练learner

        最小化加权损失: Σ_i Σ_k p(z=k|x_i) * loss_k(x_i)
        """
        # 收集所有训练样本（保持batch维度）
        all_data = []
        all_labels = []
        for x, y in self.train_loader:
            all_data.append(x)
            if isinstance(y, dict):
                # 对于dict标签，只取第一个任务
                first_task = list(y.keys())[0]
                all_labels.append(y[first_task])
            else:
                all_labels.append(y)
        all_data = torch.cat(all_data, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        # 为每个learner创建优化器
        optimizers = [
            torch.optim.SGD(learner.parameters(), lr=learning_rate)
            for learner in self.learners
        ]

        # 训练每个learner
        for epoch in range(num_epochs):
            # 打乱数据
            perm = torch.randperm(len(all_data))
            shuffled_data = all_data[perm].to(self.device)
            shuffled_labels = all_labels[perm].to(self.device)
            shuffled_weights = self.data_sample_weights[perm]

            # Mini-batch训练
            batch_size = self.train_loader.batch_size
            num_batches = (len(shuffled_data) + batch_size - 1) // batch_size

            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(shuffled_data))

                x_batch = shuffled_data[start_idx:end_idx]
                y_batch = shuffled_labels[start_idx:end_idx]
                w_batch = shuffled_weights[start_idx:end_idx]

                if len(x_batch) <= 1:
                    continue

                # 计算所有learner的输出和损失
                all_outputs = []
                for learner in self.learners:
                    learner.train()
                    outputs = learner(x_batch)
                    # 如果是多任务输出，取第一个任务
                    if isinstance(outputs, dict):
                        first_task = list(outputs.keys())[0]
                        outputs = outputs[first_task]
                    all_outputs.append(outputs)

                # 堆叠输出 [batch_size, output_dim, num_learners]
                all_outputs = torch.stack(all_outputs, dim=-1)

                # 计算每个learner的未归约损失
                if all_outputs.shape[1] == 1:
                    # CelebA二元分类：使用BCELoss
                    # all_outputs: [batch_size, 1, num_learners]
                    # y_batch: [batch_size]
                    y_expanded = y_batch.float().view(-1, 1, 1).expand(-1, 1, self.num_learners)
                    loss_per_learner = nn.functional.binary_cross_entropy(
                        all_outputs, y_expanded, reduction='none'
                    ).squeeze(1)  # [batch_size, num_learners]
                else:
                    # 多类分类：使用CrossEntropyLoss
                    y_expanded = y_batch.unsqueeze(1).expand(-1, self.num_learners)
                    loss_per_learner = nn.functional.cross_entropy(
                        all_outputs, y_expanded, reduction='none'
                    )

                # 加权损失
                weighted_loss = (loss_per_learner * w_batch).sum() / len(x_batch)

                # 更新所有learner
                for optimizer in optimizers:
                    optimizer.zero_grad()
                weighted_loss.backward()
                for optimizer in optimizers:
                    optimizer.step()

    def local_train(
        self,
        num_epochs: int,
        learning_rate: float
    ) -> List[Dict[str, torch.Tensor]]:
        """
        本地训练流程

        1. E-step: 更新样本权重
        2. M-step: 训练learner

        Returns:
            learner参数列表
        """
        # E-step
        self.e_step()

        # M-step
        self.m_step(num_epochs, learning_rate)

        # 返回learner参数
        return [learner.state_dict() for learner in self.learners]

    def evaluate(self) -> Dict:
        """
        评估模型（使用加权ensemble）

        Returns:
            metrics: {'correct': int, 'total': int, 'accuracy': float}
        """
        total_correct = 0
        total_samples = 0

        for learner in self.learners:
            learner.eval()

        with torch.no_grad():
            for x, y in self.test_loader:
                x = x.to(self.device)

                # 处理dict格式的标签（CelebA多任务）
                is_multi_task = isinstance(y, dict)
                if is_multi_task:
                    y = {k: v.to(self.device) for k, v in y.items()}
                    task_ids = list(y.keys())
                else:
                    y = y.to(self.device)

                # 获取所有learner的输出
                all_outputs = []
                for learner in self.learners:
                    outputs = learner(x)
                    # 如果是多任务输出，取第一个任务
                    if isinstance(outputs, dict):
                        first_task_out = list(outputs.keys())[0]
                        outputs = outputs[first_task_out]
                    all_outputs.append(outputs)

                # 加权ensemble
                all_outputs = torch.stack(all_outputs, dim=-1)  # [batch, output_dim, learners]
                weights = self.learner_weights.to(self.device).unsqueeze(0).unsqueeze(0)
                ensemble_outputs = (all_outputs * weights).sum(dim=-1)

                # 预测
                if is_multi_task:
                    # CelebA二元分类：>0.5为正例
                    first_task = task_ids[0]
                    task_target = y[first_task].float().view(-1, 1)
                    pred = (ensemble_outputs > 0.5).float()
                    total_correct += pred.eq(task_target).sum().item()
                    total_samples += task_target.size(0)
                else:
                    # 多类分类
                    pred = ensemble_outputs.argmax(dim=1)
                    total_correct += (pred == y).sum().item()
                    total_samples += len(y)

        accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        return {
            'correct': total_correct,
            'total': total_samples,
            'accuracy': accuracy
        }


class FedEMTrainer:
    """
    FedEM训练器
    """

    def __init__(
        self,
        server: FedEMServer,
        clients: List[FedEMClient],
        num_rounds: int,
        local_epochs: int,
        learning_rate: float,
        client_fraction: float = 1.0,
        device: str = 'cpu'
    ):
        self.server = server
        self.clients = clients
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.client_fraction = client_fraction
        self.device = device

    def train_round(self, round_idx: int) -> Dict:
        """
        执行一轮训练
        """
        # 1. 选择参与的客户端
        num_selected = max(1, int(len(self.clients) * self.client_fraction))
        selected_clients = np.random.choice(
            self.clients, num_selected, replace=False
        ).tolist()

        print(f"\nRound {round_idx + 1}: Training {len(selected_clients)} clients...")

        # 2. 分发全局learner
        global_learners = self.server.get_global_learners()
        if global_learners[0] is not None:
            for client in selected_clients:
                client.receive_learners(global_learners)

        # 3. 本地训练
        client_learners = []
        for idx, client in enumerate(selected_clients):
            if (idx + 1) % 20 == 0 or idx == 0:
                print(f"  Training client {idx + 1}/{len(selected_clients)}...")

            learner_params = client.local_train(
                num_epochs=self.local_epochs,
                learning_rate=self.learning_rate
            )
            client_learners.append(learner_params)

        # 4. 服务端聚合
        self.server.aggregate_learners(client_learners)

        # 5. 评估
        metrics = self._evaluate_clients()

        return metrics

    def _evaluate_clients(self) -> Dict:
        """评估所有客户端"""
        total_correct = 0
        total_samples = 0

        for client in self.clients:
            metrics = client.evaluate()
            total_correct += metrics['correct']
            total_samples += metrics['total']

        overall_accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        return {
            'overall_accuracy': overall_accuracy,
            'total_correct': total_correct,
            'total_samples': total_samples
        }
