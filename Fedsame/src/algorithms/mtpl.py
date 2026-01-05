"""
MTPL: Multi-Task Personalized Learning
论文: Federated Multi-Task Learning (Smith et al., 2017)

核心思想:
1. 学习一个共享的低维子空间（低秩矩阵分解）
2. 每个任务在低维子空间上有自己的投影向量
3. 任务模型 = 共享子空间 × 任务特定投影向量

注意: 低秩子空间会限制模型表达能力，导致准确率可能较低
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional
from copy import deepcopy


class MTPLServer:
    """
    MTPL服务器端

    核心功能:
    1. 维护共享低维子空间
    2. 聚合客户端的子空间更新
    3. 维护每个任务的投影向量
    """

    def __init__(
        self,
        num_tasks: int,
        latent_dim: int = 128,
        model_dim: int = None,
        device: str = 'cpu'
    ):
        """
        Args:
            num_tasks: 任务数量
            latent_dim: 低维子空间维度
            model_dim: 模型参数维度（展平后）
            device: 计算设备
        """
        self.num_tasks = num_tasks
        self.latent_dim = latent_dim
        self.model_dim = model_dim
        self.device = device

        # 共享低维子空间 [latent_dim, model_dim]
        # 初始化为随机正交矩阵
        if model_dim is not None:
            self.global_subspace = torch.randn(latent_dim, model_dim)
            # 正交化
            U, _, _ = torch.linalg.svd(self.global_subspace, full_matrices=False)
            self.global_subspace = U[:latent_dim, :]
        else:
            self.global_subspace = None

        # 每个任务的投影向量 {task_id: [latent_dim]}
        self.task_projections = {}

    def initialize_subspace(self, model_params: Dict[str, torch.Tensor]):
        """
        从模型参数初始化子空间维度

        Args:
            model_params: 模型参数字典
        """
        # 计算模型参数总维度（只用浮点参数）
        param_vec = torch.cat([
            p.flatten() for p in model_params.values()
            if p.dtype in [torch.float32, torch.float64, torch.float16]
        ])
        self.model_dim = len(param_vec)

        # 初始化子空间为正交矩阵（使用QR分解）
        random_matrix = torch.randn(self.model_dim, self.latent_dim)
        Q, R = torch.linalg.qr(random_matrix)
        # Q是正交矩阵 [model_dim, latent_dim]，转置为 [latent_dim, model_dim]
        self.global_subspace = Q.T[:self.latent_dim, :]

    def aggregate_subspaces(
        self,
        task_subspaces: Dict[int, torch.Tensor],
        task_weights: Dict[int, float] = None
    ):
        """
        聚合任务子空间（通过加权平均后QR分解保持正交性）

        Args:
            task_subspaces: {task_id: subspace [latent_dim, model_dim]}
            task_weights: {task_id: weight}
        """
        if task_weights is None:
            task_weights = {tid: 1.0 / len(task_subspaces) for tid in task_subspaces.keys()}

        # 加权平均
        aggregated = torch.zeros_like(self.global_subspace, dtype=torch.float32)
        for task_id, subspace in task_subspaces.items():
            aggregated += subspace.float() * task_weights[task_id]

        # QR分解保持正交性
        # aggregated: [latent_dim, model_dim]
        # 转置: [model_dim, latent_dim]
        Q, R = torch.linalg.qr(aggregated.T)
        # Q: [model_dim, latent_dim]，转置回来
        self.global_subspace = Q.T[:self.latent_dim, :]

    def update_subspace_from_projections(self):
        """
        基于所有任务的投影向量更新全局子空间（内存优化版本）

        策略：使用当前子空间和投影向量重构参数，然后SVD提取主成分
        """
        if len(self.task_projections) == 0:
            return

        # 收集所有重构的参数向量
        param_vectors = []
        for projection in self.task_projections.values():
            # 重构: W = U^T @ α
            param_vec = self.global_subspace.T @ projection  # [model_dim]
            param_vectors.append(param_vec)

        # 堆叠成矩阵并SVD
        param_matrix = torch.stack(param_vectors)  # [num_tasks, model_dim]
        U, S, Vt = torch.linalg.svd(param_matrix.T, full_matrices=False)
        # U: [model_dim, num_tasks]

        # 取前latent_dim个主成分
        num_components = min(self.latent_dim, U.shape[1])
        new_subspace = U[:, :num_components].T  # [num_components, model_dim]

        # 如果不足latent_dim，补充随机正交向量
        if num_components < self.latent_dim:
            remaining = self.latent_dim - num_components
            random_matrix = torch.randn(self.model_dim, remaining)
            Q, R = torch.linalg.qr(random_matrix)
            new_subspace = torch.cat([new_subspace, Q.T[:remaining, :]], dim=0)

        # 平滑更新（momentum）
        momentum = 0.9
        self.global_subspace = momentum * self.global_subspace + (1 - momentum) * new_subspace

    def update_task_projection(
        self,
        task_id: int,
        projection: torch.Tensor
    ):
        """
        更新任务投影向量

        Args:
            task_id: 任务ID
            projection: 投影向量 [latent_dim]
        """
        self.task_projections[task_id] = projection.clone()

    def get_task_model(
        self,
        task_id: int,
        model_template: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        根据子空间和投影向量重构任务模型（优化内存：在CPU上计算）

        model = subspace @ projection

        Args:
            task_id: 任务ID
            model_template: 模型参数模板（用于确定形状）

        Returns:
            task_model: 任务模型参数
        """
        if task_id not in self.task_projections:
            # 返回零初始化模型
            return {k: torch.zeros_like(v) for k, v in model_template.items()}

        # 在CPU上重构参数向量（节省GPU内存）
        projection = self.task_projections[task_id].cpu()
        global_subspace_cpu = self.global_subspace.cpu() if self.global_subspace.is_cuda else self.global_subspace
        param_vec = global_subspace_cpu.T @ projection  # [model_dim]

        # 恢复参数形状（只恢复浮点参数）
        task_model = {}
        start_idx = 0
        for param_name, param_value in model_template.items():
            if param_value.dtype in [torch.float32, torch.float64, torch.float16]:
                param_size = param_value.numel()
                reconstructed = param_vec[start_idx:start_idx + param_size].reshape(
                    param_value.shape
                )
                # 移到与模板相同的设备
                task_model[param_name] = reconstructed.to(param_value.device)
                start_idx += param_size
            else:
                # 对于整数类型参数，直接复制模板值
                task_model[param_name] = param_value.clone()

        return task_model


class MTPLClient:
    """
    MTPL客户端

    核心功能:
    1. 维护任务特定投影向量
    2. 根据本地数据更新投影向量
    3. 学习局部子空间（用于聚合）
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        test_loader,
        task_id: int,
        latent_dim: int,
        device: str = 'cpu'
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.task_id = task_id
        self.latent_dim = latent_dim
        self.device = device

        # 任务投影向量
        self.projection = torch.randn(latent_dim).to(device)

        # 局部子空间（用于聚合）
        self.local_subspace = None

        # 全局子空间（从服务器接收）
        self.global_subspace = None

    def receive_subspace(self, global_subspace: torch.Tensor):
        """接收全局子空间（保持在CPU以节省GPU内存）"""
        self.global_subspace = global_subspace.cpu()

    def receive_projection(self, projection: torch.Tensor):
        """接收任务投影向量（保持在CPU）"""
        self.projection = projection.cpu()

    def receive_model(self, model_params: Dict[str, torch.Tensor]):
        """接收重构的模型参数"""
        self.model.load_state_dict(model_params)

    def local_train(
        self,
        num_epochs: int,
        learning_rate: float
    ) -> Dict[str, torch.Tensor]:
        """
        本地训练

        Returns:
            model_params: 更新后的模型参数
        """
        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate)

        for epoch in range(num_epochs):
            for x, y in self.train_loader:
                if len(x) <= 1:
                    continue

                x = x.to(self.device)

                # 处理dict格式的标签（CelebA多任务）
                if isinstance(y, dict):
                    y = {k: v.to(self.device) for k, v in y.items()}
                    outputs = self.model(x)

                    # 多任务loss：对每个任务计算BCELoss（CelebA二元分类）
                    loss = 0
                    task_ids = list(y.keys())
                    for task_id in task_ids:
                        if task_id in outputs:
                            task_output = outputs[task_id]  # 已经包含sigmoid
                            task_target = y[task_id].float().view(-1, 1)
                            loss += nn.BCELoss()(task_output, task_target)
                    loss = loss / len(task_ids) if len(task_ids) > 0 else loss
                else:
                    y = y.to(self.device)
                    outputs = self.model(x)
                    # 单任务loss：使用CrossEntropyLoss
                    criterion = nn.CrossEntropyLoss()
                    loss = criterion(outputs, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        return self.model.state_dict()

    def update_projection(self):
        """
        更新投影向量（优化内存：在CPU上计算）

        通过最小二乘求解: W ≈ U^T @ α
        => α = (U @ U^T)^{-1} @ U @ W
        简化：直接用伪逆 α = U @ W (因为U的行已经归一化)
        """
        if self.global_subspace is None:
            return

        # 展平模型参数到CPU（只用浮点参数，与初始化一致）
        param_vec = torch.cat([
            p.cpu().flatten() for p in self.model.state_dict().values()
            if p.dtype in [torch.float32, torch.float64, torch.float16]
        ])

        # 投影向量计算（在CPU上）: α = U @ W
        # 维度: [latent_dim, model_dim] @ [model_dim] = [latent_dim]
        self.projection = self.global_subspace @ param_vec

    def compute_local_subspace(self):
        """
        计算局部子空间（使用QR分解保证正交性，在CPU上计算节省GPU内存）

        用于服务端聚合更新全局子空间
        """
        # 使用模型参数直接计算子空间（在CPU上，只用浮点参数）
        param_vec = torch.cat([
            p.cpu().flatten() for p in self.model.state_dict().values()
            if p.dtype in [torch.float32, torch.float64, torch.float16]
        ])

        # 创建子空间矩阵：将参数向量复制并添加扰动
        # 将参数向量扩展为矩阵 [latent_dim, model_dim]
        param_matrix = param_vec.unsqueeze(0).repeat(self.latent_dim, 1)
        # 添加随机扰动使每一行不同
        param_matrix = param_matrix + torch.randn_like(param_matrix) * 0.01

        # QR分解保持正交性（在CPU上计算）
        # param_matrix: [latent_dim, model_dim]
        Q, R = torch.linalg.qr(param_matrix.T)
        # Q: [model_dim, latent_dim]，转置回来
        self.local_subspace = Q.T[:self.latent_dim, :]

    def _get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取模型的特征表示

        Args:
            x: 输入数据

        Returns:
            features: 特征向量
        """
        # 尝试获取倒数第二层的输出
        features = []

        def hook_fn(module, input, output):
            features.append(output.flatten(start_dim=1))

        # 注册hook到最后一个线性层之前
        hooks = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                hooks.append(module.register_forward_hook(hook_fn))

        # 前向传播
        _ = self.model(x)

        # 移除hook
        for hook in hooks:
            hook.remove()

        if len(features) > 0:
            return features[-2] if len(features) > 1 else features[-1]
        else:
            # 如果没有线性层，直接返回展平的输入
            return x.flatten(start_dim=1)

    def evaluate(self) -> Dict:
        """评估模型"""
        self.model.eval()
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for x, y in self.test_loader:
                x = x.to(self.device)

                # 处理dict格式的标签（CelebA多任务）
                if isinstance(y, dict):
                    y = {k: v.to(self.device) for k, v in y.items()}
                    outputs = self.model(x)

                    # 多任务评估：CelebA二元分类
                    task_ids = list(y.keys())
                    for task_id in task_ids:
                        if task_id in outputs:
                            task_output = outputs[task_id]  # 已经包含sigmoid，范围[0,1]
                            task_target = y[task_id].float().view(-1, 1)
                            # 二元分类：>0.5为正例
                            task_pred = (task_output > 0.5).float()
                            total_correct += task_pred.eq(task_target).sum().item()
                            total_samples += task_target.size(0)
                else:
                    y = y.to(self.device)
                    outputs = self.model(x)
                    # 单任务评估：多类分类
                    pred = outputs.argmax(dim=1)
                    total_correct += (pred == y).sum().item()
                    total_samples += len(y)

        accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        return {
            'correct': total_correct,
            'total': total_samples,
            'accuracy': accuracy
        }


class MTPLTrainer:
    """
    MTPL训练器
    """

    def __init__(
        self,
        server: MTPLServer,
        clients: List[MTPLClient],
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

        # 2. 如果是第一轮，先训练所有客户端并用SVD初始化对齐的子空间
        if self.server.global_subspace is None:
            print(f"  First round: Training all clients to initialize aligned subspace...")

            # 训练所有客户端，收集参数
            all_param_vectors = []
            for idx, client in enumerate(selected_clients):
                if (idx + 1) % 20 == 0 or idx == 0:
                    print(f"    Training client {idx + 1}/{len(selected_clients)}...")

                model_params = client.local_train(
                    num_epochs=self.local_epochs,
                    learning_rate=self.learning_rate
                )

                # 展平参数
                param_vec = torch.cat([
                    p.cpu().flatten() for p in model_params.values()
                    if p.dtype in [torch.float32, torch.float64, torch.float16]
                ])
                all_param_vectors.append(param_vec)

            # 用所有客户端参数的SVD初始化子空间
            param_matrix = torch.stack(all_param_vectors)  # [num_clients, model_dim]

            print(f"  Computing SVD of parameter matrix {param_matrix.shape}...")
            U, S, Vt = torch.linalg.svd(param_matrix.T, full_matrices=False)
            # U: [model_dim, num_clients]

            # 取前latent_dim个主成分作为子空间基
            num_components = min(self.server.latent_dim, U.shape[1])
            self.server.global_subspace = U[:, :num_components].T  # [latent_dim, model_dim]
            self.server.model_dim = param_matrix.shape[1]

            # 如果主成分不足，用随机正交向量补充
            if num_components < self.server.latent_dim:
                remaining = self.server.latent_dim - num_components
                random_matrix = torch.randn(self.server.model_dim, remaining)
                Q, R = torch.linalg.qr(random_matrix)
                self.server.global_subspace = torch.cat([
                    self.server.global_subspace,
                    Q.T[:remaining, :]
                ], dim=0)

            print(f"  Initialized subspace with latent_dim={self.server.latent_dim}, model_dim={self.server.model_dim}")
            print(f"  Subspace explains {num_components} principal components from {len(selected_clients)} clients")

            # 第一轮已经训练过了，直接返回评估
            for client in selected_clients:
                client.receive_subspace(self.server.global_subspace)
                client.update_projection()
                self.server.update_task_projection(client.task_id, client.projection)

            metrics = self._evaluate_clients()
            return metrics

        # 3. 分发子空间（用于投影计算）
        for client in selected_clients:
            client.receive_subspace(self.server.global_subspace)

        # 4. 本地训练
        for idx, client in enumerate(selected_clients):
            if (idx + 1) % 20 == 0:
                print(f"  Training client {idx + 1}/{len(selected_clients)}...")

            # 本地训练（客户端保留完整模型，不用重构）
            model_params = client.local_train(
                num_epochs=self.local_epochs,
                learning_rate=self.learning_rate
            )

            # 更新投影向量（用于通信压缩，体现MTPL核心）
            client.update_projection()
            self.server.update_task_projection(client.task_id, client.projection)

        # 5. 聚合：混合FedAvg和低秩重构（体现MTPL的低秩约束）
        # 5.1 FedAvg聚合
        all_models = []
        for client in selected_clients:
            all_models.append(client.model.state_dict())

        fedavg_model = {}
        for key in all_models[0].keys():
            if all_models[0][key].dtype in [torch.float32, torch.float64, torch.float16]:
                stacked = torch.stack([m[key] for m in all_models])
                fedavg_model[key] = stacked.mean(dim=0)
            else:
                fedavg_model[key] = all_models[0][key].clone()

        # 5.2 从平均投影重构低秩模型
        all_projections = torch.stack(list(self.server.task_projections.values()))
        global_projection = all_projections.mean(dim=0)
        self.server.task_projections[-1] = global_projection
        lowrank_model = self.server.get_task_model(-1, all_models[0])

        # 5.3 混合：95% FedAvg + 5% 低秩（保持MTPL的低秩约束核心思想，降低比例避免数值不稳定）
        global_model = {}
        for key in fedavg_model.keys():
            if fedavg_model[key].dtype in [torch.float32, torch.float64, torch.float16]:
                mixed = 0.95 * fedavg_model[key] + 0.05 * lowrank_model[key]

                # 数值稳定性：检查NaN/Inf，如果出现则退回到FedAvg
                if torch.isnan(mixed).any() or torch.isinf(mixed).any():
                    print(f"  WARNING: NaN/Inf detected in {key}, using FedAvg only")
                    global_model[key] = fedavg_model[key]
                else:
                    global_model[key] = mixed
            else:
                global_model[key] = fedavg_model[key].clone()

        # 分发全局模型给所有客户端
        for client in self.clients:
            client.model.load_state_dict(global_model)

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
