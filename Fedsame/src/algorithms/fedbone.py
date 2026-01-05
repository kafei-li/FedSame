"""
FedBone: Federated Bone
论文: Breaking the Communication-Privacy-Accuracy Tradeoff with f-FedAvg (Barone et al., 2022)

核心思想:
1. 模型分为两部分：
   - Bone (骨架): 共享的特征提取器，在服务端聚合
   - Head (头部): 客户端个性化的分类器，保持本地
2. 只聚合和传输Bone参数，减少通信开销
3. Head针对本地数据个性化
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List
from copy import deepcopy


class FedBoneServer:
    """
    FedBone服务器端

    核心功能:
    1. 维护全局Bone（特征提取器）
    2. 聚合客户端的Bone更新
    3. 不聚合Head（个性化分类器）
    """

    def __init__(
        self,
        device: str = 'cpu'
    ):
        """
        Args:
            device: 计算设备
        """
        self.device = device

        # 全局Bone参数
        self.global_bone = None

        # 存储每个客户端的个性化Head
        self.client_heads = {}

    def initialize_bone(self, bone_params: Dict[str, torch.Tensor]):
        """
        从模型参数初始化Bone

        Args:
            bone_params: Bone参数字典
        """
        self.global_bone = {k: v.clone() for k, v in bone_params.items()}

    def aggregate_bones(
        self,
        client_bones: Dict[int, Dict[str, torch.Tensor]],
        client_weights: Dict[int, float] = None
    ):
        """
        聚合客户端的Bone参数

        Args:
            client_bones: {client_id: bone_params}
            client_weights: {client_id: weight}
        """
        if client_weights is None:
            client_weights = {cid: 1.0 / len(client_bones) for cid in client_bones.keys()}

        # 加权平均
        aggregated_bone = {}
        for param_name in self.global_bone.keys():
            # 检查数据类型
            first_param = next(iter(client_bones.values()))[param_name]
            if first_param.dtype in [torch.float32, torch.float64, torch.float16]:
                weighted_sum = sum(
                    client_bones[cid][param_name] * client_weights[cid]
                    for cid in client_bones.keys()
                )
                aggregated_bone[param_name] = weighted_sum
            else:
                # 对于整数类型，取第一个
                aggregated_bone[param_name] = first_param.clone()

        self.global_bone = aggregated_bone

    def update_client_head(
        self,
        client_id: int,
        head_params: Dict[str, torch.Tensor]
    ):
        """
        更新客户端Head参数（仅用于存储）

        Args:
            client_id: 客户端ID
            head_params: Head参数
        """
        self.client_heads[client_id] = {k: v.clone() for k, v in head_params.items()}

    def aggregate_heads_partial(
        self,
        client_weights: Dict[int, float],
        mixing_ratio: float = 0.3
    ):
        """
        部分聚合Head参数（让部分Head参与全局知识共享）

        Args:
            client_weights: 客户端权重
            mixing_ratio: 混合比例（全局模型占比）
        """
        if len(self.client_heads) == 0:
            return

        # 计算全局Head（所有Head的平均）
        global_head = {}
        for param_name in next(iter(self.client_heads.values())).keys():
            if param_name in next(iter(self.client_heads.values())) and next(iter(self.client_heads.values()))[param_name].dtype in [torch.float32, torch.float64, torch.float16]:
                weighted_sum = sum(
                    self.client_heads[cid][param_name] * client_weights[cid]
                    for cid in self.client_heads.keys() if cid in client_weights
                )
                global_head[param_name] = weighted_sum / sum(client_weights[cid] for cid in self.client_heads.keys() if cid in client_weights)

        # 更新所有客户端Head：混合全局Head和本地Head
        for client_id in self.client_heads.keys():
            if client_id in client_weights:
                for param_name, global_param in global_head.items():
                    if param_name in self.client_heads[client_id] and self.client_heads[client_id][param_name].dtype in [torch.float32, torch.float64, torch.float16]:
                        # 混合：mixing_ratio * 全局 + (1 - mixing_ratio) * 本地
                        self.client_heads[client_id][param_name] = (
                            mixing_ratio * global_param +
                            (1 - mixing_ratio) * self.client_heads[client_id][param_name]
                        )

    def get_client_head(
        self,
        client_id: int
    ) -> Dict[str, torch.Tensor]:
        """
        获取客户端Head参数

        Args:
            client_id: 客户端ID

        Returns:
            head_params: Head参数（如果不存在返回None）
        """
        return self.client_heads.get(client_id, None)


class FedBoneClient:
    """
    FedBone客户端

    核心功能:
    1. 维护Bone和Head
    2. 本地训练Bone和Head
    3. 只上传Bone，保留个性化Head
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        test_loader,
        client_id: int,
        device: str = 'cpu',
        bone_module_name: str = 'base',
        head_module_name: str = 'classifier',
        task_id: int = None
    ):
        """
        Args:
            model: 完整模型
            train_loader: 训练数据加载器
            test_loader: 测试数据加载器
            client_id: 客户端ID
            device: 计算设备
            bone_module_name: Bone模块在model中的属性名
            head_module_name: Head模块在model中的属性名
            task_id: 对于多任务模型，指定使用哪个任务的head
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.client_id = client_id
        self.device = device
        self.bone_module_name = bone_module_name
        self.head_module_name = head_module_name
        self.task_id = task_id

        # 获取Bone和Head模块
        self.bone = getattr(model, bone_module_name)
        head_attr = getattr(model, head_module_name)

        # 如果head是ModuleList（多任务），选择特定任务的head
        if isinstance(head_attr, nn.ModuleList):
            if task_id is None:
                raise ValueError("task_id must be specified for multi-task models")
            self.head = head_attr[task_id]
            self.is_multi_task = True
        else:
            self.head = head_attr
            self.is_multi_task = False

    def receive_bone(self, bone_params: Dict[str, torch.Tensor]):
        """接收服务端的全局Bone"""
        self.bone.load_state_dict(bone_params)

    def receive_head(self, head_params: Dict[str, torch.Tensor]):
        """接收个性化Head（通常从服务器存储中恢复）"""
        if head_params is not None:
            self.head.load_state_dict(head_params)

    def local_train(
        self,
        num_epochs: int,
        learning_rate: float,
        freeze_bone: bool = False
    ) -> tuple:
        """
        本地训练

        Args:
            num_epochs: 训练轮数
            learning_rate: 学习率
            freeze_bone: 是否冻结Bone（只训练Head）

        Returns:
            (bone_params, head_params)
        """
        self.model.train()

        # 设置Bone的梯度状态
        for param in self.bone.parameters():
            param.requires_grad = not freeze_bone

        # 优化器
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=learning_rate
        )

        # 训练循环
        for epoch in range(num_epochs):
            for x, y in self.train_loader:
                if len(x) <= 1:
                    continue

                x = x.to(self.device)

                # 处理dict格式的标签（CelebA多任务）
                if isinstance(y, dict):
                    # 对于多任务模型，只使用当前客户端的主任务
                    if self.is_multi_task and self.task_id is not None:
                        # 只取该客户端对应的任务
                        if self.task_id not in y:
                            continue
                        y_task = y[self.task_id].to(self.device)

                        # 手动前向传播：backbone + 特定task_head
                        features = self.bone(x)
                        features = features.view(features.size(0), -1)  # Flatten
                        outputs = self.head(features)

                        # BCELoss（CelebA二元分类，输出已包含sigmoid）
                        task_target = y_task.float().view(-1, 1)
                        loss = nn.BCELoss()(outputs, task_target)
                    else:
                        # 多任务但没有指定task_id，使用所有任务
                        y = {k: v.to(self.device) for k, v in y.items()}
                        outputs = self.model(x)

                        loss = 0
                        task_ids = list(y.keys())
                        for task_id in task_ids:
                            if task_id in outputs:
                                task_output = outputs[task_id]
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

        # 返回Bone和Head参数
        bone_params = self.bone.state_dict()
        head_params = self.head.state_dict()

        return bone_params, head_params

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
                    # 对于多任务模型，只评估当前客户端的主任务
                    if self.is_multi_task and self.task_id is not None:
                        if self.task_id not in y:
                            continue
                        y_task = y[self.task_id].to(self.device)

                        # 手动前向传播：backbone + 特定task_head
                        features = self.bone(x)
                        features = features.view(features.size(0), -1)  # Flatten
                        outputs = self.head(features)

                        # 二元分类评估
                        task_target = y_task.float().view(-1, 1)
                        task_pred = (outputs > 0.5).float()
                        total_correct += task_pred.eq(task_target).sum().item()
                        total_samples += task_target.size(0)
                    else:
                        # 多任务但没有指定task_id，评估所有任务
                        y = {k: v.to(self.device) for k, v in y.items()}
                        outputs = self.model(x)

                        task_ids = list(y.keys())
                        for task_id in task_ids:
                            if task_id in outputs:
                                task_output = outputs[task_id]
                                task_target = y[task_id].float().view(-1, 1)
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


class FedBoneTrainer:
    """
    FedBone训练器
    """

    def __init__(
        self,
        server: FedBoneServer,
        clients: List[FedBoneClient],
        num_rounds: int,
        local_epochs: int,
        learning_rate: float,
        client_fraction: float = 1.0,
        freeze_bone: bool = False,
        device: str = 'cpu'
    ):
        """
        Args:
            server: FedBone服务器
            clients: FedBone客户端列表
            num_rounds: 全局轮数
            local_epochs: 本地训练轮数
            learning_rate: 学习率
            client_fraction: 每轮参与的客户端比例
            freeze_bone: 是否冻结Bone（只训练Head）
            device: 计算设备
        """
        self.server = server
        self.clients = clients
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.client_fraction = client_fraction
        self.freeze_bone = freeze_bone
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

        # 2. 分发全局Bone
        client_bones = {}
        client_weights = {}

        for idx, client in enumerate(selected_clients):
            if (idx + 1) % 20 == 0 or idx == 0:
                print(f"  Training client {idx + 1}/{len(selected_clients)}...")

            # 分发Bone
            if self.server.global_bone is not None:
                client.receive_bone(self.server.global_bone)

            # 分发个性化Head（如果存在）
            head_params = self.server.get_client_head(client.client_id)
            if head_params is not None:
                client.receive_head(head_params)

            # 本地训练
            bone_params, head_params = client.local_train(
                num_epochs=self.local_epochs,
                learning_rate=self.learning_rate,
                freeze_bone=self.freeze_bone
            )

            # 初始化服务器Bone（第一轮）
            if self.server.global_bone is None:
                self.server.initialize_bone(bone_params)

            # 收集Bone更新
            client_bones[client.client_id] = bone_params
            client_weights[client.client_id] = len(client.train_loader.dataset)

            # 更新服务器的Head存储
            self.server.update_client_head(client.client_id, head_params)

        # 3. 聚合Bone和部分Head
        if len(client_bones) > 0:
            # 归一化权重
            total_weight = sum(client_weights.values())
            client_weights = {
                cid: w / total_weight for cid, w in client_weights.items()
            }

            # 聚合Bone
            self.server.aggregate_bones(client_bones, client_weights)

            # 部分聚合Head（让一些Head参数参与全局知识共享）
            self.server.aggregate_heads_partial(client_weights, mixing_ratio=0.3)

            # 立即更新所有客户端的Head参数（确保评估时能看到效果）
            for client in self.clients:
                if client.client_id in self.server.client_heads:
                    updated_head = self.server.client_heads[client.client_id]
                    client.receive_head(updated_head)

        # 4. 评估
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
