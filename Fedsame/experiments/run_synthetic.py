"""
FedSame合成数据集实验主脚本
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from torch.utils.data import DataLoader, random_split
import argparse
from datetime import datetime

from src.data.synthetic_generator import (
    SyntheticDataGenerator,
    SyntheticDataset,
    load_synthetic_data
)
from src.models.cnn_synthetic import SimpleCNN
from src.federated.client import Client
from src.algorithms.fedsame import FedSameServer, FedSameTrainer
from src.utils.metrics import (
    MetricsTracker,
    cosine_similarity_matrices,
    compute_gini_coefficient,
    plot_similarity_heatmap,
    plot_similarity_evolution,
    plot_accuracy_comparison
)
from src.utils.config import load_config, save_config


def setup_experiment(config):
    """
    设置实验环境

    Args:
        config: 配置对象

    Returns:
        exp_dir: 实验输出目录
    """
    # 创建实验目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{config.output.exp_name}_{timestamp}"
    exp_dir = os.path.join(config.output.save_dir, exp_name)

    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "plots"), exist_ok=True)

    # 保存配置
    save_config(config, os.path.join(exp_dir, "config.yaml"))

    print(f"✓ Experiment directory: {exp_dir}")

    return exp_dir


def generate_or_load_data(config, data_dir="data/synthetic"):
    """
    生成或加载合成数据

    Args:
        config: 配置对象
        data_dir: 数据目录

    Returns:
        client_data: 客户端数据字典
        meta_info: 元信息字典
    """
    if os.path.exists(os.path.join(data_dir, "meta_info.pkl")):
        print(f"✓ Loading existing synthetic data from {data_dir}")
        client_data, meta_info = load_synthetic_data(data_dir)
    else:
        print(f"✓ Generating new synthetic data...")
        generator = SyntheticDataGenerator(
            num_tasks=config.data.num_tasks,
            num_clients=config.data.num_clients,
            samples_per_client=config.data.samples_per_client,
            input_dim=config.data.input_dim,
            num_classes=config.data.num_classes,
            alpha_dirichlet=config.data.alpha_dirichlet,
            seed=config.data.seed
        )
        generator.save_data(data_dir)
        client_data, meta_info = load_synthetic_data(data_dir)

    print(f"  - Num tasks: {meta_info['num_tasks']}")
    print(f"  - Num clients: {meta_info['num_clients']}")
    print(f"  - Ω_true shape: {meta_info['omega_true'].shape}")

    return client_data, meta_info


def create_clients(client_data, meta_info, config, device):
    """
    创建客户端

    Args:
        client_data: 客户端数据字典
        meta_info: 元信息字典
        config: 配置对象
        device: 计算设备

    Returns:
        clients: 客户端列表
    """
    clients = []

    for client_id in range(meta_info['num_clients']):
        # 获取客户端数据
        data = client_data[client_id]
        X = data['X']
        y = data['y']
        task_id = data['task_id']

        # 划分训练集和测试集
        dataset = SyntheticDataset(X, y)
        test_size = int(len(dataset) * config.data.test_split)
        train_size = len(dataset) - test_size

        train_dataset, test_dataset = random_split(
            dataset,
            [train_size, test_size],
            generator=torch.Generator().manual_seed(config.data.seed)
        )

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.training.batch_size,
            shuffle=True
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.training.batch_size,
            shuffle=False
        )

        # 创建模型
        model = SimpleCNN(
            input_dim=config.data.input_dim,
            num_classes=config.data.num_classes,
            hidden_dim=config.model.hidden_dim
        )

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

    print(f"✓ Created {len(clients)} clients")

    return clients


def train_fedsame(config, clients, omega_true, exp_dir):
    """
    训练FedSame

    Args:
        config: 配置对象
        clients: 客户端列表
        omega_true: 真实相似度矩阵
        exp_dir: 实验目录

    Returns:
        metrics_tracker: 指标追踪器
        server: FedSame服务器
    """
    device = config.device if torch.cuda.is_available() else 'cpu'
    print(f"✓ Using device: {device}")

    # 创建服务器
    server = FedSameServer(
        num_tasks=config.data.num_tasks,
        alpha_prior=config.fedsame.alpha_prior,
        beta_prior=config.fedsame.beta_prior,
        observation_impact=config.fedsame.observation_impact,
        epsilon=config.fedsame.epsilon,
        device=device
    )

    # 创建训练器
    trainer = FedSameTrainer(
        server=server,
        clients=clients,
        num_rounds=config.training.num_rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        client_fraction=config.training.client_fraction,
        device=device
    )

    # 指标追踪器
    metrics_tracker = MetricsTracker()

    print(f"\n{'='*60}")
    print(f"Starting FedSame Training")
    print(f"{'='*60}\n")

    # 训练循环
    for round_idx in range(config.training.num_rounds):
        # 执行一轮训练
        round_metrics = trainer.train_round(round_idx)

        # 计算与Ω_true的余弦相似度
        omega_pred = server.get_similarity_matrix()
        cos_sim = cosine_similarity_matrices(omega_pred, omega_true)
        round_metrics['cosine_similarity'] = cos_sim

        # 计算基尼系数
        client_accuracies = []
        for client in clients:
            eval_metrics = client.evaluate()
            client_accuracies.append(eval_metrics['accuracy'])
        gini = compute_gini_coefficient(client_accuracies)
        round_metrics['gini_coefficient'] = gini

        # 更新指标
        metrics_tracker.update(round_idx, round_metrics)

        # 日志输出
        if (round_idx + 1) % config.output.log_frequency == 0:
            print(f"Round [{round_idx+1}/{config.training.num_rounds}]")
            print(f"  Overall Acc: {round_metrics['overall_accuracy']:.4f}")
            print(f"  Cosine Sim (Ω vs Ω_true): {cos_sim:.4f}")
            print(f"  Gini Coefficient: {gini:.4f}")

            # 打印各任务准确率
            for task_id, task_metric in round_metrics['task_metrics'].items():
                print(f"  Task {task_id} Acc: {task_metric['accuracy']:.4f}")

        # 保存热力图
        if config.evaluation.save_heatmaps and (round_idx + 1) % config.evaluation.eval_frequency == 0:
            heatmap_path = os.path.join(exp_dir, "plots", f"omega_round_{round_idx+1}.png")
            plot_similarity_heatmap(
                omega_pred,
                title=f"Task Similarity Matrix (Round {round_idx+1})",
                save_path=heatmap_path
            )

        # 保存模型
        if config.output.save_model and (round_idx + 1) % config.output.save_frequency == 0:
            model_path = os.path.join(exp_dir, "models", f"server_round_{round_idx+1}.npy")
            server.save_state(model_path)

    # 最终结果
    print(f"\n{'='*60}")
    print(f"Training Completed!")
    print(f"{'='*60}\n")

    final_metrics = metrics_tracker.get_final_metrics()
    print("Final Metrics:")
    print(f"  Final Accuracy: {final_metrics['final_accuracy']:.4f}")
    print(f"  Best Accuracy: {final_metrics['best_accuracy']:.4f}")
    print(f"  Final Cosine Similarity: {final_metrics['final_cosine_similarity']:.4f}")
    print(f"  Final Gini Coefficient: {final_metrics['final_gini']:.4f}")

    # 打印最终Ω矩阵
    final_omega = server.get_similarity_matrix()
    print(f"\nFinal Ω matrix:")
    print(final_omega)

    print(f"\nTrue Ω matrix:")
    print(omega_true)

    # 保存最终结果
    metrics_tracker.save(os.path.join(exp_dir, "metrics.npy"))
    server.save_state(os.path.join(exp_dir, "final_server.npy"))

    # 生成最终图表
    if config.evaluation.save_plots:
        # 相似度热力图对比
        plot_similarity_heatmap(
            final_omega,
            title="Final Predicted Task Similarity",
            save_path=os.path.join(exp_dir, "plots", "final_omega_pred.png")
        )
        plot_similarity_heatmap(
            omega_true,
            title="True Task Similarity",
            save_path=os.path.join(exp_dir, "plots", "omega_true.png")
        )

        # 相似度演化曲线
        plot_similarity_evolution(
            server.get_similarity_history(),
            omega_true=omega_true,
            save_path=os.path.join(exp_dir, "plots", "similarity_evolution.png")
        )

        # 准确率曲线
        plot_accuracy_comparison(
            {'FedSame': metrics_tracker.history['overall_accuracy']},
            save_path=os.path.join(exp_dir, "plots", "accuracy_curve.png")
        )

    return metrics_tracker, server


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="FedSame Synthetic Dataset Experiment")
    parser.add_argument(
        '--config',
        type=str,
        default='configs/synthetic.yaml',
        help='Path to config file'
    )
    args = parser.parse_args()

    # 加载配置
    print(f"Loading config from {args.config}")
    config = load_config(args.config)

    # 设置随机种子
    torch.manual_seed(config.data.seed)
    np.random.seed(config.data.seed)

    # 设置实验
    exp_dir = setup_experiment(config)

    # 生成或加载数据
    client_data, meta_info = generate_or_load_data(config)

    # 创建客户端
    device = config.device if torch.cuda.is_available() else 'cpu'
    clients = create_clients(client_data, meta_info, config, device)

    # 训练FedSame
    omega_true = meta_info['omega_true']
    metrics_tracker, server = train_fedsame(config, clients, omega_true, exp_dir)

    print(f"\n✓ Experiment completed successfully!")
    print(f"✓ Results saved to: {exp_dir}")


if __name__ == "__main__":
    main()
