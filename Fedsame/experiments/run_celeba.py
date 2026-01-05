"""
FedSame CelebA数据集实验主脚本
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import argparse
from datetime import datetime

from src.data.celeba_loader import CelebADataLoader, create_celeba_clients
from src.models.resnet_celeba import CelebAResNet
from src.algorithms.fedsame import FedSameServer, FedSameTrainer
from src.utils.metrics import (
    MetricsTracker,
    compute_gini_coefficient,
    plot_similarity_heatmap,
    plot_similarity_evolution,
    plot_accuracy_comparison
)
from src.utils.config import load_config, save_config


def setup_experiment(config):
    """设置实验环境"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{config.output.exp_name}_{timestamp}"
    exp_dir = os.path.join(config.output.save_dir, exp_name)

    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "plots"), exist_ok=True)

    save_config(config, os.path.join(exp_dir, "config.yaml"))
    print(f"✓ Experiment directory: {exp_dir}")

    return exp_dir


def train_fedsame(config, clients, exp_dir):
    """训练FedSame"""
    device = config.device if torch.cuda.is_available() else 'cpu'
    print(f"✓ Using device: {device}")

    # 获取任务数量
    num_tasks = config.data.num_tasks
    print(f"✓ Number of tasks: {num_tasks}")

    # 创建服务器
    server = FedSameServer(
        num_tasks=num_tasks,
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
    print(f"Starting FedSame Training on CelebA")
    print(f"{'='*60}\n")

    # 训练循环
    for round_idx in range(config.training.num_rounds):
        # 执行一轮训练
        round_metrics = trainer.train_round(round_idx)

        # 三层评估策略
        is_full_eval_round = (round_idx + 1) % config.evaluation.eval_frequency == 0
        is_final_round = (round_idx + 1) == config.training.num_rounds

        if is_full_eval_round or is_final_round:
            # 层次2/3: 完整评估（所有客户端，完整测试集）
            print(f"  [Full Evaluation]")
            client_accuracies = []
            for client in clients:
                eval_metrics = client.evaluate()
                client_accuracies.append(eval_metrics['accuracy'])
            gini = compute_gini_coefficient(client_accuracies)
        else:
            # 层次1: 快速评估（只评估参与训练的客户端，采样测试）
            client_accuracies = []
            participated_clients = trainer.get_participated_clients(round_idx)
            quick_eval_samples = getattr(config.evaluation, 'quick_eval_samples', 100)

            for client in participated_clients:
                # 快速评估：只用部分测试样本
                eval_metrics = client.evaluate_quick(num_samples=quick_eval_samples)
                client_accuracies.append(eval_metrics['accuracy'])
            gini = compute_gini_coefficient(client_accuracies) if len(client_accuracies) > 0 else 0.0

        round_metrics['gini_coefficient'] = gini

        # 更新指标
        metrics_tracker.update(round_idx, round_metrics)

        # 追踪best omega（基于模型准确率）
        if round_idx < 150 and round_idx > 20:
            current_accuracy = round_metrics['overall_accuracy']
            server.update_best_omega(current_accuracy, round_idx + 1)

        # 日志输出
        if (round_idx + 1) % config.output.log_frequency == 0:
            print(f"Round [{round_idx+1}/{config.training.num_rounds}]")
            print(f"  Overall Acc: {round_metrics['overall_accuracy']:.4f}")
            print(f"  Gini Coefficient: {gini:.4f}")

            # 打印部分任务准确率（CelebA有40个任务，只显示前5个）
            task_ids_to_show = list(round_metrics['task_metrics'].keys())[:5]
            for task_id in task_ids_to_show:
                task_metric = round_metrics['task_metrics'][task_id]
                print(f"  Task {task_id} Acc: {task_metric['accuracy']:.4f}")
            if len(round_metrics['task_metrics']) > 5:
                print(f"  ... (total {len(round_metrics['task_metrics'])} tasks)")

        # 保存热力图
        if config.evaluation.save_heatmaps and (round_idx + 1) % config.evaluation.eval_frequency == 0:
            omega_pred = server.get_similarity_matrix()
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

    # 使用best omega
    if server.best_omega is not None:
        server.use_best_omega()
        print(f"\n✓ Using best Ω matrix from Round {server.best_omega_round}")
        print(f"  (Best accuracy at that round: {server.best_omega_pearson:.4f})")

    # 最终结果
    print(f"\n{'='*60}")
    print(f"Training Completed!")
    print(f"{'='*60}\n")

    final_metrics = metrics_tracker.get_final_metrics()
    print("Final Metrics:")
    print(f"  Final Accuracy: {final_metrics['final_accuracy']:.4f}")
    print(f"  Best Accuracy: {final_metrics['best_accuracy']:.4f}")
    print(f"  Final Gini Coefficient: {final_metrics['final_gini']:.4f}")

    # 打印最终Ω矩阵（显示10x10子矩阵）
    final_omega = server.get_similarity_matrix()
    print(f"\nFinal Ω matrix (showing first 10x10):")
    print(final_omega[:10, :10])

    # 保存最终结果
    metrics_tracker.save(os.path.join(exp_dir, "metrics.npy"))
    server.save_state(os.path.join(exp_dir, "final_server.npy"))

    # 生成最终图表
    if config.evaluation.save_plots:
        # 相似度热力图
        plot_similarity_heatmap(
            final_omega,
            title="Final Task Similarity Matrix (CelebA)",
            save_path=os.path.join(exp_dir, "plots", "final_omega.png"),
            figsize=(12, 10)  # CelebA有40个任务，需要更大的图
        )

        # 相似度演化曲线
        plot_similarity_evolution(
            server.get_similarity_history(),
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
    parser = argparse.ArgumentParser(description="FedSame CelebA Experiment")
    parser.add_argument(
        '--config',
        type=str,
        default='configs/celeba.yaml',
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

    # 加载CelebA数据
    print("\n✓ Loading CelebA data...")
    data_loader = CelebADataLoader(
        data_dir=config.data.data_dir,
        num_clients=config.data.num_clients,
        num_tasks=config.data.num_tasks,
        min_tasks_per_client=config.data.min_tasks_per_client,
        max_tasks_per_client=config.data.max_tasks_per_client,
        seed=config.data.seed
    )

    # 打印数据统计
    stats = data_loader.get_statistics()
    print(f"  - Total clients: {stats['num_clients']}")
    print(f"  - Total tasks: {stats['num_tasks']}")
    print(f"  - Tasks per client: {config.data.min_tasks_per_client}-{config.data.max_tasks_per_client}")

    # 显示任务分布
    task_dist = stats['task_distribution']
    print(f"  - Task distribution (clients per task):")
    print(f"    Mean: {np.mean(task_dist):.1f}, Min: {int(np.min(task_dist))}, Max: {int(np.max(task_dist))}")

    # 创建客户端
    print("\n✓ Creating clients...")
    device = config.device if torch.cuda.is_available() else 'cpu'
    clients = create_celeba_clients(
        data_loader,
        model_class=CelebAResNet,
        batch_size=config.data.batch_size,
        device=device
    )
    print(f"  - Created {len(clients)} clients")

    # 训练FedSame
    metrics_tracker, server = train_fedsame(config, clients, exp_dir)

    print(f"\n✓ Experiment completed successfully!")
    print(f"✓ Results saved to: {exp_dir}")


if __name__ == "__main__":
    main()
