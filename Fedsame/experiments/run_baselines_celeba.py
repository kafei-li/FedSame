"""
运行CelebA数据集基线实验 (快速版本)
支持: MTPL, FedBone, FedEM

优化配置:
- 20任务 (vs 40任务)
- 60轮 (vs 200轮)
- Batch 320 (vs 128)
- 预计每个算法14小时
"""
import sys
import os

# 添加项目根目录到路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import argparse
import yaml
import torch
import numpy as np
from datetime import datetime

from src.utils.config import load_config
from src.data.celeba_loader import CelebADataLoader, create_celeba_clients
from src.models.resnet_celeba import CelebAResNet

# 导入算法
from src.algorithms.mtpl import MTPLClient, MTPLServer, MTPLTrainer
from src.algorithms.fedbone import FedBoneClient, FedBoneServer, FedBoneTrainer
from src.algorithms.fedem import FedEMClient, FedEMServer, FedEMTrainer
from src.algorithms.mocha import MOCHAServer, MOCHATrainer
from src.algorithms.mas import MASServer, MASTrainer


def create_output_dir(algo_name):
    """创建输出目录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"outputs/celeba/{algo_name}_celeba_fast_{timestamp}"

    os.makedirs(f"{output_dir}/models", exist_ok=True)
    os.makedirs(f"{output_dir}/plots", exist_ok=True)

    return output_dir


def save_config(output_dir, config, algo_name):
    """保存配置文件"""
    config_dict = {
        'algorithm': algo_name,
        'data': {
            'dataset': 'celeba',
            'num_tasks': config.data.num_tasks,
            'num_clients': config.data.num_clients,
            'batch_size': config.data.batch_size,
        },
        'training': {
            'num_rounds': config.training.num_rounds,
            'local_epochs': config.training.local_epochs,
            'learning_rate': config.training.learning_rate,
            'client_fraction': config.training.client_fraction,
        },
        'device': config.device,
    }

    with open(f"{output_dir}/config.yaml", 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)


def log_client_accuracies(clients, round_idx):
    """打印各客户端准确率到日志（每5轮）"""
    print(f"\n  Client Accuracies (Round {round_idx + 1}):")
    client_accs = []
    for i, client in enumerate(clients):
        metrics = client.evaluate()
        acc = metrics['accuracy']
        client_accs.append(acc)
        # 使用task_id（MTPL）或client_id（FedBone, FedEM），如果都没有就用索引
        cid = getattr(client, 'task_id', getattr(client, 'client_id', i))
        if len(clients) <= 20:  # CelebA有20个客户端，打印所有
            print(f"    Client {cid}: {acc:.4f}")

    # 打印统计信息
    print(f"    Mean: {np.mean(client_accs):.4f} | Std: {np.std(client_accs):.4f}")
    print(f"    Min: {np.min(client_accs):.4f} | Max: {np.max(client_accs):.4f}")

    return client_accs


def create_celeba_clients_for_baseline(data_loader, config, device, algorithm):
    """
    为基线算法创建CelebA客户端

    注意：不同算法需要不同的模型结构
    """
    from src.federated.client import Client

    clients = []

    for client_id in range(data_loader.num_clients):
        # 创建数据加载器
        train_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=True
        )
        test_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=False
        )

        # 获取任务列表
        task_ids = data_loader.client_task_mapping[client_id]
        main_task_id = task_ids[0]

        # 根据算法创建不同的模型
        if algorithm == 'fedbone':
            # FedBone需要base和classifier分离的模型
            model = CelebAResNet(
                num_tasks=data_loader.num_tasks,
                freeze_layers=config.model.freeze_layers,
                pretrained=config.model.pretrained
            )
        else:
            # MTPL和FedEM使用标准模型
            model = CelebAResNet(
                num_tasks=data_loader.num_tasks,
                freeze_layers=config.model.freeze_layers,
                pretrained=config.model.pretrained
            )

        # 创建客户端
        client = Client(
            client_id=client_id,
            task_id=main_task_id,
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device
        )

        # 保存多任务信息
        client.task_ids = task_ids

        clients.append(client)

    return clients


def run_mtpl(config, data_loader, device, output_dir):
    """运行MTPL算法"""
    print("\n" + "="*60)
    print("Running MTPL on CelebA (Fast)")
    print("="*60)

    # 创建客户端
    clients = create_celeba_clients_for_baseline(data_loader, config, device, 'mtpl')

    # 创建MTPL客户端（需要包装）
    mtpl_clients = []
    for client in clients:
        mtpl_client = MTPLClient(
            client.model,
            client.train_loader,
            client.test_loader,
            client.client_id,
            config.get('mtpl', {}).get('latent_dim', 32),
            device
        )
        mtpl_clients.append(mtpl_client)

    # 创建MTPL服务器和训练器
    server = MTPLServer(
        num_tasks=data_loader.num_clients,  # MTPL uses num_clients as num_tasks
        latent_dim=config.get('mtpl', {}).get('latent_dim', 32),
        device=device
    )

    trainer = MTPLTrainer(
        server=server,
        clients=mtpl_clients,
        num_rounds=config.training.num_rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        client_fraction=config.training.client_fraction,
        device=device
    )

    # 训练
    history = {'accuracy': [], 'client_accuracies': {}}

    for round_idx in range(config.training.num_rounds):
        print(f"\n{'='*60}")
        print(f"Round {round_idx + 1}/{config.training.num_rounds}")
        print(f"{'='*60}")

        # 训练一轮
        round_metrics = trainer.train_round(round_idx)
        history['accuracy'].append(round_metrics['overall_accuracy'])

        # 每5轮记录客户端准确率
        if (round_idx + 1) % 5 == 0:
            client_accs = log_client_accuracies(mtpl_clients, round_idx)
            history['client_accuracies'][round_idx + 1] = client_accs

        # 每10轮打印
        if (round_idx + 1) % 5 == 0:
            print(f"\n  Overall Accuracy: {round_metrics['overall_accuracy']:.4f}")

    # 保存结果
    final_results = {
        'algorithm': 'MTPL',
        'history': history['accuracy'],
        'client_accuracies': history['client_accuracies'],
        'final_accuracy': history['accuracy'][-1],
        'best_accuracy': max(history['accuracy'])
    }

    np.save(f"{output_dir}/final_results.npy", final_results)
    print(f"\n✓ MTPL completed. Results saved to {output_dir}")
    print(f"  Final Accuracy: {final_results['final_accuracy']:.4f}")
    print(f"  Best Accuracy: {final_results['best_accuracy']:.4f}")

    return final_results


def run_fedbone(config, data_loader, device, output_dir):
    """运行FedBone算法"""
    print("\n" + "="*60)
    print("Running FedBone on CelebA (Fast)")
    print("="*60)

    # 创建客户端
    clients = create_celeba_clients_for_baseline(data_loader, config, device, 'fedbone')

    # 创建FedBone客户端（需要包装，指定task_id）
    from src.algorithms.fedbone import FedBoneClient
    fedbone_clients = []
    for client in clients:
        # 获取客户端的主任务ID
        task_ids = getattr(client, 'task_ids', [client.task_id])
        main_task_id = task_ids[0] if task_ids else client.task_id

        fedbone_client = FedBoneClient(
            client.model,
            client.train_loader,
            client.test_loader,
            client.client_id,
            device,
            bone_module_name='backbone',
            head_module_name='task_heads',
            task_id=main_task_id
        )
        fedbone_clients.append(fedbone_client)

    # 创建FedBone服务器和训练器（不需要num_tasks参数）
    server = FedBoneServer(device=device)

    trainer = FedBoneTrainer(
        server=server,
        clients=fedbone_clients,
        num_rounds=config.training.num_rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        client_fraction=config.training.client_fraction,
        device=device
    )

    # 训练
    history = {'accuracy': [], 'client_accuracies': {}}

    for round_idx in range(config.training.num_rounds):
        print(f"\n{'='*60}")
        print(f"Round {round_idx + 1}/{config.training.num_rounds}")
        print(f"{'='*60}")

        # 训练一轮
        round_metrics = trainer.train_round(round_idx)
        history['accuracy'].append(round_metrics['overall_accuracy'])

        # 每5轮记录客户端准确率
        if (round_idx + 1) % 5 == 0:
            client_accs = log_client_accuracies(fedbone_clients, round_idx)
            history['client_accuracies'][round_idx + 1] = client_accs

        # 每5轮打印
        if (round_idx + 1) % 5 == 0:
            print(f"\n  Overall Accuracy: {round_metrics['overall_accuracy']:.4f}")

    # 保存结果
    final_results = {
        'algorithm': 'FedBone',
        'history': history['accuracy'],
        'client_accuracies': history['client_accuracies'],
        'final_accuracy': history['accuracy'][-1],
        'best_accuracy': max(history['accuracy'])
    }

    np.save(f"{output_dir}/final_results.npy", final_results)
    print(f"\n✓ FedBone completed. Results saved to {output_dir}")
    print(f"  Final Accuracy: {final_results['final_accuracy']:.4f}")
    print(f"  Best Accuracy: {final_results['best_accuracy']:.4f}")

    return final_results


def run_fedem(config, data_loader, device, output_dir):
    """运行FedEM算法"""
    print("\n" + "="*60)
    print("Running FedEM on CelebA (Fast)")
    print("="*60)

    # 创建客户端
    clients = create_celeba_clients_for_baseline(data_loader, config, device, 'fedem')

    # 创建FedEM服务器和训练器（不需要num_tasks参数）
    num_learners = config.get('fedem', {}).get('num_learners', 3)

    # 创建FedEM客户端（需要包装）
    fedem_clients = []
    for client in clients:
        fedem_client = FedEMClient(
            client.model,
            num_learners,
            client.train_loader,
            client.test_loader,
            device,
            client.client_id
        )
        fedem_clients.append(fedem_client)

    server = FedEMServer(
        num_learners=num_learners,
        device=device
    )

    trainer = FedEMTrainer(
        server=server,
        clients=fedem_clients,
        num_rounds=config.training.num_rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        client_fraction=config.training.client_fraction,
        device=device
    )

    # 训练
    history = {'accuracy': [], 'client_accuracies': {}}

    for round_idx in range(config.training.num_rounds):
        print(f"\n{'='*60}")
        print(f"Round {round_idx + 1}/{config.training.num_rounds}")
        print(f"{'='*60}")

        # 训练一轮
        round_metrics = trainer.train_round(round_idx)
        history['accuracy'].append(round_metrics['overall_accuracy'])

        # 每5轮记录客户端准确率
        if (round_idx + 1) % 5 == 0:
            client_accs = log_client_accuracies(fedem_clients, round_idx)
            history['client_accuracies'][round_idx + 1] = client_accs

        # 每5轮打印
        if (round_idx + 1) % 5 == 0:
            print(f"\n  Overall Accuracy: {round_metrics['overall_accuracy']:.4f}")

    # 保存结果
    final_results = {
        'algorithm': 'FedEM',
        'history': history['accuracy'],
        'client_accuracies': history['client_accuracies'],
        'final_accuracy': history['accuracy'][-1],
        'best_accuracy': max(history['accuracy'])
    }

    np.save(f"{output_dir}/final_results.npy", final_results)
    print(f"\n✓ FedEM completed. Results saved to {output_dir}")
    print(f"  Final Accuracy: {final_results['final_accuracy']:.4f}")
    print(f"  Best Accuracy: {final_results['best_accuracy']:.4f}")

    return final_results


def run_mas(config, data_loader, device, output_dir):
    """运行MAS算法"""
    print("\n" + "="*60)
    print("Running MAS on CelebA (Fast)")
    print("="*60)

    # 创建客户端
    clients = create_celeba_clients_for_baseline(data_loader, config, device, 'mas')

    # 为每个客户端添加task_id属性(MAS需要)
    for i, client in enumerate(clients):
        client.task_id = i  # 每个客户端对应一个任务

    # 创建MAS服务器和训练器
    affinity_threshold = config.get('mas', {}).get('affinity_threshold', 0.7)
    merge_rounds = config.get('mas', {}).get('merge_rounds', 5)

    server = MASServer(
        num_tasks=len(clients),  # MAS uses num_clients as num_tasks
        device=device,
        affinity_threshold=affinity_threshold,
        merge_rounds=merge_rounds,
        split_enabled=True
    )

    trainer = MASTrainer(
        server=server,
        clients=clients,
        num_rounds=config.training.num_rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        client_fraction=config.training.client_fraction,
        device=device
    )

    # 训练
    history = {'accuracy': [], 'client_accuracies': {}}

    for round_idx in range(config.training.num_rounds):
        print(f"\n{'='*60}")
        print(f"Round {round_idx + 1}/{config.training.num_rounds}")
        print(f"{'='*60}")

        # 训练一轮
        round_metrics = trainer.train_round(round_idx)
        history['accuracy'].append(round_metrics['overall_accuracy'])

        # 每5轮记录客户端准确率
        if (round_idx + 1) % 5 == 0:
            client_accs = log_client_accuracies(clients, round_idx)
            history['client_accuracies'][round_idx + 1] = client_accs

        # 每5轮打印
        if (round_idx + 1) % 5 == 0:
            print(f"\n  Overall Accuracy: {round_metrics['overall_accuracy']:.4f}")

    # 保存结果
    final_results = {
        'algorithm': 'MAS',
        'history': history['accuracy'],
        'client_accuracies': history['client_accuracies'],
        'final_accuracy': history['accuracy'][-1],
        'best_accuracy': max(history['accuracy'])
    }

    np.save(f"{output_dir}/final_results.npy", final_results)
    print(f"\n✓ MAS completed. Results saved to {output_dir}")
    print(f"  Final Accuracy: {final_results['final_accuracy']:.4f}")
    print(f"  Best Accuracy: {final_results['best_accuracy']:.4f}")

    return final_results


def run_mocha(config, data_loader, device, output_dir):
    """运行MOCHA算法"""
    print("\n" + "="*60)
    print("Running MOCHA on CelebA (Fast)")
    print("="*60)

    # 创建客户端
    clients = create_celeba_clients_for_baseline(data_loader, config, device, 'mocha')

    # 为每个客户端添加task_id属性(MOCHA需要)
    for i, client in enumerate(clients):
        client.task_id = i  # 每个客户端对应一个任务

    # 创建MOCHA服务器和训练器
    lambda_reg = config.get('mocha', {}).get('lambda_reg', 0.01)

    server = MOCHAServer(
        num_tasks=len(clients),  # MOCHA uses num_clients as num_tasks
        device=device,
        lambda_reg=lambda_reg
    )

    trainer = MOCHATrainer(
        server=server,
        clients=clients,
        num_rounds=config.training.rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        device=device
    )

    # 训练
    num_rounds = getattr(config.training, 'num_rounds', 60)
    print(f"Starting {num_rounds} rounds of federated learning...")

    # 训练历史
    history_accuracy = []
    client_accuracies = {}

    for round_idx in range(num_rounds):
        metrics = trainer.train_round(round_idx)
        history_accuracy.append(metrics['overall_accuracy'])

        # 收集客户端准确率
        round_client_accs = []
        for task_id, task_metrics in metrics['task_metrics'].items():
            acc = task_metrics['accuracy']
            round_client_accs.append(acc)

        client_accuracies[round_idx] = round_client_accs

        # 每5轮打印进度
        if (round_idx + 1) % 5 == 0 or round_idx == 0:
            print(f"  Round {round_idx + 1}: {metrics['overall_accuracy']:.4f}")

    # 保存结果
    final_results = {
        'algorithm': 'MOCHA',
        'history': history_accuracy,
        'client_accuracies': client_accuracies,
        'final_accuracy': history_accuracy[-1],
        'best_accuracy': max(history_accuracy)
    }

    np.save(f"{output_dir}/final_results.npy", final_results)
    print(f"\n✓ MOCHA completed. Results saved to {output_dir}")
    print(f"  Final Accuracy: {final_results['final_accuracy']:.4f}")
    print(f"  Best Accuracy: {final_results['best_accuracy']:.4f}")

    return final_results


def main():
    parser = argparse.ArgumentParser(description="CelebA Baseline Experiments (Fast)")
    parser.add_argument(
        '--algorithms',
        type=str,
        default='mtpl,fedbone,fedem,mas',
        help='Comma-separated list of algorithms to run (mtpl, fedbone, fedem, mocha, mas)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/celeba_fast.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (overrides config)'
    )

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 设备设置
    if args.device:
        device = args.device
    else:
        device = config.device if torch.cuda.is_available() else 'cpu'

    print(f"Using device: {device}")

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
    print(f"  - Total clients: {data_loader.num_clients}")
    print(f"  - Total tasks: {data_loader.num_tasks}")

    # 解析要运行的算法
    algorithms = [algo.strip().lower() for algo in args.algorithms.split(',')]

    # 运行算法
    results = {}

    for algo in algorithms:
        if algo == 'mtpl':
            output_dir = create_output_dir('mtpl')
            save_config(output_dir, config, 'MTPL')
            results['MTPL'] = run_mtpl(config, data_loader, device, output_dir)

        elif algo == 'fedbone':
            output_dir = create_output_dir('fedbone')
            save_config(output_dir, config, 'FedBone')
            results['FedBone'] = run_fedbone(config, data_loader, device, output_dir)

        elif algo == 'fedem':
            output_dir = create_output_dir('fedem')
            save_config(output_dir, config, 'FedEM')
            results['FedEM'] = run_fedem(config, data_loader, device, output_dir)

        elif algo == 'mocha':
            output_dir = create_output_dir('mocha')
            save_config(output_dir, config, 'MOCHA')
            results['MOCHA'] = run_mocha(config, data_loader, device, output_dir)

        elif algo == 'mas':
            output_dir = create_output_dir('mas')
            save_config(output_dir, config, 'MAS')
            results['MAS'] = run_mas(config, data_loader, device, output_dir)

        else:
            print(f"Warning: Unknown algorithm '{algo}', skipping...")

    # 打印最终对比
    print("\n" + "="*60)
    print("Final Results Summary")
    print("="*60)
    for algo_name, result in results.items():
        print(f"{algo_name}:")
        print(f"  Final Accuracy: {result['final_accuracy']:.4f}")
        print(f"  Best Accuracy: {result['best_accuracy']:.4f}")
    print("="*60)


if __name__ == '__main__':
    main()
