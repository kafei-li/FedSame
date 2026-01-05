"""
运行Synthetic数据集基线实验
输出结构与FedSame完全一致:
outputs/synthetic/{algorithm}_synthetic_{timestamp}/
├── config.yaml
├── models/
│   ├── server_round_50.npy
│   └── server_round_100.npy
└── plots/
    ├── accuracy_round_5.png
    ├── accuracy_round_10.png
    ...
"""
import sys
import os

# 添加项目根目录到路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# 调试：打印路径
print(f"Project root: {project_root}")
print(f"Python path: {sys.path[:3]}")

import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from torch.utils.data import DataLoader, random_split

from src.utils.config import load_config
from src.utils.metrics import compute_gini_coefficient
from src.data.synthetic_generator import (
    SyntheticDataGenerator,
    SyntheticDataset,
    load_synthetic_data
)
from src.models.cnn_synthetic import SimpleCNN

# 导入算法
from src.algorithms.mtpl import MTPLClient, MTPLServer, MTPLTrainer
from src.algorithms.fedbone import FedBoneClient, FedBoneServer, FedBoneTrainer
from src.algorithms.fedem import FedEMClient, FedEMServer, FedEMTrainer
from src.algorithms.mocha import MOCHAServer, MOCHATrainer
from src.algorithms.mas import MASServer, MASTrainer


def create_output_dir(algo_name):
    """创建输出目录（与FedSame一致）"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"outputs/synthetic/{algo_name}_synthetic_{timestamp}"

    os.makedirs(f"{output_dir}/models", exist_ok=True)
    os.makedirs(f"{output_dir}/plots", exist_ok=True)

    return output_dir


def save_config(output_dir, config):
    """保存配置文件"""
    config_dict = {
        'data': {
            'dataset': 'synthetic',
            'num_tasks': config.data.num_tasks,
            'num_clients': config.data.num_clients,
            'input_dim': config.data.input_dim,
            'num_classes': config.data.num_classes,
        },
        'training': {
            'num_rounds': config.training.num_rounds,
            'local_epochs': config.training.local_epochs,
            'learning_rate': config.training.learning_rate,
            'client_fraction': config.training.client_fraction,
        }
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
        if len(clients) <= 20:  # 如果客户端少，打印所有
            print(f"    Client {cid}: {acc:.4f}")

    # 打印统计信息
    print(f"    Mean: {np.mean(client_accs):.4f} | Std: {np.std(client_accs):.4f}")
    print(f"    Min: {np.min(client_accs):.4f} | Max: {np.max(client_accs):.4f}")

    return client_accs


def generate_or_load_data(config, data_dir="data/synthetic"):
    """生成或加载合成数据"""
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


def create_simple_clients(client_data, meta_info, config, device):
    """创建使用SimpleCNN的客户端（用于MTPL, FedEM等）"""
    from src.federated.client import Client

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


def run_mtpl(config, client_data, meta_info, device, output_dir):
    """运行MTPL"""
    print(f"\n{'='*60}")
    print(f"Running MTPL on Synthetic Dataset")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # 创建客户端（使用SimpleCNN作为基础模型）
    clients_simple = create_simple_clients(client_data, meta_info, config, device)

    # 计算latent_dim（根据SimpleCNN的输出）
    # SimpleCNN: input_dim -> 32 -> 64 -> hidden_dim -> num_classes
    # 我们在64维特征上进行低秩分解
    latent_dim = 32  # 低秩维度

    # 创建MTPL客户端（包装SimpleCNN）
    clients = []
    for simple_client in clients_simple:
        mtpl_client = MTPLClient(
            simple_client.model,
            simple_client.train_loader,
            simple_client.test_loader,
            simple_client.client_id,
            latent_dim,
            device
        )
        clients.append(mtpl_client)

    # 创建服务器和训练器
    server = MTPLServer(num_tasks=config.data.num_clients, latent_dim=latent_dim, device=device)
    trainer = MTPLTrainer(
        server=server,
        clients=clients,
        num_rounds=config.training.num_rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        client_fraction=config.training.client_fraction,
        device=device
    )

    # 训练
    results = []
    client_accuracies_history = {}  # 存储每5轮的客户端精度
    for round_idx in range(config.training.num_rounds):
        metrics = trainer.train_round(round_idx)
        results.append(metrics['overall_accuracy'])

        if (round_idx + 1) % 10 == 0:
            print(f"Round [{round_idx+1}/{config.training.num_rounds}] "
                  f"Accuracy: {metrics['overall_accuracy']:.4f}")

        # 每5轮打印并保存客户端准确率
        if (round_idx + 1) % 5 == 0:
            client_accs = log_client_accuracies(clients, round_idx)
            client_accuracies_history[round_idx + 1] = client_accs

        # 每50轮保存模型
        if (round_idx + 1) % 50 == 0:
            model_data = {
                'round': round_idx + 1,
                'accuracy': metrics['overall_accuracy'],
                'subspace': server.global_subspace.cpu().numpy() if server.global_subspace is not None else None
            }
            np.save(f"{output_dir}/models/server_round_{round_idx + 1}.npy", model_data)

    # 保存最终结果
    final_acc = results[-1]
    best_acc = max(results)

    np.save(f"{output_dir}/final_results.npy", {
        'final_accuracy': final_acc,
        'best_accuracy': best_acc,
        'history': results,
        'client_accuracies': client_accuracies_history
    })

    print(f"\nMTPL Final Results:")
    print(f"  Final Accuracy: {final_acc:.4f}")
    print(f"  Best Accuracy: {best_acc:.4f}")

    return results


def run_fedbone(config, client_data, meta_info, device, output_dir):
    """运行FedBone"""
    print(f"\n{'='*60}")
    print(f"Running FedBone on Synthetic Dataset")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # FedBone需要base/classifier结构，修改SimpleCNN适配
    class SimpleCNNBone(torch.nn.Module):
        """FedBone兼容的SimpleCNN"""
        def __init__(self, input_dim=3, num_classes=2, hidden_dim=64):
            super(SimpleCNNBone, self).__init__()
            # Bone (特征提取器)
            self.base = torch.nn.Sequential(
                torch.nn.Linear(input_dim, 32),
                torch.nn.ReLU(),
                torch.nn.Linear(32, 64),
                torch.nn.ReLU()
            )
            # Head (分类器)
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(64, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, num_classes)
            )

        def forward(self, x):
            features = self.base(x)
            return self.classifier(features)

    # 创建客户端
    clients = []
    for client_id in range(meta_info['num_clients']):
        data = client_data[client_id]
        X, y = data['X'], data['y']
        task_id = data['task_id']

        dataset = SyntheticDataset(X, y)
        test_size = int(len(dataset) * config.data.test_split)
        train_size = len(dataset) - test_size

        train_dataset, test_dataset = random_split(
            dataset, [train_size, test_size],
            generator=torch.Generator().manual_seed(config.data.seed)
        )

        train_loader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=config.training.batch_size, shuffle=False)

        model = SimpleCNNBone(
            input_dim=config.data.input_dim,
            num_classes=config.data.num_classes,
            hidden_dim=config.model.hidden_dim
        )

        client = FedBoneClient(model, train_loader, test_loader, client_id, device)
        clients.append(client)

    # 创建服务器和训练器
    server = FedBoneServer(device=device)
    trainer = FedBoneTrainer(
        server=server,
        clients=clients,
        num_rounds=config.training.num_rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        client_fraction=config.training.client_fraction,
        device=device
    )

    # 训练
    results = []
    client_accuracies_history = {}
    for round_idx in range(config.training.num_rounds):
        metrics = trainer.train_round(round_idx)
        results.append(metrics['overall_accuracy'])

        if (round_idx + 1) % 10 == 0:
            print(f"Round [{round_idx+1}/{config.training.num_rounds}] "
                  f"Accuracy: {metrics['overall_accuracy']:.4f}")

        # 每5轮打印并保存客户端准确率
        if (round_idx + 1) % 5 == 0:
            client_accs = log_client_accuracies(clients, round_idx)
            client_accuracies_history[round_idx + 1] = client_accs

        # 每50轮保存模型
        if (round_idx + 1) % 50 == 0:
            bone_state = server.global_bone
            model_data = {
                'round': round_idx + 1,
                'accuracy': metrics['overall_accuracy'],
                'bone': {k: v.cpu().numpy() for k, v in bone_state.items()} if bone_state else None
            }
            np.save(f"{output_dir}/models/server_round_{round_idx + 1}.npy", model_data)

    # 保存最终结果
    final_acc = results[-1]
    best_acc = max(results)

    np.save(f"{output_dir}/final_results.npy", {
        'final_accuracy': final_acc,
        'best_accuracy': best_acc,
        'history': results,
        'client_accuracies': client_accuracies_history
    })

    print(f"\nFedBone Final Results:")
    print(f"  Final Accuracy: {final_acc:.4f}")
    print(f"  Best Accuracy: {best_acc:.4f}")

    return results


def run_fedem(config, client_data, meta_info, device, output_dir):
    """运行FedEM"""
    print(f"\n{'='*60}")
    print(f"Running FedEM on Synthetic Dataset")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    num_learners = 3  # FedEM使用3个learner

    # 创建客户端
    clients_simple = create_simple_clients(client_data, meta_info, config, device)

    # 创建FedEM客户端（包装SimpleCNN）
    clients = []
    for simple_client in clients_simple:
        fedem_client = FedEMClient(
            simple_client.model,
            num_learners,
            simple_client.train_loader,
            simple_client.test_loader,
            device,
            simple_client.client_id
        )
        clients.append(fedem_client)

    # 创建服务器和训练器
    server = FedEMServer(num_learners=num_learners, device=device)
    trainer = FedEMTrainer(
        server=server,
        clients=clients,
        num_rounds=config.training.num_rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        client_fraction=config.training.client_fraction,
        device=device
    )

    # 训练
    results = []
    client_accuracies_history = {}
    for round_idx in range(config.training.num_rounds):
        metrics = trainer.train_round(round_idx)
        results.append(metrics['overall_accuracy'])

        if (round_idx + 1) % 10 == 0:
            print(f"Round [{round_idx+1}/{config.training.num_rounds}] "
                  f"Accuracy: {metrics['overall_accuracy']:.4f}")

        # 每5轮打印并保存客户端准确率
        if (round_idx + 1) % 5 == 0:
            client_accs = log_client_accuracies(clients, round_idx)
            client_accuracies_history[round_idx + 1] = client_accs

        # 每50轮保存模型
        if (round_idx + 1) % 50 == 0:
            learners_state = []
            for learner in server.global_learners:
                if learner is not None:
                    learners_state.append({k: v.cpu().numpy() for k, v in learner.items()})
            model_data = {
                'round': round_idx + 1,
                'accuracy': metrics['overall_accuracy'],
                'learners': learners_state
            }
            np.save(f"{output_dir}/models/server_round_{round_idx + 1}.npy", model_data)

    # 保存最终结果
    final_acc = results[-1]
    best_acc = max(results)

    np.save(f"{output_dir}/final_results.npy", {
        'final_accuracy': final_acc,
        'best_accuracy': best_acc,
        'history': results,
        'client_accuracies': client_accuracies_history
    })

    print(f"\nFedEM Final Results:")
    print(f"  Final Accuracy: {final_acc:.4f}")
    print(f"  Best Accuracy: {best_acc:.4f}")

    return results


def run_mocha(config, client_data, meta_info, device, output_dir):
    """运行MOCHA（使用标准Client类）"""
    print(f"\n{'='*60}")
    print(f"Running MOCHA on Synthetic Dataset (使用标准Client)")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # 使用标准客户端（和其他基线算法完全相同）
    from src.federated.client import Client
    clients = create_simple_clients(client_data, meta_info, config, device)

    # 创建服务器和训练器
    server = MOCHAServer(
        num_tasks=config.data.num_clients,
        device=device,
        lambda_reg=0.01
    )

    trainer = MOCHATrainer(
        server=server,
        clients=clients,
        num_rounds=config.training.num_rounds,
        local_epochs=config.training.local_epochs,
        learning_rate=config.training.learning_rate,
        client_fraction=config.training.client_fraction,
        device=device
    )

    # 训练
    results = []
    gini_history = []
    client_accuracies_history = {}

    for round_idx in range(config.training.num_rounds):
        metrics = trainer.train_round(round_idx)
        accuracy = metrics['overall_accuracy']
        results.append(accuracy)

        # 计算Gini系数
        client_accs_for_gini = [client.evaluate()['accuracy'] for client in clients]
        gini = compute_gini_coefficient(client_accs_for_gini)
        gini_history.append(gini)

        if (round_idx + 1) % 10 == 0:
            print(f"Round [{round_idx+1}/{config.training.num_rounds}] "
                  f"Accuracy: {accuracy:.4f} | Gini: {gini:.4f}")

        # 每5轮打印并保存客户端准确率
        if (round_idx + 1) % 5 == 0:
            client_accs = log_client_accuracies(clients, round_idx)
            client_accuracies_history[round_idx + 1] = client_accs
            print(f"Round {round_idx + 1}: Accuracy = {accuracy:.4f}")

        # 每50轮保存模型
        if (round_idx + 1) % 50 == 0:
            model_data = {
                'round': round_idx + 1,
                'accuracy': accuracy,
                'server_model': 'MOCHA server model saved'
            }
            np.save(f"{output_dir}/models/server_round_{round_idx + 1}.npy", model_data)

    # 保存结果
    final_acc = results[-1]
    best_acc = max(results)
    final_gini = gini_history[-1]

    np.save(f"{output_dir}/final_results.npy", {
        'algorithm': 'MOCHA',
        'final_accuracy': final_acc,
        'best_accuracy': best_acc,
        'history': results,
        'gini_history': gini_history,
        'final_gini': final_gini,
        'client_accuracies': client_accuracies_history
    })

    print(f"\nMOCHA Final Results (标准Client):")
    print(f"  Final Accuracy: {final_acc:.4f}")
    print(f"  Best Accuracy: {best_acc:.4f}")
    print(f"  Final Gini Coefficient: {final_gini:.4f}")

    return results


def run_mas(config, client_data, meta_info, device, output_dir):
    """运行MAS（使用标准Client类）"""
    print(f"\n{'='*60}")
    print(f"Running MAS on Synthetic Dataset (使用标准Client)")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # 使用标准客户端（和其他基线算法完全相同）
    from src.federated.client import Client
    clients = create_simple_clients(client_data, meta_info, config, device)

    # 创建服务器和训练器
    server = MASServer(
        num_tasks=config.data.num_clients,
        device=device,
        affinity_threshold=0.7,
        merge_rounds=5,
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
    results = []
    gini_history = []
    client_accuracies_history = {}

    for round_idx in range(config.training.num_rounds):
        metrics = trainer.train_round(round_idx)
        accuracy = metrics['overall_accuracy']
        results.append(accuracy)

        # 计算Gini系数
        client_accs_for_gini = [client.evaluate()['accuracy'] for client in clients]
        gini = compute_gini_coefficient(client_accs_for_gini)
        gini_history.append(gini)

        if (round_idx + 1) % 10 == 0:
            print(f"Round [{round_idx+1}/{config.training.num_rounds}] "
                  f"Accuracy: {accuracy:.4f} | Gini: {gini:.4f}")

        # 每5轮打印并保存客户端准确率
        if (round_idx + 1) % 5 == 0:
            client_accs = log_client_accuracies(clients, round_idx)
            client_accuracies_history[round_idx + 1] = client_accs
            print(f"Round {round_idx + 1}: Accuracy = {accuracy:.4f}")

        # 每50轮保存模型
        if (round_idx + 1) % 50 == 0:
            model_data = {
                'round': round_idx + 1,
                'accuracy': accuracy,
                'server_model': 'MAS server model saved'
            }
            np.save(f"{output_dir}/models/server_round_{round_idx + 1}.npy", model_data)

    # 保存结果
    final_acc = results[-1]
    best_acc = max(results)
    final_gini = gini_history[-1]

    np.save(f"{output_dir}/final_results.npy", {
        'algorithm': 'MAS',
        'final_accuracy': final_acc,
        'best_accuracy': best_acc,
        'history': results,
        'gini_history': gini_history,
        'final_gini': final_gini,
        'client_accuracies': client_accuracies_history
    })

    print(f"\nMAS Final Results (标准Client):")
    print(f"  Final Accuracy: {final_acc:.4f}")
    print(f"  Best Accuracy: {best_acc:.4f}")
    print(f"  Final Gini Coefficient: {final_gini:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--algorithms', type=str, default='mtpl',
                        choices=['mtpl', 'fedbone', 'fedem', 'mocha', 'mas'],
                        help='选择算法: mtpl, fedbone, fedem, mocha, mas')
    parser.add_argument('--config', type=str, default='configs/synthetic.yaml')
    args = parser.parse_args()

    # 兼容单数形式
    algorithm = args.algorithms

    # 加载配置
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 设置随机种子
    torch.manual_seed(config.data.seed)
    np.random.seed(config.data.seed)

    # 创建输出目录
    output_dir = create_output_dir(algorithm)
    save_config(output_dir, config)

    # 生成或加载数据
    print("\nGenerating/Loading Synthetic data...")
    client_data, meta_info = generate_or_load_data(config)

    # 运行算法
    if algorithm == 'mtpl':
        run_mtpl(config, client_data, meta_info, device, output_dir)
    elif algorithm == 'fedbone':
        run_fedbone(config, client_data, meta_info, device, output_dir)
    elif algorithm == 'fedem':
        run_fedem(config, client_data, meta_info, device, output_dir)
    elif algorithm == 'mocha':
        run_mocha(config, client_data, meta_info, device, output_dir)
    elif algorithm == 'mas':
        run_mas(config, client_data, meta_info, device, output_dir)

    print(f"\n{'='*60}")
    print(f"实验完成！结果保存在: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
