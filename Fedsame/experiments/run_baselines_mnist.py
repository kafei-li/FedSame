"""
运行MNIST基线实验
输出结构与FedSame完全一致:
outputs/mnist/{algorithm}_mnist_{timestamp}/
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

from src.utils.config import load_config
from src.data.mnist_loader import MNISTDataLoader
from src.models.cnn_mnist import MNISTCNN, MNISTBoneCNN

# 导入算法
from src.algorithms.mtpl import MTPLClient, MTPLServer, MTPLTrainer
from src.algorithms.fedbone import FedBoneClient, FedBoneServer, FedBoneTrainer
from src.algorithms.fedem import FedEMClient, FedEMServer, FedEMTrainer
from src.algorithms.mocha import MOCHAServer, MOCHATrainer
from src.algorithms.mas import MASServer, MASTrainer


def create_output_dir(algo_name):
    """创建输出目录（与FedSame一致）"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"outputs/mnist/{algo_name}_mnist_{timestamp}"

    os.makedirs(f"{output_dir}/models", exist_ok=True)
    os.makedirs(f"{output_dir}/plots", exist_ok=True)

    return output_dir


def save_config(output_dir, config):
    """保存配置文件"""
    config_dict = {
        'data': {
            'dataset': 'mnist',
            'num_clients': config.data.num_clients,
            'alpha_dirichlet': config.data.alpha_dirichlet,
            'batch_size': config.data.batch_size,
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
    for client in clients:
        metrics = client.evaluate()
        acc = metrics['accuracy']
        client_accs.append(acc)
        if len(clients) <= 10:  # 如果客户端少，打印所有
            print(f"    Client {client.client_id}: {acc:.4f}")

    # 打印统计信息
    print(f"    Mean: {np.mean(client_accs):.4f} | Std: {np.std(client_accs):.4f}")
    print(f"    Min: {np.min(client_accs):.4f} | Max: {np.max(client_accs):.4f}")

    return client_accs


def run_mtpl(config, data_loader, device, output_dir):
    """运行MTPL"""
    print(f"\n{'='*60}")
    print(f"Running MTPL")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    latent_dim = 8192

    # 创建客户端
    clients = []
    for client_id in range(config.data.num_clients):
        train_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=True
        )
        test_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=False
        )

        model = MNISTCNN()
        client = MTPLClient(model, train_loader, test_loader, client_id, latent_dim, device)
        clients.append(client)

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


def run_fedbone(config, data_loader, device, output_dir):
    """运行FedBone"""
    print(f"\n{'='*60}")
    print(f"Running FedBone")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # 创建客户端
    clients = []
    for client_id in range(config.data.num_clients):
        train_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=True
        )
        test_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=False
        )

        model = MNISTBoneCNN()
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


def run_fedem(config, data_loader, device, output_dir):
    """运行FedEM"""
    print(f"\n{'='*60}")
    print(f"Running FedEM")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    num_learners = 3  # FedEM使用3个learner

    # 创建客户端
    clients = []
    for client_id in range(config.data.num_clients):
        train_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=True
        )
        test_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=False
        )

        # 创建基础模型（FedEM会在内部创建多个learner）
        model = MNISTCNN()
        client = FedEMClient(model, num_learners, train_loader, test_loader, device, client_id)
        clients.append(client)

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


def run_mocha(config, data_loader, device, output_dir):
    """运行MOCHA"""
    print(f"\n{'='*60}")
    print(f"Running MOCHA")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # 创建客户端
    clients = []
    for client_id in range(config.data.num_clients):
        train_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=True
        )
        test_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=False
        )

        model = MNISTCNN().to(device)

        # 为MOCHA创建简单的客户端包装类
        class SimpleClient:
            def __init__(self, model, train_loader, test_loader, task_id, device):
                self.model = model
                self.train_loader = train_loader
                self.test_loader = test_loader
                self.task_id = task_id
                self.device = device

            def receive_model(self, model_params):
                # 将模型参数移动到正确的设备
                model_params_device = {k: v.to(self.device) for k, v in model_params.items()}
                self.model.load_state_dict(model_params_device)

            def local_train(self, num_epochs, learning_rate):
                self.model.train()
                optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
                criterion = torch.nn.CrossEntropyLoss()

                for epoch in range(num_epochs):
                    for data, target in self.train_loader:
                        data, target = data.to(self.device), target.to(self.device)
                        optimizer.zero_grad()
                        output = self.model(data)
                        loss = criterion(output, target)
                        loss.backward()
                        optimizer.step()

                return self.model.state_dict()

            def evaluate(self):
                self.model.eval()
                correct = 0
                total = 0

                with torch.no_grad():
                    for data, target in self.test_loader:
                        data, target = data.to(self.device), target.to(self.device)
                        output = self.model(data)
                        pred = output.argmax(dim=1, keepdim=True)
                        correct += pred.eq(target.view_as(pred)).sum().item()
                        total += target.size(0)

                return {'correct': correct, 'total': total, 'accuracy': correct / total if total > 0 else 0}

        client = SimpleClient(model, train_loader, test_loader, client_id, device)
        clients.append(client)

    # 创建服务器和训练器
    server = MOCHAServer(num_tasks=config.data.num_clients, device=device)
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
    client_accuracies_history = {}

    for round_idx in range(config.training.num_rounds):
        metrics = trainer.train_round(round_idx)
        accuracy = metrics['overall_accuracy']
        results.append(accuracy)

        if (round_idx + 1) % 5 == 0:
            client_accs = [client.evaluate()['accuracy'] for client in clients]
            client_accuracies_history[round_idx + 1] = client_accs
            print(f"Round {round_idx + 1}: Accuracy = {accuracy:.4f}")

    # 保存结果
    final_acc = results[-1]
    best_acc = max(results)

    np.save(f"{output_dir}/final_results.npy", {
        'algorithm': 'MOCHA',
        'final_accuracy': final_acc,
        'best_accuracy': best_acc,
        'history': results,
        'client_accuracies': client_accuracies_history
    })

    print(f"\nMOCHA Final Results:")
    print(f"  Final Accuracy: {final_acc:.4f}")
    print(f"  Best Accuracy: {best_acc:.4f}")

    return results


def run_mas(config, data_loader, device, output_dir):
    """运行MAS"""
    print(f"\n{'='*60}")
    print(f"Running MAS")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # 创建客户端
    clients = []
    for client_id in range(config.data.num_clients):
        train_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=True
        )
        test_loader = data_loader.get_client_dataloader(
            client_id, batch_size=config.data.batch_size, train=False
        )

        model = MNISTCNN().to(device)

        # 为MAS创建简单的客户端包装类
        class SimpleClient:
            def __init__(self, model, train_loader, test_loader, task_id, device):
                self.model = model
                self.train_loader = train_loader
                self.test_loader = test_loader
                self.task_id = task_id
                self.device = device

            def receive_model(self, model_params):
                # 将模型参数移动到正确的设备
                model_params_device = {k: v.to(self.device) for k, v in model_params.items()}
                self.model.load_state_dict(model_params_device)

            def local_train(self, num_epochs, learning_rate):
                self.model.train()
                optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
                criterion = torch.nn.CrossEntropyLoss()

                for epoch in range(num_epochs):
                    for data, target in self.train_loader:
                        data, target = data.to(self.device), target.to(self.device)
                        optimizer.zero_grad()
                        output = self.model(data)
                        loss = criterion(output, target)
                        loss.backward()
                        optimizer.step()

                return self.model.state_dict()

            def evaluate(self):
                self.model.eval()
                correct = 0
                total = 0

                with torch.no_grad():
                    for data, target in self.test_loader:
                        data, target = data.to(self.device), target.to(self.device)
                        output = self.model(data)
                        pred = output.argmax(dim=1, keepdim=True)
                        correct += pred.eq(target.view_as(pred)).sum().item()
                        total += target.size(0)

                return {'correct': correct, 'total': total, 'accuracy': correct / total if total > 0 else 0}

        client = SimpleClient(model, train_loader, test_loader, client_id, device)
        clients.append(client)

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
    client_accuracies_history = {}

    for round_idx in range(config.training.num_rounds):
        metrics = trainer.train_round(round_idx)
        accuracy = metrics['overall_accuracy']
        results.append(accuracy)

        if (round_idx + 1) % 5 == 0:
            client_accs = [client.evaluate()['accuracy'] for client in clients]
            client_accuracies_history[round_idx + 1] = client_accs
            print(f"Round {round_idx + 1}: Accuracy = {accuracy:.4f}")

    # 保存结果
    final_acc = results[-1]
    best_acc = max(results)

    np.save(f"{output_dir}/final_results.npy", {
        'algorithm': 'MAS',
        'final_accuracy': final_acc,
        'best_accuracy': best_acc,
        'history': results,
        'client_accuracies': client_accuracies_history
    })

    print(f"\nMAS Final Results:")
    print(f"  Final Accuracy: {final_acc:.4f}")
    print(f"  Best Accuracy: {best_acc:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--algorithms', type=str, default='mocha',
                        choices=['mtpl', 'fedbone', 'fedem', 'mocha', 'mas'],
                        help='选择算法: mtpl, fedbone, fedem, mocha, 或 mas')
    parser.add_argument('--config', type=str, default='configs/mnist.yaml')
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

    # 加载数据
    print("\nLoading MNIST data...")
    data_loader = MNISTDataLoader(
        data_dir=config.data.data_dir,
        num_clients=config.data.num_clients,
        alpha_dirichlet=config.data.alpha_dirichlet,
        seed=config.data.seed
    )

    # 运行算法
    if algorithm == 'mtpl':
        run_mtpl(config, data_loader, device, output_dir)
    elif algorithm == 'fedbone':
        run_fedbone(config, data_loader, device, output_dir)
    elif algorithm == 'fedem':
        run_fedem(config, data_loader, device, output_dir)
    elif algorithm == 'mocha':
        run_mocha(config, data_loader, device, output_dir)
    elif algorithm == 'mas':
        run_mas(config, data_loader, device, output_dir)

    print(f"\n{'='*60}")
    print(f"实验完成！结果保存在: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
