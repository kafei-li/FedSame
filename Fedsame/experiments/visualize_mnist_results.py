"""
可视化MNIST实验结果
包括：
1. 各算法准确率曲线对比
2. 客户端精度分布（箱线图）
3. 客户端精度演化热力图
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

def load_results(exp_dir, algo_name=None):
    """加载实验结果"""
    # FedSame使用metrics.npy，其他算法使用final_results.npy
    if algo_name == 'FedSame':
        npy_file = Path(exp_dir) / 'metrics.npy'
        if npy_file.exists():
            data = np.load(npy_file, allow_pickle=True).item()
            # 转换为统一格式
            result = {
                'history': data.get('overall_accuracy', []),
                'final_accuracy': data.get('overall_accuracy', [0])[-1] if len(data.get('overall_accuracy', [])) > 0 else 0,
                'best_accuracy': max(data.get('overall_accuracy', [0])) if len(data.get('overall_accuracy', [])) > 0 else 0,
            }

            # FedSame使用task_accuracies，需要转换为client_accuracies格式
            if 'task_accuracies' in data:
                task_accs = data['task_accuracies']
                # task_accuracies是{task_id: [acc_round1, acc_round2, ...]}
                # 转换为client_accuracies格式：{round: [client0_acc, client1_acc, ...]}

                num_rounds = len(data.get('overall_accuracy', []))
                if num_rounds > 0:
                    client_accuracies = {}
                    # 每5轮记录一次，与baseline一致
                    for round_num in range(5, num_rounds + 1, 5):
                        round_idx = round_num - 1  # 转换为0-based索引
                        # 提取该轮所有任务的精度
                        accs = []
                        for task_id in sorted(task_accs.keys()):
                            if round_idx < len(task_accs[task_id]):
                                accs.append(task_accs[task_id][round_idx])
                        if len(accs) > 0:
                            client_accuracies[round_num] = accs

                    result['client_accuracies'] = client_accuracies

            return result
        return None
    else:
        npy_file = Path(exp_dir) / 'final_results.npy'
        if not npy_file.exists():
            return None
        return np.load(npy_file, allow_pickle=True).item()

def plot_accuracy_curves(results_dict, output_dir):
    """绘制各算法准确率曲线对比"""
    plt.figure(figsize=(12, 6))

    colors = {
        'FedSame': '#2E86AB',
        'MTPL': '#A23B72',
        'FedBone': '#F18F01',
        'FedEM': '#C73E1D'
    }

    for algo_name, data in results_dict.items():
        if data is None:
            continue
        history = data.get('history', [])
        rounds = list(range(1, len(history) + 1))

        plt.plot(rounds, history, label=algo_name,
                linewidth=2.5, color=colors.get(algo_name, 'gray'),
                marker='o', markersize=3, markevery=10)

    plt.xlabel('Communication Round', fontsize=14, fontweight='bold')
    plt.ylabel('Test Accuracy', fontsize=14, fontweight='bold')
    plt.title('MNIST: Algorithm Comparison', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # 保存
    save_path = Path(output_dir) / 'accuracy_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_client_accuracy_boxplot(results_dict, output_dir):
    """绘制客户端精度分布箱线图（最终轮）"""
    fig, ax = plt.subplots(figsize=(10, 6))

    data_to_plot = []
    labels = []
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

    for algo_name in ['FedSame', 'MTPL', 'FedBone', 'FedEM']:
        data = results_dict.get(algo_name)
        if data is None or 'client_accuracies' not in data:
            continue

        client_accs = data['client_accuracies']
        if 200 in client_accs:
            accs = client_accs[200]
            data_to_plot.append(accs)
            labels.append(algo_name)

    if len(data_to_plot) == 0:
        print("No client accuracy data found")
        return

    # 绘制箱线图
    bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True,
                     widths=0.6, showmeans=True)

    # 设置颜色
    for patch, color in zip(bp['boxes'], colors[:len(data_to_plot)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # 设置其他元素颜色
    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp[element], color='black', linewidth=1.5)

    ax.set_ylabel('Client Test Accuracy', fontsize=14, fontweight='bold')
    ax.set_title('Client Accuracy Distribution (Round 200)', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    save_path = Path(output_dir) / 'client_accuracy_boxplot.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_client_accuracy_evolution(results_dict, output_dir):
    """绘制客户端精度演化热力图"""
    for algo_name, data in results_dict.items():
        if data is None or 'client_accuracies' not in data:
            continue

        client_accs_dict = data['client_accuracies']
        if len(client_accs_dict) == 0:
            continue

        # 构建矩阵：[rounds, clients]
        rounds = sorted(client_accs_dict.keys())
        num_clients = len(client_accs_dict[rounds[0]])

        matrix = np.zeros((len(rounds), num_clients))
        for i, round_num in enumerate(rounds):
            matrix[i, :] = client_accs_dict[round_num]

        # 绘制热力图
        fig, ax = plt.subplots(figsize=(14, 6))

        im = ax.imshow(matrix.T, aspect='auto', cmap='RdYlGn',
                      vmin=0.8, vmax=1.0, interpolation='nearest')

        # 设置坐标轴
        ax.set_xlabel('Round', fontsize=14, fontweight='bold')
        ax.set_ylabel('Client ID', fontsize=14, fontweight='bold')
        ax.set_title(f'{algo_name}: Client Accuracy Evolution',
                    fontsize=16, fontweight='bold')

        # 设置x轴刻度
        tick_positions = list(range(0, len(rounds), 8))  # 每8个标记一次
        tick_labels = [rounds[i] for i in tick_positions]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels)

        # 设置y轴刻度
        if num_clients <= 20:
            ax.set_yticks(range(num_clients))
            ax.set_yticklabels(range(num_clients))
        else:
            tick_positions = list(range(0, num_clients, 5))
            ax.set_yticks(tick_positions)
            ax.set_yticklabels(tick_positions)

        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Accuracy', fontsize=12, fontweight='bold')

        plt.tight_layout()
        save_path = Path(output_dir) / f'client_evolution_{algo_name.lower()}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()

def plot_summary_table(results_dict, output_dir):
    """生成结果汇总表"""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')

    # 准备表格数据
    table_data = []
    headers = ['Algorithm', 'Final Acc', 'Best Acc', 'Client Mean', 'Client Std', 'Client Min', 'Client Max']

    for algo_name in ['FedSame', 'MTPL', 'FedBone', 'FedEM']:
        data = results_dict.get(algo_name)
        if data is None:
            continue

        final_acc = data.get('final_accuracy', 0)
        best_acc = data.get('best_accuracy', 0)

        # 客户端统计
        if 'client_accuracies' in data and 200 in data['client_accuracies']:
            client_accs = data['client_accuracies'][200]
            client_mean = np.mean(client_accs)
            client_std = np.std(client_accs)
            client_min = np.min(client_accs)
            client_max = np.max(client_accs)
        else:
            client_mean = client_std = client_min = client_max = 0

        row = [
            algo_name,
            f'{final_acc:.4f}',
            f'{best_acc:.4f}',
            f'{client_mean:.4f}',
            f'{client_std:.4f}',
            f'{client_min:.4f}',
            f'{client_max:.4f}'
        ]
        table_data.append(row)

    # 创建表格
    table = ax.table(cellText=table_data, colLabels=headers,
                    cellLoc='center', loc='center',
                    colWidths=[0.15, 0.12, 0.12, 0.15, 0.12, 0.12, 0.12])

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)

    # 设置表头样式
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 设置数据行颜色
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    for i in range(len(table_data)):
        table[(i+1, 0)].set_facecolor(colors[i % len(colors)])
        table[(i+1, 0)].set_text_props(weight='bold', color='white')
        for j in range(1, len(headers)):
            if i % 2 == 0:
                table[(i+1, j)].set_facecolor('#F0F0F0')

    plt.title('MNIST Experiment Results Summary',
             fontsize=16, fontweight='bold', pad=20)

    save_path = Path(output_dir) / 'results_summary_table.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def main():
    # 实验目录
    base_dir = Path('/home/mumu01/ssd3/wch/code/person/FedSame-new/outputs/mnist')

    # 找到最新的实验
    experiments = {
        'FedSame': 'fedsame_mnist_20251104_111909',
        'MTPL': 'mtpl_mnist_20251104_111909',
        'FedBone': 'fedbone_mnist_20251104_111908',
        'FedEM': 'fedem_mnist_20251104_111908'
    }

    # 加载结果
    results_dict = {}
    for algo_name, exp_name in experiments.items():
        exp_dir = base_dir / exp_name
        data = load_results(exp_dir, algo_name)
        if data is not None:
            results_dict[algo_name] = data
            print(f"Loaded {algo_name}: Final Acc = {data.get('final_accuracy', 0):.4f}")
        else:
            print(f"Warning: Could not load {algo_name}")

    # 创建输出目录
    output_dir = Path('/home/mumu01/ssd3/wch/code/person/FedSame-new/outputs/mnist/visualizations')
    output_dir.mkdir(exist_ok=True)

    print(f"\nGenerating visualizations in {output_dir}...")

    # 生成图表
    print("\n1. Accuracy curves...")
    plot_accuracy_curves(results_dict, output_dir)

    print("\n2. Client accuracy boxplot...")
    plot_client_accuracy_boxplot(results_dict, output_dir)

    print("\n3. Client accuracy evolution...")
    plot_client_accuracy_evolution(results_dict, output_dir)

    print("\n4. Summary table...")
    plot_summary_table(results_dict, output_dir)

    print(f"\n✓ All visualizations saved to: {output_dir}")

if __name__ == '__main__':
    main()
