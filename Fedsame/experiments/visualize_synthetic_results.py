"""
可视化Synthetic数据集实验结果
包括：
1. 各算法准确率曲线对比
2. 客户端精度分布（箱线图）
3. 客户端精度演化热力图
4. 任务相似度矩阵对比（预测 vs 真实）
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

            # 添加Gini系数历史
            if 'gini_coefficient' in data:
                result['gini_history'] = data['gini_coefficient']
                result['final_gini'] = data['gini_coefficient'][-1] if len(data['gini_coefficient']) > 0 else 0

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

            # 添加任务相似度矩阵（从final_server.npy加载）
            server_file = Path(exp_dir) / 'final_server.npy'
            if server_file.exists():
                server_data = np.load(server_file, allow_pickle=True).item()
                if 'omega' in server_data:
                    result['omega'] = server_data['omega']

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
        'FedEM': '#C73E1D',
        'MOCHA': '#FF6B6B',
        'MAS': '#4ECDC4'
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
    plt.title('Synthetic Dataset: Algorithm Comparison', fontsize=16, fontweight='bold')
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

    for algo_name in ['FedSame', 'MTPL', 'FedBone', 'FedEM', 'MOCHA', 'MAS']:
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

        # 对于合成数据集，调整颜色范围以更好显示差异
        im = ax.imshow(matrix.T, aspect='auto', cmap='RdYlGn',
                      vmin=0.5, vmax=1.0, interpolation='nearest')

        # 设置坐标轴
        ax.set_xlabel('Round', fontsize=14, fontweight='bold')
        ax.set_ylabel('Client ID', fontsize=14, fontweight='bold')
        ax.set_title(f'{algo_name}: Client Accuracy Evolution (Synthetic)',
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

def plot_task_similarity_matrices(results_dict, output_dir):
    """绘制任务相似度矩阵对比（仅FedSame）"""
    fedsame_data = results_dict.get('FedSame')
    if fedsame_data is None or 'omega' not in fedsame_data:
        print("No FedSame omega matrix found")
        return

    omega_pred = fedsame_data['omega']

    # 真实的任务相似度矩阵（合成数据集ground truth）
    # 4个任务，相同任务相似度为1，不同任务相似度为0
    omega_true = np.eye(4)

    # 绘制对比图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 真实矩阵
    im1 = axes[0].imshow(omega_true, cmap='Blues', vmin=0, vmax=1)
    axes[0].set_title('Ground Truth Task Similarity', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Task ID', fontsize=12)
    axes[0].set_ylabel('Task ID', fontsize=12)

    # 添加数值标注
    for i in range(omega_true.shape[0]):
        for j in range(omega_true.shape[1]):
            axes[0].text(j, i, f'{omega_true[i, j]:.2f}',
                        ha='center', va='center',
                        color='white' if omega_true[i, j] > 0.5 else 'black',
                        fontsize=11)

    # 设置刻度
    axes[0].set_xticks(range(4))
    axes[0].set_yticks(range(4))
    axes[0].set_xticklabels(range(4))
    axes[0].set_yticklabels(range(4))

    # 预测矩阵
    im2 = axes[1].imshow(omega_pred, cmap='Blues', vmin=0, vmax=1)
    axes[1].set_title('FedSame Learned Task Similarity', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Task ID', fontsize=12)
    axes[1].set_ylabel('Task ID', fontsize=12)

    # 添加数值标注
    for i in range(omega_pred.shape[0]):
        for j in range(omega_pred.shape[1]):
            axes[1].text(j, i, f'{omega_pred[i, j]:.2f}',
                        ha='center', va='center',
                        color='white' if omega_pred[i, j] > 0.5 else 'black',
                        fontsize=11)

    # 设置刻度
    axes[1].set_xticks(range(omega_pred.shape[0]))
    axes[1].set_yticks(range(omega_pred.shape[0]))
    axes[1].set_xticklabels(range(omega_pred.shape[0]))
    axes[1].set_yticklabels(range(omega_pred.shape[0]))

    # 添加颜色条
    fig.colorbar(im2, ax=axes, orientation='horizontal', pad=0.1, fraction=0.05)

    plt.tight_layout()
    save_path = Path(output_dir) / 'task_similarity_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

    # 计算Frobenius范数误差
    error = np.linalg.norm(omega_pred - omega_true, 'fro')
    print(f"  Task similarity matrix error (Frobenius): {error:.4f}")

def plot_cosine_similarity_evolution(results_dict, output_dir):
    """
    绘制所有算法的Cosine Similarity演化曲线对比
    """
    fig, ax = plt.subplots(figsize=(14, 8))

    colors = {
        'FedSame': '#2E86AB',
        'MTPL': '#A23B72',
        'FedBone': '#F18F01',
        'FedEM': '#C73E1D',
        'MOCHA': '#FF6B6B',
        'MAS': '#4ECDC4'
    }

    markers = {
        'FedSame': 'o',
        'MTPL': 's',
        'FedBone': '^',
        'FedEM': 'D',
        'MOCHA': 'v',
        'MAS': '<'
    }

    # 从实验目录直接加载cosine similarity数据
    base_dir = Path('/home/mumu01/ssd3/wch/code/person/FedSame-new/outputs/synthetic')

    experiments = {
        'FedSame': 'fedsame_synthetic_20251120_141559',  # 修复similarity计算后的最新结果
        'MTPL': 'mtpl_synthetic_20251118_111107',
        'FedBone': 'fedbone_synthetic_20251107_114446',
        'FedEM': 'fedem_synthetic_20251107_114457',
        'MOCHA': 'mocha_synthetic_20251118_174248',
        'MAS': 'mas_synthetic_20251118_173554'
    }

    max_len = 0
    for algo_name, exp_name in experiments.items():
        exp_dir = base_dir / exp_name

        # FedSame uses metrics.npy, others use final_results.npy
        if algo_name == 'FedSame':
            npy_file = exp_dir / 'metrics.npy'
        else:
            npy_file = exp_dir / 'final_results.npy'

        if not npy_file.exists():
            print(f"  Warning: {npy_file} not found")
            continue

        data = np.load(npy_file, allow_pickle=True).item()

        # Get cosine similarity
        if 'cosine_similarity' in data:
            cosine_sim = data['cosine_similarity']
        elif 'cosine_similarity_history' in data:
            cosine_sim = data['cosine_similarity_history']
        else:
            print(f"  Warning: No cosine similarity data for {algo_name}")
            continue

        rounds = list(range(1, len(cosine_sim) + 1))
        max_len = max(max_len, len(cosine_sim))

        # Plot
        ax.plot(rounds, cosine_sim,
                color=colors[algo_name],
                linewidth=2.5,
                marker=markers[algo_name],
                markersize=5,
                markevery=max(1, len(rounds)//15),
                label=f"{algo_name} (Final: {cosine_sim[-1]:.4f})",
                alpha=0.9)

        print(f"  {algo_name:10s}: Start={cosine_sim[0]:7.4f}, Final={cosine_sim[-1]:7.4f}, Best={max(cosine_sim):7.4f}")

    ax.set_xlabel('Communication Round', fontsize=14, fontweight='bold')
    ax.set_ylabel('Cosine Similarity (Learned Ω vs Ground Truth)', fontsize=14, fontweight='bold')
    ax.set_title('Task Similarity Learning: Cosine Similarity Evolution Comparison',
                 fontsize=16, fontweight='bold', pad=20)

    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=12, loc='best', framealpha=0.9)

    # Add reference line at 0
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=1.5, alpha=0.5, label='Random (0.0)')

    plt.tight_layout()
    save_path = Path(output_dir) / 'cosine_similarity_evolution.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close()


def plot_metrics_evolution(results_dict, output_dir):
    """
    绘制FedSame的Cosine Similarity和Gini Coefficient演化曲线
    """
    fedsame_data = results_dict.get('FedSame')
    if fedsame_data is None:
        print("  No FedSame data found")
        return

    # 从最新的FedSame实验加载完整历史
    base_dir = Path('/home/mumu01/ssd3/wch/code/person/FedSame-new/outputs/synthetic')
    fedsame_exp = 'fedsame_synthetic_20251120_141559'  # 修复similarity计算后的最新结果
    metrics_file = base_dir / fedsame_exp / 'metrics.npy'

    if not metrics_file.exists():
        print(f"  Metrics file not found: {metrics_file}")
        return

    metrics = np.load(metrics_file, allow_pickle=True).item()

    if 'cosine_similarity' not in metrics or 'gini_coefficient' not in metrics:
        print("  Missing cosine_similarity or gini_coefficient in metrics")
        return

    cosine_sim = metrics['cosine_similarity']
    gini_coef = metrics['gini_coefficient']
    rounds = list(range(1, len(cosine_sim) + 1))

    # 创建双y轴图
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # 第一个y轴：Cosine Similarity
    color1 = '#2E86AB'
    ax1.set_xlabel('Communication Round', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Cosine Similarity (Ω pred vs Ω true)', fontsize=13, fontweight='bold', color=color1)
    line1 = ax1.plot(rounds, cosine_sim, color=color1, linewidth=2.5,
                     label='Cosine Similarity', marker='o', markersize=4, markevery=20)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)

    # 第二个y轴：Gini Coefficient
    ax2 = ax1.twinx()
    color2 = '#C73E1D'
    ax2.set_ylabel('Gini Coefficient (Fairness)', fontsize=13, fontweight='bold', color=color2)
    line2 = ax2.plot(rounds, gini_coef, color=color2, linewidth=2.5,
                     label='Gini Coefficient', marker='s', markersize=4, markevery=20)
    ax2.tick_params(axis='y', labelcolor=color2)

    # 添加标题
    plt.title('FedSame: Task Similarity Learning & Fairness Evolution',
             fontsize=16, fontweight='bold', pad=20)

    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right', fontsize=12)

    # 添加注释
    final_cosine = cosine_sim[-1]
    best_cosine = max(cosine_sim)
    final_gini = gini_coef[-1]

    textstr = f'Final Cosine Sim: {final_cosine:.4f}\n'
    textstr += f'Best Cosine Sim: {best_cosine:.4f}\n'
    textstr += f'Final Gini: {final_gini:.4f}'

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=11,
            verticalalignment='top', bbox=props)

    plt.tight_layout()
    save_path = Path(output_dir) / 'fedsame_metrics_evolution.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    print(f"    Final Cosine Similarity: {final_cosine:.4f}")
    print(f"    Best Cosine Similarity: {best_cosine:.4f}")
    print(f"    Final Gini Coefficient: {final_gini:.4f}")
    plt.close()


def plot_gini_comparison(results_dict, output_dir):
    """
    绘制所有算法的Gini系数对比图（演化曲线）
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = {
        'FedSame': '#2E86AB',
        'MTPL': '#A23B72',
        'FedBone': '#F18F01',
        'FedEM': '#C73E1D',
        'MOCHA': '#FF6B6B',
        'MAS': '#4ECDC4'
    }

    markers = {
        'FedSame': 'o',
        'MTPL': 's',
        'FedBone': '^',
        'FedEM': 'D',
        'MOCHA': 'v',
        'MAS': '<'
    }

    for algo_name in ['FedSame', 'MTPL', 'FedBone', 'FedEM', 'MOCHA', 'MAS']:
        data = results_dict.get(algo_name)
        if data is None or 'gini_history' not in data:
            continue

        gini_history = data['gini_history']
        rounds = list(range(1, len(gini_history) + 1))

        ax.plot(rounds, gini_history,
                color=colors[algo_name],
                linewidth=2.5,
                marker=markers[algo_name],
                markersize=5,
                markevery=max(1, len(rounds)//10),
                label=f"{algo_name} (Final: {gini_history[-1]:.4f})",
                alpha=0.9)

    ax.set_xlabel('Communication Round', fontsize=14, fontweight='bold')
    ax.set_ylabel('Gini Coefficient (Lower is Better)', fontsize=14, fontweight='bold')
    ax.set_title('Fairness Comparison: Gini Coefficient Evolution',
                 fontsize=16, fontweight='bold', pad=20)

    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=12, loc='upper right', framealpha=0.9)

    plt.tight_layout()
    save_path = Path(output_dir) / 'gini_coefficient_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_fairness_analysis(results_dict, output_dir):
    """
    绘制公平性分析图：包括客户端准确率分布的箱线图和条形图
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    colors = {
        'FedSame': '#2E86AB',
        'MTPL': '#A23B72',
        'FedBone': '#F18F01',
        'FedEM': '#C73E1D',
        'MOCHA': '#FF6B6B',
        'MAS': '#4ECDC4'
    }

    # 获取最后一轮的客户端准确率
    algo_names = []
    client_accs_list = []
    gini_values = []

    for algo_name in ['FedSame', 'MTPL', 'FedBone', 'FedEM', 'MOCHA', 'MAS']:
        data = results_dict.get(algo_name)
        if data is None:
            continue

        # 获取最后一轮的客户端准确率
        if 'client_accuracies' in data:
            last_round = max(data['client_accuracies'].keys())
            client_accs = data['client_accuracies'][last_round]
            algo_names.append(algo_name)
            client_accs_list.append(client_accs)

            # 获取最终Gini系数
            if 'final_gini' in data:
                gini_values.append(data['final_gini'])
            else:
                gini_values.append(0)

    # 左图：箱线图显示客户端准确率分布
    positions = np.arange(len(algo_names))
    bp = ax1.boxplot(client_accs_list,
                     positions=positions,
                     widths=0.6,
                     patch_artist=True,
                     labels=algo_names,
                     showmeans=True,
                     meanprops=dict(marker='D', markerfacecolor='red', markersize=8))

    # 设置箱线图颜色
    for patch, algo_name in zip(bp['boxes'], algo_names):
        patch.set_facecolor(colors[algo_name])
        patch.set_alpha(0.7)

    ax1.set_ylabel('Client Accuracy', fontsize=13, fontweight='bold')
    ax1.set_title('Client Accuracy Distribution (Final Round)',
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim([0, 1])

    # 右图：条形图显示Gini系数
    bars = ax2.bar(positions, gini_values, width=0.6, alpha=0.8)

    # 设置条形图颜色
    for bar, algo_name in zip(bars, algo_names):
        bar.set_color(colors[algo_name])

    # 在条形图上添加数值标签
    for i, (pos, val) in enumerate(zip(positions, gini_values)):
        ax2.text(pos, val + 0.01, f'{val:.4f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax2.set_xticks(positions)
    ax2.set_xticklabels(algo_names)
    ax2.set_ylabel('Gini Coefficient', fontsize=13, fontweight='bold')
    ax2.set_title('Fairness: Gini Coefficient Comparison',
                  fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim([0, max(gini_values) * 1.2])

    # 添加参考线：理想公平性
    ax2.axhline(y=0, color='green', linestyle='--', linewidth=2,
                label='Perfect Fairness', alpha=0.7)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    save_path = Path(output_dir) / 'fairness_analysis.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_summary_table(results_dict, output_dir):
    """生成结果汇总表（包含Gini系数）"""
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis('tight')
    ax.axis('off')

    # 准备表格数据
    table_data = []
    headers = ['Algorithm', 'Final Acc', 'Best Acc', 'Final Gini', 'Client Mean', 'Client Std', 'Client Min', 'Client Max']

    for algo_name in ['FedSame', 'MTPL', 'FedBone', 'FedEM', 'MOCHA', 'MAS']:
        data = results_dict.get(algo_name)
        if data is None:
            continue

        final_acc = data.get('final_accuracy', 0)
        best_acc = data.get('best_accuracy', 0)
        final_gini = data.get('final_gini', 0)

        # 客户端统计
        if 'client_accuracies' in data:
            last_round = max(data['client_accuracies'].keys())
            client_accs = data['client_accuracies'][last_round]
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
            f'{final_gini:.4f}',
            f'{client_mean:.4f}',
            f'{client_std:.4f}',
            f'{client_min:.4f}',
            f'{client_max:.4f}'
        ]
        table_data.append(row)

    # 创建表格
    table = ax.table(cellText=table_data, colLabels=headers,
                    cellLoc='center', loc='center',
                    colWidths=[0.13, 0.11, 0.11, 0.11, 0.13, 0.11, 0.11, 0.11])

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)

    # 设置表头样式
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 设置数据行颜色
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#FF6B6B', '#4ECDC4']
    for i in range(len(table_data)):
        table[(i+1, 0)].set_facecolor(colors[i % len(colors)])
        table[(i+1, 0)].set_text_props(weight='bold', color='white')
        for j in range(1, len(headers)):
            if i % 2 == 0:
                table[(i+1, j)].set_facecolor('#F0F0F0')

    plt.title('Synthetic Dataset Experiment Results Summary',
             fontsize=16, fontweight='bold', pad=20)

    save_path = Path(output_dir) / 'results_summary_table.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def main():
    # 实验目录
    base_dir = Path('/home/mumu01/ssd3/wch/code/person/FedSame-new/outputs/synthetic')

    # 自动找到最新的实验目录
    def find_latest_exp(algo_prefix):
        dirs = sorted([d for d in base_dir.iterdir()
                      if d.is_dir() and d.name.startswith(algo_prefix)],
                     key=lambda x: x.stat().st_mtime, reverse=True)
        return dirs[0].name if dirs else None

    experiments = {
        'FedSame': 'fedsame_synthetic_20251120_141559',  # 修复similarity计算后的最新结果
        'MTPL': find_latest_exp('mtpl_synthetic_'),
        'FedBone': find_latest_exp('fedbone_synthetic_'),
        'FedEM': find_latest_exp('fedem_synthetic_'),
        'MOCHA': 'mocha_synthetic_20251118_174248',  # 修复后的最新结果
        'MAS': 'mas_synthetic_20251118_173554'        # 修复后的最新结果
    }

    print("Using experiments:")
    for algo, exp in experiments.items():
        print(f"  {algo}: {exp}")
    print()

    # 加载结果
    results_dict = {}
    for algo_name, exp_name in experiments.items():
        if exp_name is None:
            print(f"Warning: No experiment found for {algo_name}")
            continue

        exp_dir = base_dir / exp_name
        data = load_results(exp_dir, algo_name)
        if data is not None:
            results_dict[algo_name] = data
            acc = data.get('final_accuracy', 0)
            gini = data.get('final_gini', 'N/A')
            print(f"Loaded {algo_name}: Acc={acc:.4f}, Gini={gini if isinstance(gini, str) else f'{gini:.4f}'}")
        else:
            print(f"Warning: Could not load {algo_name}")

    # 创建输出目录
    output_dir = Path('/home/mumu01/ssd3/wch/code/person/FedSame-new/outputs/synthetic/visualizations')
    output_dir.mkdir(exist_ok=True)

    print(f"\nGenerating visualizations in {output_dir}...")

    # 生成图表
    print("\n1. Accuracy curves...")
    plot_accuracy_curves(results_dict, output_dir)

    print("\n2. Client accuracy boxplot...")
    plot_client_accuracy_boxplot(results_dict, output_dir)

    print("\n3. Client accuracy evolution...")
    plot_client_accuracy_evolution(results_dict, output_dir)

    print("\n4. Task similarity matrices...")
    plot_task_similarity_matrices(results_dict, output_dir)

    print("\n5. Gini coefficient comparison (all algorithms)...")
    plot_gini_comparison(results_dict, output_dir)

    print("\n6. Fairness analysis...")
    plot_fairness_analysis(results_dict, output_dir)

    print("\n7. Summary table (with Gini)...")
    plot_summary_table(results_dict, output_dir)

    print("\n8. Cosine similarity evolution (all algorithms)...")
    plot_cosine_similarity_evolution(results_dict, output_dir)

    print("\n9. Cosine similarity & Gini evolution (FedSame only)...")
    plot_metrics_evolution(results_dict, output_dir)

    print(f"\n✓ All visualizations saved to: {output_dir}")

if __name__ == '__main__':
    main()
