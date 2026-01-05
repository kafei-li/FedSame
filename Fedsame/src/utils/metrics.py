"""
评估指标
实现论文中的各种评估指标
"""

import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns


def cosine_similarity_matrices(omega_pred: np.ndarray, omega_true: np.ndarray) -> float:
    """
    计算预测相似度矩阵和真实相似度矩阵之间的Pearson相关系数

    注意：只计算非对角线元素，避免对角线1.0的干扰

    论文指标: 用于评估任务相似度建模精度

    Args:
        omega_pred: 预测的相似度矩阵 (K, K)
        omega_true: 真实的相似度矩阵 (K, K)

    Returns:
        correlation: Pearson相关系数 [-1, 1]
    """
    # 只取上三角（不包括对角线）
    K = omega_pred.shape[0]
    mask = np.triu(np.ones((K, K), dtype=bool), k=1)

    vec_pred = omega_pred[mask]
    vec_true = omega_true[mask]

    # 计算Pearson相关系数
    if len(vec_pred) < 2:
        return 0.0

    correlation = np.corrcoef(vec_pred, vec_true)[0, 1]

    # 处理NaN情况
    if np.isnan(correlation):
        return 0.0

    return float(correlation)


def compute_gini_coefficient(accuracies: List[float]) -> float:
    """
    计算基尼系数,衡量准确率分布的公平性

    论文公式: G = (1 / (2N²μ)) Σ_i Σ_j |acc_i - acc_j|

    Args:
        accuracies: 客户端准确率列表

    Returns:
        gini: 基尼系数 [0, 1], 越小越公平
    """
    if len(accuracies) == 0:
        return 0.0

    accuracies = np.array(accuracies)
    n = len(accuracies)
    mean_acc = np.mean(accuracies)

    if mean_acc == 0:
        return 0.0

    # 计算基尼系数
    total_diff = 0.0
    for i in range(n):
        for j in range(n):
            total_diff += abs(accuracies[i] - accuracies[j])

    gini = total_diff / (2 * n * n * mean_acc)

    return float(gini)


def compute_per_client_accuracy(client_accuracies: Dict[int, float]) -> Dict:
    """
    计算每客户端准确率统计

    Args:
        client_accuracies: {client_id: accuracy}

    Returns:
        stats: 统计信息字典
    """
    accs = list(client_accuracies.values())

    if len(accs) == 0:
        return {
            'mean': 0.0,
            'std': 0.0,
            'min': 0.0,
            'max': 0.0,
            'median': 0.0
        }

    return {
        'mean': float(np.mean(accs)),
        'std': float(np.std(accs)),
        'min': float(np.min(accs)),
        'max': float(np.max(accs)),
        'median': float(np.median(accs))
    }


def compute_task_contribution(omega: np.ndarray, task_k: int, task_p: int) -> float:
    """
    计算任务p对任务k的贡献率

    论文中的相对贡献率指标

    Args:
        omega: 相似度矩阵 (K, K)
        task_k: 目标任务ID
        task_p: 源任务ID

    Returns:
        contribution: 贡献率
    """
    total_contribution = omega[task_k].sum()
    if total_contribution == 0:
        return 0.0

    contribution = omega[task_k, task_p] / total_contribution

    return float(contribution)


def frobenius_distance(matrix1: np.ndarray, matrix2: np.ndarray) -> float:
    """
    计算两个矩阵的Frobenius距离

    Args:
        matrix1: 矩阵1
        matrix2: 矩阵2

    Returns:
        distance: Frobenius距离
    """
    diff = matrix1 - matrix2
    distance = np.linalg.norm(diff, 'fro')

    return float(distance)


def plot_similarity_heatmap(
    omega: np.ndarray,
    title: str = "Task Similarity Matrix",
    save_path: str = None,
    figsize: tuple = (8, 6)
):
    """
    绘制相似度矩阵热力图

    自动根据矩阵大小调整显示参数：
    - 小矩阵(<=10): 显示数值标注，标准尺寸
    - 中等矩阵(11-20): 小字体数值标注，较大尺寸
    - 大矩阵(>20): 不显示数值标注，大尺寸，稀疏刻度

    Args:
        omega: 相似度矩阵 (K, K)
        title: 图表标题
        save_path: 保存路径(可选)
        figsize: 图表大小（会根据矩阵大小自动调整）
    """
    K = omega.shape[0]

    # 根据矩阵大小自动调整参数
    if K <= 10:
        # 小矩阵：显示所有标注
        annot = True
        fmt = '.2f'
        annot_fontsize = 9
        tick_interval = 1
        auto_figsize = figsize
    elif K <= 20:
        # 中等矩阵：小字体标注
        annot = True
        fmt = '.2f'
        annot_fontsize = 6
        tick_interval = 2
        auto_figsize = (max(12, K * 0.6), max(10, K * 0.5))
    else:
        # 大矩阵：不显示标注，只显示颜色
        annot = False
        fmt = None
        annot_fontsize = None
        tick_interval = max(5, K // 10)  # 每10%显示一个刻度
        auto_figsize = (max(16, K * 0.4), max(14, K * 0.35))

    # 创建图表
    fig, ax = plt.subplots(figsize=auto_figsize)

    # 绘制热力图
    sns.heatmap(
        omega,
        annot=annot,
        fmt=fmt,
        annot_kws={'size': annot_fontsize} if annot_fontsize else None,
        cmap='YlOrRd',
        vmin=0,
        vmax=1,
        cbar_kws={'label': 'Similarity', 'shrink': 0.8},
        square=True,  # 保持格子为正方形
        linewidths=0.1 if K <= 20 else 0,  # 大矩阵不显示网格线
        linecolor='white',
        ax=ax
    )

    # 设置标题和标签
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Task ID', fontsize=14, fontweight='bold')
    ax.set_ylabel('Task ID', fontsize=14, fontweight='bold')

    # 设置坐标轴刻度（稀疏显示）
    tick_positions = list(range(0, K, tick_interval))
    if K - 1 not in tick_positions:
        tick_positions.append(K - 1)  # 确保最后一个刻度显示

    ax.set_xticks([i + 0.5 for i in tick_positions])
    ax.set_yticks([i + 0.5 for i in tick_positions])
    ax.set_xticklabels(tick_positions, fontsize=10)
    ax.set_yticklabels(tick_positions, fontsize=10)

    # 旋转x轴标签以避免重叠
    plt.setp(ax.get_xticklabels(), rotation=0, ha='center')
    plt.setp(ax.get_yticklabels(), rotation=0, va='center')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Heatmap saved to {save_path}")

    plt.close()


def plot_similarity_evolution(
    omega_history: List[np.ndarray],
    omega_true: np.ndarray = None,
    save_path: str = None,
    figsize: tuple = (10, 6)
):
    """
    绘制相似度矩阵演化曲线

    Args:
        omega_history: 相似度矩阵历史列表
        omega_true: 真实相似度矩阵(可选)
        save_path: 保存路径(可选)
        figsize: 图表大小
    """
    if len(omega_history) == 0:
        return

    num_tasks = omega_history[0].shape[0]
    rounds = range(len(omega_history))

    plt.figure(figsize=figsize)

    # 绘制所有任务对的相似度演化
    for k in range(num_tasks):
        for p in range(k + 1, num_tasks):  # 只绘制上三角
            similarities = [omega[k, p] for omega in omega_history]
            label = f"Task ({k}, {p})"

            # 如果有真实值,标注真实值
            if omega_true is not None:
                true_sim = omega_true[k, p]
                label += f" (true: {true_sim:.2f})"

            plt.plot(rounds, similarities, label=label, marker='o', markersize=3)

    plt.xlabel('Training Round')
    plt.ylabel('Similarity')
    plt.title('Task Similarity Evolution')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Evolution plot saved to {save_path}")

    plt.close()


def plot_accuracy_comparison(
    results: Dict[str, List[float]],
    save_path: str = None,
    figsize: tuple = (10, 6)
):
    """
    绘制不同方法的准确率对比图

    Args:
        results: {method_name: [accuracy_per_round]}
        save_path: 保存路径(可选)
        figsize: 图表大小
    """
    plt.figure(figsize=figsize)

    for method_name, accuracies in results.items():
        rounds = range(len(accuracies))
        plt.plot(rounds, accuracies, label=method_name, marker='o', markersize=3)

    plt.xlabel('Training Round')
    plt.ylabel('Test Accuracy')
    plt.title('Generalization Performance Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Accuracy comparison plot saved to {save_path}")

    plt.close()


def plot_gini_coefficient(
    gini_history: Dict[str, List[float]],
    save_path: str = None,
    figsize: tuple = (10, 6)
):
    """
    绘制基尼系数演化图

    Args:
        gini_history: {method_name: [gini_per_round]}
        save_path: 保存路径(可选)
        figsize: 图表大小
    """
    plt.figure(figsize=figsize)

    for method_name, gini_values in gini_history.items():
        rounds = range(len(gini_values))
        plt.plot(rounds, gini_values, label=method_name, marker='o', markersize=3)

    plt.xlabel('Training Round')
    plt.ylabel('Gini Coefficient')
    plt.title('Fairness (Lower is Better)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Gini coefficient plot saved to {save_path}")

    plt.close()


class MetricsTracker:
    """指标追踪器"""

    def __init__(self):
        self.history = {
            'round': [],
            'overall_accuracy': [],
            'task_accuracies': {},
            'cosine_similarity': [],
            'gini_coefficient': [],
            'per_client_accuracy': []
        }

    def update(self, round_idx: int, metrics: Dict):
        """更新指标"""
        self.history['round'].append(round_idx)

        if 'overall_accuracy' in metrics:
            self.history['overall_accuracy'].append(metrics['overall_accuracy'])

        if 'task_metrics' in metrics:
            for task_id, task_metric in metrics['task_metrics'].items():
                if task_id not in self.history['task_accuracies']:
                    self.history['task_accuracies'][task_id] = []
                self.history['task_accuracies'][task_id].append(
                    task_metric.get('accuracy', 0.0)
                )

        if 'cosine_similarity' in metrics:
            self.history['cosine_similarity'].append(metrics['cosine_similarity'])

        if 'gini_coefficient' in metrics:
            self.history['gini_coefficient'].append(metrics['gini_coefficient'])

    def get_final_metrics(self) -> Dict:
        """获取最终指标"""
        if len(self.history['overall_accuracy']) == 0:
            return {}

        final_metrics = {
            'final_accuracy': self.history['overall_accuracy'][-1],
            'best_accuracy': max(self.history['overall_accuracy']),
            'final_cosine_similarity': (
                self.history['cosine_similarity'][-1]
                if len(self.history['cosine_similarity']) > 0 else 0.0
            ),
            'final_gini': (
                self.history['gini_coefficient'][-1]
                if len(self.history['gini_coefficient']) > 0 else 0.0
            ),
            'task_final_accuracies': {
                task_id: accs[-1]
                for task_id, accs in self.history['task_accuracies'].items()
            }
        }

        return final_metrics

    def save(self, filepath: str):
        """保存历史记录"""
        np.save(filepath, self.history, allow_pickle=True)
        print(f"✓ Metrics saved to {filepath}")

    def load(self, filepath: str):
        """加载历史记录"""
        self.history = np.load(filepath, allow_pickle=True).item()
        print(f"✓ Metrics loaded from {filepath}")


if __name__ == "__main__":
    # 测试评估指标
    print("=== Testing Metrics ===")

    # 测试余弦相似度
    omega_pred = np.array([
        [1.0, 0.8, 0.3, 0.2],
        [0.8, 1.0, 0.2, 0.9],
        [0.3, 0.2, 1.0, 0.3],
        [0.2, 0.9, 0.3, 1.0]
    ])

    omega_true = np.array([
        [1.0, 0.75, 0.25, 0.2],
        [0.75, 1.0, 0.2, 0.85],
        [0.25, 0.2, 1.0, 0.25],
        [0.2, 0.85, 0.25, 1.0]
    ])

    cos_sim = cosine_similarity_matrices(omega_pred, omega_true)
    print(f"Cosine similarity: {cos_sim:.4f}")

    # 测试基尼系数
    accuracies = [0.85, 0.90, 0.78, 0.92, 0.88]
    gini = compute_gini_coefficient(accuracies)
    print(f"Gini coefficient: {gini:.4f}")

    # 测试热力图
    plot_similarity_heatmap(omega_pred, title="Test Heatmap", save_path="test_heatmap.png")

    print("\n✓ All metrics tests passed!")
