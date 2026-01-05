"""
从npy文件生成可视化图片
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

def generate_accuracy_plot(results, output_dir, algo_name):
    """生成准确率曲线图"""
    rounds = list(range(1, len(results) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(rounds, results, marker='o', linewidth=2, markersize=4)
    plt.xlabel('Communication Round', fontsize=12)
    plt.ylabel('Test Accuracy', fontsize=12)
    plt.title(f'{algo_name} - Test Accuracy vs Communication Round', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'accuracy_curve.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {plot_path}")

def process_experiment(exp_dir):
    """处理单个实验目录"""
    exp_path = Path(exp_dir)
    if not exp_path.exists():
        print(f"Directory not found: {exp_dir}")
        return

    # 读取final_results.npy
    npy_file = exp_path / 'final_results.npy'
    if not npy_file.exists():
        print(f"No final_results.npy in {exp_dir}")
        return

    print(f"\nProcessing: {exp_dir}")

    # 加载数据
    data = np.load(npy_file, allow_pickle=True).item()
    results = data.get('history', data.get('results', []))

    if len(results) == 0:
        print(f"  No results found in {npy_file}")
        return

    print(f"  Found {len(results)} rounds of data")
    print(f"  Best accuracy: {max(results):.4f}")
    print(f"  Final accuracy: {results[-1]:.4f}")

    # 提取算法名
    algo_name = exp_path.name.split('_mnist_')[0].upper()

    # 创建plots目录
    plots_dir = exp_path / 'plots'
    plots_dir.mkdir(exist_ok=True)

    # 生成图片
    generate_accuracy_plot(results, plots_dir, algo_name)

def main():
    # 处理所有最新的实验
    base_dir = Path('/home/mumu01/ssd3/wch/code/person/FedSame-new/outputs/mnist')

    # 找到最新的实验目录
    experiments = [
        'mtpl_mnist_20251103_185725',
        'fedbone_mnist_20251103_185725',
        'fedem_mnist_20251103_185724',
    ]

    for exp in experiments:
        exp_path = base_dir / exp
        process_experiment(exp_path)

    print("\n✓ All plots generated!")

if __name__ == '__main__':
    main()
