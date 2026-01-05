#!/bin/bash
# CelebA快速实验启动脚本
# 优化目标：1天内完成（~14小时）

# 获取脚本所在目录的父目录（项目根目录）
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

# 切换到项目根目录
cd "$PROJECT_ROOT"

echo "========================================"
echo "CelebA Fast Experiment"
echo "========================================"
echo ""
echo "项目目录: $PROJECT_ROOT"
echo ""
echo "配置优化："
echo "  - 任务数: 20 (40->20)"
echo "  - 轮数: 60 (200->60)"
echo "  - Batch: 320 (128->320)"
echo "  - 三层评估策略"
echo ""
echo "预计时间: ~14小时"
echo "显存使用: ~12GB"
echo ""

# 设置环境变量
export PYTHONPATH="${PYTHONPATH}:$PROJECT_ROOT"

# 检查GPU
echo "检查GPU状态..."
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
echo ""

# 运行实验
echo "启动CelebA快速训练..."
echo ""

python experiments/run_celeba.py --config configs/celeba_fast.yaml

echo ""
echo "实验完成！"
echo "结果保存在: outputs/celeba/fedsame_celeba_fast_<timestamp>/"
