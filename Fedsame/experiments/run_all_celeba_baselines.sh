#!/bin/bash
# 批量运行CelebA基线实验
# 在不同GPU上并行运行以加速

# 获取脚本所在目录的父目录（项目根目录）
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

# 切换到项目根目录
cd "$PROJECT_ROOT"

echo "========================================"
echo "CelebA Baseline Experiments (Fast)"
echo "========================================"
echo ""
echo "将在3个GPU上并行运行:"
echo "  GPU 0: MTPL"
echo "  GPU 1: FedBone"
echo "  GPU 3: FedEM"
echo ""
echo "每个算法预计14小时"
echo "========================================"
echo ""

# 设置环境变量
export PYTHONPATH="${PYTHONPATH}:$PROJECT_ROOT"

# 检查GPU状态
echo "检查GPU状态..."
nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader
echo ""

# 询问用户确认
read -p "开始运行基线实验? (y/n) " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]
then
    echo "已取消"
    exit 1
fi

# 创建日志目录
mkdir -p logs

# 1. 在GPU 0上运行MTPL
echo "启动 MTPL on GPU 0..."
CUDA_VISIBLE_DEVICES=0 nohup python experiments/run_baselines_celeba.py \
    --algorithms mtpl \
    --config configs/celeba_fast.yaml \
    --device cuda:0 \
    > logs/mtpl_celeba_$(date +%Y%m%d_%H%M%S).log 2>&1 &
MTPL_PID=$!
echo "  MTPL PID: $MTPL_PID"
sleep 5

# 2. 在GPU 1上运行FedBone
echo "启动 FedBone on GPU 1..."
CUDA_VISIBLE_DEVICES=1 nohup python experiments/run_baselines_celeba.py \
    --algorithms fedbone \
    --config configs/celeba_fast.yaml \
    --device cuda:0 \
    > logs/fedbone_celeba_$(date +%Y%m%d_%H%M%S).log 2>&1 &
FEDBONE_PID=$!
echo "  FedBone PID: $FEDBONE_PID"
sleep 5

# 3. 在GPU 3上运行FedEM
echo "启动 FedEM on GPU 3..."
CUDA_VISIBLE_DEVICES=3 nohup python experiments/run_baselines_celeba.py \
    --algorithms fedem \
    --config configs/celeba_fast.yaml \
    --device cuda:0 \
    > logs/fedem_celeba_$(date +%Y%m%d_%H%M%S).log 2>&1 &
FEDEM_PID=$!
echo "  FedEM PID: $FEDEM_PID"

echo ""
echo "========================================"
echo "所有基线实验已启动!"
echo "========================================"
echo ""
echo "进程ID:"
echo "  MTPL (GPU 0): $MTPL_PID"
echo "  FedBone (GPU 1): $FEDBONE_PID"
echo "  FedEM (GPU 3): $FEDEM_PID"
echo ""
echo "监控命令:"
echo "  查看日志: tail -f logs/*.log"
echo "  查看GPU: watch -n 5 nvidia-smi"
echo "  查看进程: ps -p $MTPL_PID,$FEDBONE_PID,$FEDEM_PID"
echo ""
echo "停止所有:"
echo "  kill $MTPL_PID $FEDBONE_PID $FEDEM_PID"
echo ""
