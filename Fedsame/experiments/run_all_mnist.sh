#!/bin/bash
# 并行运行4个baseline算法在MNIST数据集上
# GPU 0: FedSame
# GPU 1: MTPL
# GPU 2: FedBone
# GPU 3: FedEM

set -e

PROJECT_ROOT="/home/mumu01/ssd3/wch/code/person/FedSame-new"
cd $PROJECT_ROOT

# 创建日志目录
mkdir -p logs/mnist
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "=========================================="
echo "Starting parallel experiments on MNIST"
echo "Time: $TIMESTAMP"
echo "=========================================="

# GPU 0: FedSame
echo "GPU 0: Running FedSame..."
CUDA_VISIBLE_DEVICES=0 python experiments/run_mnist.py \
    > logs/mnist/fedsame_${TIMESTAMP}.log 2>&1 &
PID_FEDSAME=$!

# GPU 1: MTPL
echo "GPU 1: Running MTPL..."
CUDA_VISIBLE_DEVICES=1 python experiments/run_baselines_mnist.py --algorithms mtpl \
    > logs/mnist/mtpl_${TIMESTAMP}.log 2>&1 &
PID_MTPL=$!

# GPU 2: FedBone
echo "GPU 2: Running FedBone..."
CUDA_VISIBLE_DEVICES=2 python experiments/run_baselines_mnist.py --algorithms fedbone \
    > logs/mnist/fedbone_${TIMESTAMP}.log 2>&1 &
PID_FEDBONE=$!

# GPU 3: FedEM
echo "GPU 3: Running FedEM..."
CUDA_VISIBLE_DEVICES=3 python experiments/run_baselines_mnist.py --algorithms fedem \
    > logs/mnist/fedem_${TIMESTAMP}.log 2>&1 &
PID_FEDEM=$!

echo ""
echo "All experiments started in background:"
echo "  FedSame  (GPU 0, PID: $PID_FEDSAME)"
echo "  MTPL     (GPU 1, PID: $PID_MTPL)"
echo "  FedBone  (GPU 2, PID: $PID_FEDBONE)"
echo "  FedEM    (GPU 3, PID: $PID_FEDEM)"
echo ""
echo "Monitor logs:"
echo "  tail -f logs/mnist/fedsame_${TIMESTAMP}.log"
echo "  tail -f logs/mnist/mtpl_${TIMESTAMP}.log"
echo "  tail -f logs/mnist/fedbone_${TIMESTAMP}.log"
echo "  tail -f logs/mnist/fedem_${TIMESTAMP}.log"
echo ""

# 等待所有任务完成
wait $PID_FEDSAME
echo "✓ FedSame completed"

wait $PID_MTPL
echo "✓ MTPL completed"

wait $PID_FEDBONE
echo "✓ FedBone completed"

wait $PID_FEDEM
echo "✓ FedEM completed"

echo ""
echo "=========================================="
echo "All experiments completed!"
echo "Check results in outputs/mnist/"
echo "=========================================="
