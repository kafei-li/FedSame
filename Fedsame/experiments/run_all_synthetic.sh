#!/bin/bash

# 运行所有Synthetic数据集实验
# 包括FedSame和3个基线算法

echo "========================================="
echo "运行Synthetic数据集完整实验"
echo "========================================="

# 设置Python路径
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 1. 运行FedSame
echo ""
echo ">>> [1/4] 运行FedSame..."
python experiments/run_synthetic.py --config configs/synthetic.yaml

# 2. 运行MTPL
echo ""
echo ">>> [2/4] 运行MTPL..."
python experiments/run_baselines_synthetic.py --algorithms mtpl --config configs/synthetic.yaml

# 3. 运行FedBone
echo ""
echo ">>> [3/4] 运行FedBone..."
python experiments/run_baselines_synthetic.py --algorithms fedbone --config configs/synthetic.yaml

# 4. 运行FedEM
echo ""
echo ">>> [4/4] 运行FedEM..."
python experiments/run_baselines_synthetic.py --algorithms fedem --config configs/synthetic.yaml

echo ""
echo "========================================="
echo "所有Synthetic实验已完成！"
echo "结果保存在 outputs/synthetic/ 目录"
echo "========================================="
