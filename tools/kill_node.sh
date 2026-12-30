#!/usr/bin/env bash
# 模拟节点故障：杀掉指定 Worker 进程及其训练子进程（等价于该节点宕机）
NODE=${1:-gpu-node-1}
pkill -9 -f "worker/agent.py --name ${NODE}" || true
pkill -9 -f "worker/trainer/train.py" || true
sleep 0.5
echo "remaining:"
ps aux | grep -E "worker/agent.py|trainer/train.py" | grep -v grep | awk '{print $2, $13, $14, $15}' || true
