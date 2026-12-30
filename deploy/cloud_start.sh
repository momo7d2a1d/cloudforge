#!/usr/bin/env bash
# 在 AutoDL 实例上启动 云炼 CloudForge 全部服务（S3 兼容对象存储 + 控制面 + 双 Worker）
set -e
cd /root/cloudforge
mkdir -p runtime/logs
PY=/root/miniconda3/bin/python

# 0) 停止旧服务
pkill -f "moto.server" 2>/dev/null || true
pkill -f "uvicorn control_plane.app" 2>/dev/null || true
pkill -f "worker/agent.py" 2>/dev/null || true
sleep 1

# 1) S3 兼容对象存储（moto S3 server，:9000；S3 API 与 MinIO 一致）
nohup $PY -m moto.server -H 127.0.0.1 -p 9000 > runtime/logs/moto_s3.log 2>&1 &
sleep 2

# 2) 控制面（:8000）
CF_DATA_DIR=./runtime CF_STORAGE=minio CF_MINIO_ENDPOINT=127.0.0.1:9000 \
  CF_HEARTBEAT_TIMEOUT=12 CF_PRICE_PER_GPU_HOUR=2.50 \
  nohup $PY -m uvicorn control_plane.app:app --host 0.0.0.0 --port 8000 > runtime/logs/control_plane.log 2>&1 &
sleep 3

# 3) 双 Worker（主备，共享物理 GPU 槽位 GPU-0）
CF_SERVER=http://127.0.0.1:8000 nohup $PY worker/agent.py --name gpu-node-1 --gpu-ids GPU-0 --model-dir ./models > runtime/logs/worker-gpu-node-1.log 2>&1 &
CF_SERVER=http://127.0.0.1:8000 nohup $PY worker/agent.py --name gpu-node-2 --gpu-ids GPU-0 --model-dir ./models > runtime/logs/worker-gpu-node-2.log 2>&1 &
sleep 2
echo "health: $(curl -s http://127.0.0.1:8000/api/health)"
echo "processes:"
ps aux | grep -E "moto.server|uvicorn control_plane|worker/agent.py" | grep -v grep | awk '{print $2, $12, $13, $14}'
