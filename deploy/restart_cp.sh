#!/usr/bin/env bash
# 只重启控制面（保留数据库与对象存储状态）
cd /root/cloudforge
pkill -f "uvicorn control_plane.app" 2>/dev/null || true
sleep 1
CF_DATA_DIR=./runtime CF_STORAGE=minio CF_MINIO_ENDPOINT=127.0.0.1:9000 \
  CF_HEARTBEAT_TIMEOUT=12 CF_PRICE_PER_GPU_HOUR=2.50 \
  nohup /root/miniconda3/bin/python -m uvicorn control_plane.app:app --host 0.0.0.0 --port 8000 \
  > runtime/logs/control_plane.log 2>&1 < /dev/null &
sleep 3
echo "health: $(curl -s http://127.0.0.1:8000/api/health)"
