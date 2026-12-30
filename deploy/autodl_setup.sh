#!/usr/bin/env bash
# 云炼 CloudForge —— AutoDL GPU 实例部署脚本
# 用法：在实例上进入仓库根目录后执行  bash deploy/autodl_setup.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p runtime/minio runtime/logs models bin

echo "[1/6] 安装 Python 依赖 ..."
python -m pip install -q -U "transformers==5.3.0" "peft==0.22.0" minio fastapi "uvicorn[standard]" \
  python-multipart requests modelscope

echo "[2/6] 准备基座模型 Qwen3.5-0.8B ..."
if [ ! -f models/Qwen3.5-0.8B/config.json ]; then
  modelscope download --model Qwen/Qwen3.5-0.8B --local_dir models/Qwen3.5-0.8B
fi

echo "[3/6] 下载 MinIO 服务端（单二进制）..."
if [ ! -x bin/minio ]; then
  wget -q https://dl.min.io/server/minio/release/linux-amd64/minio -O bin/minio
  chmod +x bin/minio
fi

echo "[4/6] 启动 MinIO（对象存储：datasets / models / checkpoints / artifacts 四桶）..."
MINIO_ROOT_USER=cloudforge MINIO_ROOT_PASSWORD=cloudforge123 \
  nohup bin/minio server runtime/minio --address :9000 --console-address :9001 \
  > runtime/logs/minio.log 2>&1 &
sleep 2

echo "[5/6] 启动控制面（FastAPI，:8000）..."
CF_DATA_DIR=./runtime CF_STORAGE=minio CF_MINIO_ENDPOINT=127.0.0.1:9000 \
  CF_HEARTBEAT_TIMEOUT=12 CF_PRICE_PER_GPU_HOUR=2.50 \
  nohup python -m uvicorn control_plane.app:app --host 0.0.0.0 --port 8000 \
  > runtime/logs/control_plane.log 2>&1 &
sleep 3

echo "[6/6] 启动两个 Worker（主备，共享物理 GPU 槽位 GPU-0）..."
CF_SERVER=http://127.0.0.1:8000 \
  nohup python worker/agent.py --name gpu-node-1 --gpu-ids GPU-0 --model-dir ./models \
  > runtime/logs/worker-gpu-node-1.log 2>&1 &
CF_SERVER=http://127.0.0.1:8000 \
  nohup python worker/agent.py --name gpu-node-2 --gpu-ids GPU-0 --model-dir ./models \
  > runtime/logs/worker-gpu-node-2.log 2>&1 &

sleep 2
echo
echo "部署完成。"
echo "  控制台:  通过 SSH 隧道转发后浏览器访问 http://127.0.0.1:8000"
echo "           本机执行: ssh -CNg -L 8000:127.0.0.1:8000 root@<实例host> -p <端口>"
echo "  进程检查: ps aux | grep -E 'uvicorn|minio|agent.py' | grep -v grep"
echo "  日志目录: runtime/logs/"
