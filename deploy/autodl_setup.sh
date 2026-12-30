#!/usr/bin/env bash
# 云炼 CloudForge —— AutoDL GPU 实例部署脚本（实测可用版本）
# 前置：已 clone 仓库，且 models/Qwen3.5-0.8B 已就位（modelscope 下载或从本地上传）
# 用法：在实例上进入仓库根目录后执行  bash deploy/autodl_setup.sh
set -e
cd "$(dirname "$0")/.."
PY=/root/miniconda3/bin/python
mkdir -p runtime/logs models

echo "[1/4] 安装 Python 依赖（清华镜像；实测阿里云镜像在部分实例返回 403）..."
$PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "transformers==5.3.0" "peft==0.22.0" minio fastapi "uvicorn[standard]" \
  python-multipart requests "moto[server]"
# 注意：若实例预装了不兼容的 kernels / flash-linear-attention 旧包，需先卸载：
#   $PY -m pip uninstall -y kernels flash-linear-attention

echo "[2/4] 准备基座模型 Qwen3.5-0.8B（如缺失则从 ModelScope 下载）..."
if [ ! -f models/Qwen3.5-0.8B/config.json ]; then
  $PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple modelscope
  $PY -m modelscope download --model Qwen/Qwen3.5-0.8B --local_dir models/Qwen3.5-0.8B
fi

echo "[3/4] 停止旧服务并启动对象存储 + 控制面 + 双 Worker（见 deploy/cloud_start.sh）..."
# 说明：S3 兼容对象存储使用 moto server（与 MinIO 同协议）。
#      MinIO 新版社区二进制（AIStor）在无许可时拒绝全部 S3 操作，故云端演示用 moto；
#      本地一键部署（docker-compose.yml）使用 MinIO 官方镜像。
bash deploy/cloud_start.sh

echo "[4/4] 完成。本机执行 SSH 隧道后访问控制台："
echo "  ssh -CNg -L 8000:127.0.0.1:8000 root@<实例host> -p <port>"
echo "  浏览器打开 http://127.0.0.1:8000 （预置账号 fanhaoyu / wangyuxuan / zhangyihao，密码 cloudforge）"
