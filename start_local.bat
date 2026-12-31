@echo off
rem 云炼 CloudForge 本地一键启动：控制面(127.0.0.1:8000) + CPU 演示 Worker
rem 用法：双击本文件（或在终端执行 start_local.bat），浏览器打开 http://127.0.0.1:8000
rem 可选环境变量（不设则用下面默认值）：
rem   CF_MODEL_DIR  本地基座模型目录（默认 D:\models\Qwen，其中应有 Qwen3.5-0.8B 子目录）
rem   CF_WORKER_NAME / CF_GPU_IDS / CF_WORK_DIR / CF_DATA_DIR
cd /d "%~dp0"
if not exist runtime\logs mkdir runtime\logs
if not defined CF_MODEL_DIR set "CF_MODEL_DIR=D:\models\Qwen"
if not defined CF_WORKER_NAME set "CF_WORKER_NAME=local-cpu"
if not defined CF_GPU_IDS set "CF_GPU_IDS=GPU-0"
if not defined CF_WORK_DIR set "CF_WORK_DIR=.\runtime\worker_work"
start "cloudforge-control-plane" /min cmd /c "python -m uvicorn control_plane.app:app --host 127.0.0.1 --port 8000 --log-level warning >> runtime\logs\server.log 2>&1"
timeout /t 2 /nobreak >/dev/null
set "CF_SERVER=http://127.0.0.1:8000"
start "cloudforge-worker" /min cmd /c "python worker\agent.py >> runtime\logs\worker-local-cpu.log 2>&1"
timeout /t 2 /nobreak >/dev/null
echo 云炼 CloudForge 已启动：浏览器打开 http://127.0.0.1:8000 （账号 fanhaoyu / wangyuxuan / zhangyihao，密码 cloudforge）
echo 模型目录：%CF_MODEL_DIR%（可用环境变量 CF_MODEL_DIR 覆盖；如本机没有模型，仅控制台/历史任务展示不受影响）
echo 关闭时请关掉两个最小化窗口（cloudforge-control-plane、cloudforge-worker）
