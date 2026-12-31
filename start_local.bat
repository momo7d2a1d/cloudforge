@echo off
rem 云炼 CloudForge 本地一键启动：控制面(127.0.0.1:8000) + CPU 演示 Worker
rem 用法：双击本文件（或在终端执行 start_local.bat），浏览器打开 http://127.0.0.1:8000
cd /d "%~dp0"
if not exist runtime\logs mkdir runtime\logs
start "cloudforge-control-plane" /min cmd /c "python -m uvicorn control_plane.app:app --host 127.0.0.1 --port 8000 --log-level warning >> runtime\logs\server.log 2>&1"
timeout /t 2 /nobreak >nul
set CF_SERVER=http://127.0.0.1:8000
set CF_WORKER_NAME=local-cpu
set CF_GPU_IDS=GPU-0
set CF_MODEL_DIR=D:/models/Qwen
set CF_WORK_DIR=./runtime/worker_work
start "cloudforge-worker" /min cmd /c "python worker\agent.py >> runtime\logs\worker-local-cpu.log 2>&1"
timeout /t 2 /nobreak >nul
echo 云炼 CloudForge 已启动：浏览器打开 http://127.0.0.1:8000 （账号 fanhaoyu / wangyuxuan / zhangyihao，密码 cloudforge）
echo 关闭时请关掉两个最小化窗口（cloudforge-control-plane、cloudforge-worker）
