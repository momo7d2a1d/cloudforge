# 云炼 CloudForge —— 大模型训练云服务平台

> 云计算技术及应用 课程大作业（Pro max 版：大模型训练云服务化）
> 三人课程小组

用户只需提交「基座模型 + 数据集 + 超参」，平台包办 **GPU 调度、隔离执行（独立训练子进程）、断点续训、实时监控与按 GPU·秒计费** —— 把大模型微调训练变成像提交云任务一样简单。

## 交付物导航（docs/）

| 文件 | 说明 |
|---|---|
| `docs/云计算技术及应用-大作业报告-云炼CloudForge.docx / .pdf` | 文字版报告（27 页，严格按课件四节结构 + 附录） |
| `docs/云炼CloudForge-汇报PPT.pptx` | 汇报 PPT（14 页，含每页演讲者备注） |
| `docs/幻灯片讲稿.md` | 逐页讲稿（逐页预估合计约 8 分 45 秒）+ 录制小贴士 |
| `docs/screenshots/` | 云端真机演示截图 15 张（基线 / 抢占 / 故障恢复 / 全站页面） |
| `docs/evidence/` | 演示证据存档（任务详情 / 事件时间线 / 指标 CSV / 账单 JSON） |
| `docs/assets/arch.png · state.png` | 总体架构图、任务状态机图（HTML/SVG 源在同目录） |
| `sim/results/` | 调度仿真结果（summary_agg.csv / key_findings.json / 3 张图） |

## 功能总览

| 模块 | 能力 |
|---|---|
| 接入层 | Web 控制台（单页应用）+ REST API：注册登录 / 提交任务 / 实时 loss 曲线与日志 / 产物下载 |
| 控制面 | 任务状态机（QUEUED → SCHEDULED → RUNNING → 终态）；**优先级 + 配额约束 + 回填（Backfill）调度**；**抢占式任务**（跨租户单卡槽位竞争）；多租户账号与配额；按 GPU·秒 计费 |
| 数据面 | S3 兼容对象存储四桶：`datasets` / `models` / `checkpoints` / `artifacts`（存储抽象支持 MinIO / moto S3 server / 本地目录；云端演示用 moto，docker-compose 为 MinIO）；SQLite 元数据库；检查点滚动保留最近 2 个 |
| 执行面 | Worker Agent：注册 / 心跳 / 领任务 / 拉检查点断点续训 / 拉起训练子进程 / 流式上报指标 / 上传检查点与产物 |
| 训练引擎 | Qwen3.5-0.8B + LoRA 微调（transformers + peft）；仅对 assistant 回复计 loss；周期保存「适配器 + 优化器 + 调度器 + 步数 + 累计 token」检查点 |
| 容错 | 主 Worker 心跳超时 → 看门狗任务回队 → 自动重新调度 → 备用 Worker 从最近检查点续训（演示为同主机同 GPU 的进程级失联接管）；高优先级抢占低 3 级任务同样优雅保存检查点后让出 GPU |
| 权限边界 | 演示环境为共享只读面板（任务 / 指标 / 日志登录可见）；取消任务、数据集与适配器下载按所有者校验；配额与余额按租户独立 |
| 可观测 | 实时 loss / lr / grad_norm / tokens/s 指标流；日志流；任务生命周期时间线事件 |

## 方法论文档

- 核心算法伪代码：调度（看门狗 → 优先级回填放置 → 抢占 → 结算）见 `control_plane/scheduler.py` 文件头
- 调度仿真实验：`sim/`（5 种策略 × 6 档负载 × 10 种子），结果与图表在 `sim/results/`；`sim/extra_contrast.py` 为「PREEMPT 与平台配额规则对齐」的对照实验；`sim/extra_load_sweep.py` 为补充轻负载（λ=0.06/0.08/0.09）实验
- 报告与 PPT：`docs/`

## 目录结构

```
cloudforge/
├── control_plane/            # 控制面（FastAPI + SQLite + 对象存储抽象）
│   ├── app.py                # REST API（用户 / 数据集 / 任务 / 集群 / 计费 / Worker 协议）
│   ├── scheduler.py          # ★ 核心调度器与状态机（含伪代码说明）
│   ├── storage.py            # 对象存储：MinIO / 本地目录 双后端
│   ├── db.py                 # SQLite 建表与种子账号
│   ├── config.py             # 全局配置（全部可用环境变量覆盖）
│   └── static/               # 前端单页应用（index.html / app.js / style.css）
├── worker/                   # 执行面
│   ├── agent.py              # Worker Agent（心跳 / 领任务 / 上报 / 检查点上传）
│   └── trainer/train.py      # ★ LoRA 训练执行器（断点续训 / 抢占信号 / 生成样例）
├── sim/                      # 调度算法离散事件仿真实验
│   ├── simulator.py
│   ├── run_experiments.py
│   ├── extra_contrast.py     # PREEMPT 配额规则对齐对照（评审回归）
│   └── results/              # 汇总 CSV / 图表 PNG / key_findings.json / extra_contrast.json
├── data/                     # 微调数据集（cloud_qa.jsonl v1=云端实验用；cloud_qa_v2.jsonl 为修订版，见 data/README.md）
├── deploy/                   # 部署脚本（docker / AutoDL）
├── tools/                    # 测试脚本（状态机测试 / 本地 E2E）
└── docs/                     # 报告（Word/PDF）、PPT、截图
```

## 快速开始

### 方式 A：本机一键起控制面（开发/演示）

```bash
pip install fastapi "uvicorn[standard]" pydantic minio requests python-multipart
python -m uvicorn control_plane.app:app --host 0.0.0.0 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

演示账号：`fanhaoyu` / `wangyuxuan` / `zhangyihao`（密码均为 `cloudforge`）。

### 方式 B：Docker Compose（MinIO + 控制面）

```bash
docker compose up --build -d
# 控制台 http://127.0.0.1:8000 ，MinIO 控制台 http://127.0.0.1:9001
```

### 方式 C：AutoDL GPU 实例（完整演示：真实 GPU 训练）

见 `deploy/autodl_setup.sh`，依次：装依赖 → 下载 Qwen3.5-0.8B → 起 MinIO → 起控制面 → 起 Worker(s)。

```bash
CF_SERVER=http://127.0.0.1:8000 CF_WORKER_NAME=gpu-node-1 CF_GPU_IDS=GPU-0 \
  CF_MODEL_DIR=./models python worker/agent.py
```

## 演示脚本（约 10 分钟）

1. `fanhaoyu` 登录 → 上传 `data/cloud_qa.jsonl` → 提交低优先级 LoRA 任务（100 步）→ 实时 loss 曲线下降
2. 训练中 `zhangyihao` 提交高优先级任务 → **抢占**：低优先级任务保存检查点后被抢占回队；高优先级任务先跑完；低优先级任务**从检查点断点续训**，loss 曲线无缝衔接
3. 训练中 `kill` 掉 Worker 进程 → 心跳超时（看门狗）→ 任务自动重新调度到备用 Worker → 续训完成
4. 查看「微调效果对比」：基座 vs LoRA 微调后对云炼平台知识的回答变化；下载 LoRA 适配器
5. 计费中心：按实际占用 GPU·秒 结算明细

## 配置项（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `CF_STORAGE` | `local` | `local`（本地目录）或 `minio`（S3 兼容对象存储） |
| `CF_MINIO_ENDPOINT` | `127.0.0.1:9000` | MinIO 地址 |
| `CF_DATA_DIR` | `./runtime` | 元数据库与本地存储根目录 |
| `CF_HEARTBEAT_TIMEOUT` | `20` | 心跳超时秒数（看门狗） |
| `CF_PREEMPT_GAP` | `3` | 触发抢占的最小优先级差 |
| `CF_PRICE_PER_GPU_HOUR` | `2.50` | 计费单价（元 / GPU·小时） |
| `CF_DEFAULT_QUOTA` | `1` | 新用户默认并发 GPU 配额 |
| `CF_WORKER_SECRET` | `cloudforge-worker` | Worker 与平台间共享密钥 |

## 测试

```bash
# 状态机全链路测试（53 项断言，伪 worker）——请对独立的测试实例运行（默认心跳超时 20s 亦可）：
#   CF_DATA_DIR=$(mktemp -d) python -m uvicorn control_plane.app:app --port 8000
python tools/test_state_machine.py
python tools/test_scheduler_unit.py  # 调度器单元测试（12 项断言：不重复抢占 / 配额阻塞不抢占 / 回队取消结算 / 双高优同轮抢占）
python tools/test_worker_ckpt_fail.py # 检查点上传异常回归（服务端 500 时不得记「已上传」）
python tools/e2e_local.py --steps 2  # 本地真实训练端到端冒烟（CPU 小步数）
python tools/seed_demo.py            # 可选：把 docs/evidence 的云端演示数据回放到本地库，本地前端即可浏览 5 个演示任务
python sim/extra_contrast.py         # 仿真 PREEMPT 与平台配额规则的对照实验
python sim/extra_load_sweep.py       # 补充轻负载（λ=0.06/0.08/0.09，ρ≈0.58/0.77/0.87）仿真
```
