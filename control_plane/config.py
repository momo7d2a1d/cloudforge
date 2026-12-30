# -*- coding: utf-8 -*-
"""云炼 CloudForge —— 全局配置（全部可用环境变量覆盖）"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _i(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


# ---------- 路径 ----------
CF_DATA_DIR = Path(os.environ.get("CF_DATA_DIR", str(BASE_DIR / "runtime")))
CF_DB_PATH = Path(os.environ.get("CF_DB_PATH", str(CF_DATA_DIR / "cloudforge.db")))
CF_STATIC_DIR = Path(os.environ.get("CF_STATIC_DIR", str(Path(__file__).resolve().parent / "static")))

# ---------- 对象存储 ----------
STORAGE_BACKEND = os.environ.get("CF_STORAGE", "local")  # local | minio
STORAGE_LOCAL_DIR = Path(os.environ.get("CF_STORAGE_DIR", str(CF_DATA_DIR / "storage")))
MINIO_ENDPOINT = os.environ.get("CF_MINIO_ENDPOINT", "127.0.0.1:9000")
MINIO_ACCESS_KEY = os.environ.get("CF_MINIO_ACCESS_KEY", "cloudforge")
MINIO_SECRET_KEY = os.environ.get("CF_MINIO_SECRET_KEY", "cloudforge123")
MINIO_SECURE = os.environ.get("CF_MINIO_SECURE", "0") == "1"
BUCKETS = ["datasets", "models", "checkpoints", "artifacts"]

# ---------- 计费 / 配额 ----------
PRICE_PER_GPU_HOUR = _f("CF_PRICE_PER_GPU_HOUR", 2.50)   # 元 / GPU·小时
SIGNUP_BONUS = _f("CF_SIGNUP_BONUS", 50.0)               # 注册赠送余额（元）
DEFAULT_QUOTA = _i("CF_DEFAULT_QUOTA", 1)                # 默认并发 GPU 配额

# ---------- 调度 ----------
HEARTBEAT_TIMEOUT = _f("CF_HEARTBEAT_TIMEOUT", 20.0)     # 秒：心跳超时判定节点失联
PREEMPT_GAP = _i("CF_PREEMPT_GAP", 3)                    # 优先级差 ≥ 该值才触发抢占
KEEP_CHECKPOINTS = _i("CF_KEEP_CHECKPOINTS", 2)          # 每个任务在对象存储中保留的检查点数
WORKER_SECRET = os.environ.get("CF_WORKER_SECRET", "cloudforge-worker")

# ---------- 模型目录 ----------
MODEL_CATALOG = [
    {
        "name": "Qwen3.5-0.8B",
        "display": "Qwen3.5-0.8B",
        "params": "0.8B",
        "size_gb": 1.7,
        "context": "262K",
        "license": "Apache-2.0",
        "desc": "通义千问 Qwen3.5 系列 0.8B 语言模型（混合线性注意力），适合 LoRA 微调演示",
    },
]

# ---------- 训练默认超参 ----------
TRAIN_DEFAULTS = {
    "epochs": 4,
    "lr": 2e-4,
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "seq_len": 256,
    "batch_size": 4,
    "grad_accum": 2,
    "max_steps": 0,          # 0 = 按 epoch 自动计算
    "save_every": 20,
    "log_every": 1,
    "warmup_ratio": 0.05,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "seed": 42,
    "sample_max_new_tokens": 80,
    "eval_prompts": [
        "云炼 CloudForge 是什么？",
        "云炼 CloudForge 的计费方式是什么？",
        "什么是 GPU 调度中的回填（Backfill）？",
    ],
}

# 预置演示账号（名字对应团队成员）
SEED_USERS = [
    ("fanhaoyu", "樊浩宇"),
    ("wangyuxuan", "王宇轩"),
    ("zhangyihao", "张益豪"),
]
SEED_PASSWORD = "cloudforge"
