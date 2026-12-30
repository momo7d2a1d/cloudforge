# -*- coding: utf-8 -*-
"""云炼 CloudForge —— SQLite 元数据库：建表、连接、种子数据"""
import hashlib
import secrets
import sqlite3
import threading
import time

from . import config

STATE_LOCK = threading.RLock()   # 保护调度/状态迁移的临界区

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT UNIQUE NOT NULL,
  salt TEXT NOT NULL,
  pw_hash TEXT NOT NULL,
  display_name TEXT NOT NULL,
  quota_gpus INTEGER NOT NULL DEFAULT 1,
  balance REAL NOT NULL DEFAULT 50.0,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tokens(
  token TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets(
  id TEXT PRIMARY KEY,
  user_id INTEGER,
  name TEXT NOT NULL,
  filename TEXT,
  num_rows INTEGER NOT NULL DEFAULT 0,
  size_bytes INTEGER NOT NULL DEFAULT 0,
  object_key TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL,
  name TEXT NOT NULL,
  status TEXT NOT NULL,
  priority INTEGER NOT NULL DEFAULT 5,
  base_model TEXT NOT NULL,
  dataset_id TEXT,
  config_json TEXT NOT NULL,
  gpus INTEGER NOT NULL DEFAULT 1,
  worker_id TEXT,
  gpu_slot TEXT,
  created_at REAL NOT NULL,
  started_at REAL,
  finished_at REAL,
  running_since REAL,
  current_step INTEGER NOT NULL DEFAULT 0,
  max_steps INTEGER NOT NULL DEFAULT 0,
  save_every INTEGER NOT NULL DEFAULT 20,
  resume_count INTEGER NOT NULL DEFAULT 0,
  preempt_requested INTEGER NOT NULL DEFAULT 0,
  cancel_requested INTEGER NOT NULL DEFAULT 0,
  acc_gpu_seconds REAL NOT NULL DEFAULT 0,
  billed INTEGER NOT NULL DEFAULT 0,
  cost_yuan REAL NOT NULL DEFAULT 0,
  error TEXT,
  artifact_key TEXT,
  artifact_size INTEGER,
  samples_json TEXT,
  final_loss REAL,
  tokens_per_sec REAL
);
CREATE TABLE IF NOT EXISTS job_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  ts REAL NOT NULL,
  type TEXT NOT NULL,
  message TEXT
);
CREATE TABLE IF NOT EXISTS metrics(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  step INTEGER,
  loss REAL,
  lr REAL,
  grad_norm REAL,
  tokens_per_sec REAL,
  ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  ts REAL NOT NULL,
  line TEXT
);
CREATE TABLE IF NOT EXISTS billing(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT,
  user_id INTEGER,
  gpu_seconds REAL,
  rate_per_hour REAL,
  amount REAL,
  ts REAL,
  note TEXT
);
CREATE TABLE IF NOT EXISTS workers(
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  hostname TEXT,
  gpu_ids TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'online',
  last_hb REAL,
  current_job_id TEXT,
  registered_at REAL,
  total_jobs INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_metrics_job ON metrics(job_id, step);
CREATE INDEX IF NOT EXISTS idx_logs_job ON logs(job_id, id);
CREATE INDEX IF NOT EXISTS idx_events_job ON job_events(job_id, id);
"""


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(config.CF_DB_PATH), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=15000")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def hash_password(password: str, salt: str) -> str:
    return hashlib.sha256((salt + ":" + password).encode("utf-8")).hexdigest()


def init_db() -> None:
    config.CF_DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = get_conn()
    try:
        conn.executescript(SCHEMA)
        now = time.time()
        for username, display in config.SEED_USERS:
            row = conn.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
            if row is None:
                salt = secrets.token_hex(8)
                conn.execute(
                    "INSERT INTO users(username, salt, pw_hash, display_name, quota_gpus, balance, created_at)"
                    " VALUES(?,?,?,?,?,?,?)",
                    (username, salt, hash_password(config.SEED_PASSWORD, salt), display,
                     config.DEFAULT_QUOTA, config.SIGNUP_BONUS, now),
                )
        conn.commit()
    finally:
        conn.close()
