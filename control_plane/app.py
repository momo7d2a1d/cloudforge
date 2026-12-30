# -*- coding: utf-8 -*-
"""云炼 CloudForge —— 控制面 REST API（FastAPI）

分组：
  /api/auth/*            用户注册 / 登录
  /api/me                个人信息 / 充值
  /api/models            模型目录
  /api/datasets          数据集上传 / 列表 / 下载
  /api/jobs              训练任务提交 / 列表 / 详情 / 指标 / 日志 / 事件 / 取消 / 产物
  /api/cluster           集群视图（节点、GPU 槽位、队列）
  /api/billing           计费账单
  /api/workers/*         Worker Agent 上报协议（注册 / 心跳 / 进度 / 检查点 / 产物 / 结束）
"""
import json
import secrets
import time
import uuid
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config
from .db import STATE_LOCK, get_conn, hash_password, init_db
from .scheduler import ACTIVE_STATUSES, TERMINAL_STATUSES, cancel_job, log_event, schedule_once, start_job, stop_job
from .storage import get_storage

app = FastAPI(title="云炼 CloudForge", version="1.0.0")


@app.on_event("startup")
def _startup():
    init_db()
    get_storage()


# ==========================================================================
# 通用工具
# ==========================================================================
def _token_of(request: Request) -> str:
    h = request.headers.get("authorization", "")
    return h[7:].strip() if h.lower().startswith("bearer ") else ""


def _auth(request: Request, conn):
    tok = _token_of(request)
    row = conn.execute(
        "SELECT u.* FROM tokens t JOIN users u ON u.id=t.user_id WHERE t.token=?", (tok,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="未登录或登录已失效")
    return row


def _check_worker(request: Request):
    if request.headers.get("x-worker-secret") != config.WORKER_SECRET:
        raise HTTPException(status_code=401, detail="worker secret 无效")


def _user_public(conn, u) -> dict:
    used = conn.execute(
        "SELECT COALESCE(SUM(gpus),0) s FROM jobs WHERE user_id=? AND status IN ('SCHEDULED','RUNNING')",
        (u["id"],),
    ).fetchone()["s"]
    return {
        "id": u["id"], "username": u["username"], "display_name": u["display_name"],
        "quota_gpus": u["quota_gpus"], "quota_used": used, "balance": round(u["balance"], 4),
        "price_per_hour": config.PRICE_PER_GPU_HOUR,
    }


def _job_public(conn, row, detail: bool = False) -> dict:
    owner = conn.execute("SELECT display_name FROM users WHERE id=?", (row["user_id"],)).fetchone()
    ds = None
    if row["dataset_id"]:
        d = conn.execute("SELECT name, num_rows FROM datasets WHERE id=?", (row["dataset_id"],)).fetchone()
        ds = dict(d) if d else None
    acc = row["acc_gpu_seconds"] or 0.0
    if row["status"] == "RUNNING" and row["running_since"]:
        acc += max(0.0, time.time() - row["running_since"])
    out = {
        "id": row["id"], "name": row["name"], "status": row["status"], "priority": row["priority"],
        "user_id": row["user_id"], "owner": owner["display_name"] if owner else "?",
        "base_model": row["base_model"], "dataset_id": row["dataset_id"],
        "dataset_name": ds["name"] if ds else None, "dataset_rows": ds["num_rows"] if ds else None,
        "gpus": row["gpus"], "worker_id": row["worker_id"], "gpu_slot": row["gpu_slot"],
        "created_at": row["created_at"], "started_at": row["started_at"], "finished_at": row["finished_at"],
        "current_step": row["current_step"], "max_steps": row["max_steps"], "save_every": row["save_every"],
        "resume_count": row["resume_count"], "preempt_requested": bool(row["preempt_requested"]),
        "cancel_requested": bool(row["cancel_requested"]),
        "acc_gpu_seconds": round(acc, 1), "cost_yuan": row["cost_yuan"], "error": row["error"],
        "final_loss": row["final_loss"], "tokens_per_sec": row["tokens_per_sec"],
        "artifact_size": row["artifact_size"], "has_artifact": bool(row["artifact_key"]),
        "live_cost_yuan": round(acc * config.PRICE_PER_GPU_HOUR / 3600.0, 4),
    }
    if detail:
        try:
            out["config"] = json.loads(row["config_json"])
        except Exception:
            out["config"] = {}
        try:
            out["samples"] = json.loads(row["samples_json"]) if row["samples_json"] else []
        except Exception:
            out["samples"] = []
    return out


def _dataset_public(conn, row) -> dict:
    owner = conn.execute("SELECT display_name FROM users WHERE id=?", (row["user_id"],)).fetchone()
    return {
        "id": row["id"], "name": row["name"], "filename": row["filename"], "num_rows": row["num_rows"],
        "size_bytes": row["size_bytes"], "created_at": row["created_at"],
        "owner": owner["display_name"] if owner else "?",
    }


# ==========================================================================
# 认证
# ==========================================================================
class RegisterIn(BaseModel):
    username: str
    password: str
    display_name: str = ""


class LoginIn(BaseModel):
    username: str
    password: str


def _issue_token(conn, user_id: int) -> str:
    tok = secrets.token_hex(24)
    conn.execute("INSERT INTO tokens(token, user_id, created_at) VALUES(?,?,?)", (tok, user_id, time.time()))
    return tok


@app.post("/api/auth/register")
def api_register(body: RegisterIn):
    username = body.username.strip()
    if not (3 <= len(username) <= 24) or not all(c.isalnum() or c == "_" for c in username):
        raise HTTPException(400, "用户名需为 3-24 位字母/数字/下划线")
    if len(body.password) < 4:
        raise HTTPException(400, "密码至少 4 位")
    conn = get_conn()
    try:
        if conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            raise HTTPException(400, "用户名已存在")
        salt = secrets.token_hex(8)
        cur = conn.execute(
            "INSERT INTO users(username, salt, pw_hash, display_name, quota_gpus, balance, created_at)"
            " VALUES(?,?,?,?,?,?,?)",
            (username, salt, hash_password(body.password, salt),
             body.display_name.strip() or username, config.DEFAULT_QUOTA, config.SIGNUP_BONUS, time.time()),
        )
        conn.commit()
        tok = _issue_token(conn, cur.lastrowid)
        conn.commit()
        u = conn.execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone()
        return {"token": tok, "user": _user_public(conn, u)}
    finally:
        conn.close()


@app.post("/api/auth/login")
def api_login(body: LoginIn):
    conn = get_conn()
    try:
        u = conn.execute("SELECT * FROM users WHERE username=?", (body.username.strip(),)).fetchone()
        if u is None or u["pw_hash"] != hash_password(body.password, u["salt"]):
            raise HTTPException(401, "用户名或密码错误")
        tok = _issue_token(conn, u["id"])
        conn.commit()
        return {"token": tok, "user": _user_public(conn, u)}
    finally:
        conn.close()


@app.get("/api/me")
def api_me(request: Request):
    conn = get_conn()
    try:
        u = _auth(request, conn)
        return _user_public(conn, u)
    finally:
        conn.close()


class RechargeIn(BaseModel):
    amount: float


@app.post("/api/me/recharge")
def api_recharge(request: Request, body: RechargeIn):
    conn = get_conn()
    try:
        u = _auth(request, conn)
        amount = round(max(0.01, min(float(body.amount), 1000.0)), 2)
        with STATE_LOCK:
            conn.execute("UPDATE users SET balance = balance + ? WHERE id=?", (amount, u["id"]))
            conn.execute(
                "INSERT INTO billing(job_id, user_id, gpu_seconds, rate_per_hour, amount, ts, note)"
                " VALUES(NULL,?,0,?,?,?,?)",
                (u["id"], config.PRICE_PER_GPU_HOUR, -amount, time.time(), f"在线充值 +{amount:.2f} 元（演示）"),
            )
            conn.commit()
        return _user_public(conn, conn.execute("SELECT * FROM users WHERE id=?", (u["id"],)).fetchone())
    finally:
        conn.close()


@app.get("/api/models")
def api_models():
    return config.MODEL_CATALOG


# ==========================================================================
# 数据集
# ==========================================================================
@app.get("/api/datasets")
def api_datasets(request: Request):
    conn = get_conn()
    try:
        u = _auth(request, conn)
        rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        return [dict(_dataset_public(conn, r), mine=(r["user_id"] == u["id"])) for r in rows]
    finally:
        conn.close()


@app.post("/api/datasets")
async def api_dataset_upload(request: Request, name: str = Form(...), file: UploadFile = File(...)):
    conn = get_conn()
    try:
        u = _auth(request, conn)
        raw = await file.read()
        if len(raw) > 20 * 1024 * 1024:
            raise HTTPException(400, "数据集文件不能超过 20MB")
        rows = 0
        for i, line in enumerate(raw.decode("utf-8-sig", errors="strict").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                raise HTTPException(400, f"第 {i} 行不是合法 JSON")
            if not isinstance(obj, dict) or "instruction" not in obj or "output" not in obj:
                raise HTTPException(400, f"第 {i} 行缺少 instruction / output 字段")
            rows += 1
        if rows == 0:
            raise HTTPException(400, "数据集为空")
        ds_id = "d-" + uuid.uuid4().hex[:6]
        key = f"{ds_id}.jsonl"
        get_storage().put_bytes("datasets", key, raw)
        conn.execute(
            "INSERT INTO datasets(id, user_id, name, filename, num_rows, size_bytes, object_key, created_at)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (ds_id, u["id"], name.strip() or (file.filename or "dataset"), file.filename or "data.jsonl",
             rows, len(raw), key, time.time()),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM datasets WHERE id=?", (ds_id,)).fetchone()
        return _dataset_public(conn, row)
    finally:
        conn.close()


@app.get("/api/datasets/{ds_id}/download")
def api_dataset_download(ds_id: str, request: Request):
    conn = get_conn()
    try:
        is_worker = request.headers.get("x-worker-secret") == config.WORKER_SECRET
        user = None if is_worker else _auth(request, conn)
        row = conn.execute("SELECT * FROM datasets WHERE id=?", (ds_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "数据集不存在")
        if not is_worker and row["user_id"] != user["id"]:
            raise HTTPException(403, "只有数据集所有者可以下载该数据集（演示环境任务面板共享只读，下载按所有者校验）")
        data = get_storage().get_bytes("datasets", row["object_key"])
        return Response(content=data, media_type="application/jsonl",
                        headers={"Content-Disposition": f'attachment; filename="{row["object_key"]}"'})
    finally:
        conn.close()


# ==========================================================================
# 训练任务
# ==========================================================================
class JobIn(BaseModel):
    name: str
    base_model: str
    dataset_id: str
    priority: int = 5
    config: dict = {}


def _sanitize_config(raw: dict, num_rows: int) -> tuple:
    cfg = dict(config.TRAIN_DEFAULTS)
    cfg.update({k: v for k, v in (raw or {}).items() if k in cfg})

    def clampf(v, lo, hi, cast=float):
        try:
            return max(lo, min(hi, cast(v)))
        except Exception:
            return lo

    cfg["epochs"] = clampf(cfg["epochs"], 1, 20, int)
    cfg["lr"] = clampf(cfg["lr"], 1e-6, 5e-3, float)
    cfg["lora_r"] = clampf(cfg["lora_r"], 4, 64, int)
    cfg["lora_alpha"] = clampf(cfg["lora_alpha"], 4, 128, int)
    cfg["seq_len"] = clampf(cfg["seq_len"], 64, 2048, int)
    cfg["batch_size"] = clampf(cfg["batch_size"], 1, 16, int)
    cfg["grad_accum"] = clampf(cfg["grad_accum"], 1, 16, int)
    cfg["max_steps"] = clampf(cfg["max_steps"], 0, 5000, int)
    cfg["save_every"] = clampf(cfg["save_every"], 1, 1000, int)
    cfg["log_every"] = clampf(cfg["log_every"], 1, 100, int)
    cfg["seed"] = clampf(cfg["seed"], 0, 2 ** 31, int)
    cfg["sample_max_new_tokens"] = clampf(cfg["sample_max_new_tokens"], 16, 512, int)
    cfg["lora_dropout"] = clampf(cfg["lora_dropout"], 0.0, 0.5, float)
    cfg["warmup_ratio"] = clampf(cfg["warmup_ratio"], 0.0, 0.3, float)
    cfg["weight_decay"] = clampf(cfg["weight_decay"], 0.0, 0.3, float)
    cfg["max_grad_norm"] = clampf(cfg["max_grad_norm"], 0.1, 10.0, float)
    if not isinstance(cfg.get("eval_prompts"), list) or not cfg["eval_prompts"]:
        cfg["eval_prompts"] = list(config.TRAIN_DEFAULTS["eval_prompts"])
    steps_per_epoch = max(1, num_rows // (cfg["batch_size"] * cfg["grad_accum"]))
    auto_steps = steps_per_epoch * cfg["epochs"]
    total = min(cfg["max_steps"], auto_steps) if cfg["max_steps"] > 0 else auto_steps
    cfg["max_steps"] = total
    return cfg, total


@app.post("/api/jobs")
def api_job_submit(request: Request, body: JobIn):
    conn = get_conn()
    try:
        u = _auth(request, conn)
        if body.base_model not in [m["name"] for m in config.MODEL_CATALOG]:
            raise HTTPException(400, "不支持的基座模型")
        ds = conn.execute("SELECT * FROM datasets WHERE id=?", (body.dataset_id,)).fetchone()
        if ds is None:
            raise HTTPException(400, "数据集不存在")
        priority = max(1, min(9, int(body.priority)))
        cfg, total = _sanitize_config(body.config, ds["num_rows"])
        job_id = "j-" + uuid.uuid4().hex[:6]
        with STATE_LOCK:
            conn.execute(
                "INSERT INTO jobs(id, user_id, name, status, priority, base_model, dataset_id, config_json,"
                " gpus, created_at, max_steps, save_every) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (job_id, u["id"], body.name.strip() or job_id, "QUEUED", priority, body.base_model,
                 body.dataset_id, json.dumps(cfg, ensure_ascii=False), 1, time.time(), total, cfg["save_every"]),
            )
            log_event(conn, job_id, "CREATED",
                      f"提交训练任务：基座 {body.base_model}，数据集「{ds['name']}」({ds['num_rows']} 条)，"
                      f"LoRA r={cfg['lora_r']}，共 {total} 步，优先级 {priority}")
            schedule_once(conn, time.time())
            conn.commit()
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return _job_public(conn, row, detail=True)
    finally:
        conn.close()


@app.get("/api/jobs")
def api_jobs(request: Request, limit: int = 100):
    conn = get_conn()
    try:
        _auth(request, conn)
        rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (max(1, min(limit, 500)),)).fetchall()
        return [_job_public(conn, r) for r in rows]
    finally:
        conn.close()


def _get_job_or_404(conn, job_id: str):
    row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "任务不存在")
    return row


@app.get("/api/jobs/{job_id}")
def api_job_detail(job_id: str, request: Request):
    conn = get_conn()
    try:
        _auth(request, conn)
        row = _get_job_or_404(conn, job_id)
        return _job_public(conn, row, detail=True)
    finally:
        conn.close()


@app.get("/api/jobs/{job_id}/events")
def api_job_events(job_id: str, request: Request):
    conn = get_conn()
    try:
        _auth(request, conn)
        _get_job_or_404(conn, job_id)
        rows = conn.execute("SELECT id, ts, type, message FROM job_events WHERE job_id=? ORDER BY id", (job_id,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@app.get("/api/jobs/{job_id}/metrics")
def api_job_metrics(job_id: str, request: Request, after: int = 0):
    conn = get_conn()
    try:
        _auth(request, conn)
        _get_job_or_404(conn, job_id)
        rows = conn.execute(
            "SELECT id, step, loss, lr, grad_norm, tokens_per_sec, ts FROM metrics"
            " WHERE job_id=? AND id>? ORDER BY id LIMIT 5000", (job_id, after),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@app.get("/api/jobs/{job_id}/logs")
def api_job_logs(job_id: str, request: Request, after: int = 0, limit: int = 400):
    conn = get_conn()
    try:
        _auth(request, conn)
        _get_job_or_404(conn, job_id)
        rows = conn.execute(
            "SELECT id, ts, line FROM logs WHERE job_id=? AND id>? ORDER BY id LIMIT ?",
            (job_id, after, max(1, min(limit, 2000))),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str, request: Request):
    conn = get_conn()
    try:
        u = _auth(request, conn)
        with STATE_LOCK:
            res = cancel_job(conn, job_id, u["id"])
        if not res.get("ok"):
            raise HTTPException(400, res.get("error", "取消失败"))
        conn.commit()
        return res
    finally:
        conn.close()


@app.get("/api/jobs/{job_id}/artifact")
def api_job_artifact(job_id: str, request: Request):
    conn = get_conn()
    try:
        u = _auth(request, conn)
        row = _get_job_or_404(conn, job_id)
        if row["user_id"] != u["id"]:
            raise HTTPException(403, "只有任务所有者可以下载该任务的适配器产物")
        if not row["artifact_key"]:
            raise HTTPException(404, "产物尚未生成")
        data = get_storage().get_bytes("artifacts", row["artifact_key"])
        return Response(content=data, media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{row["id"]}-adapter.zip"'})
    finally:
        conn.close()


# ==========================================================================
# 集群视图 & 计费
# ==========================================================================
@app.get("/api/cluster")
def api_cluster(request: Request):
    conn = get_conn()
    try:
        _auth(request, conn)
        now = time.time()
        workers = []
        slot_claims = {}
        for w in conn.execute("SELECT * FROM workers ORDER BY id").fetchall():
            gids = json.loads(w["gpu_ids"] or "[]")
            workers.append({
                "id": w["id"], "name": w["name"], "hostname": w["hostname"], "gpu_ids": gids,
                "status": w["status"], "last_hb": w["last_hb"],
                "hb_age": round(now - (w["last_hb"] or now), 1),
                "current_job_id": w["current_job_id"], "total_jobs": w["total_jobs"],
            })
            if w["status"] == "online":
                for g in gids:
                    slot_claims.setdefault(g, w["id"])
        active = {r["gpu_slot"]: r for r in conn.execute(
            "SELECT * FROM jobs WHERE status IN ('SCHEDULED','RUNNING') AND gpu_slot IS NOT NULL"
        ).fetchall()}
        slots = []
        for g in sorted(slot_claims):
            j = active.get(g)
            slots.append({
                "gpu_id": g, "worker_id": slot_claims[g], "busy": j is not None,
                "job": _job_public(conn, j) if j is not None else None,
            })
        queue = [_job_public(conn, r) for r in conn.execute(
            "SELECT * FROM jobs WHERE status='QUEUED' ORDER BY priority DESC, created_at ASC").fetchall()]
        totals = {
            "gpus_total": len(slots), "gpus_busy": sum(1 for s in slots if s["busy"]),
            "queue_len": len(queue),
            "running": conn.execute("SELECT COUNT(*) c FROM jobs WHERE status='RUNNING'").fetchone()["c"],
            "succeeded": conn.execute("SELECT COUNT(*) c FROM jobs WHERE status='SUCCEEDED'").fetchone()["c"],
            "workers_online": sum(1 for w in workers if w["status"] == "online"),
        }
        return {"workers": workers, "slots": slots, "queue": queue, "totals": totals,
                "heartbeat_timeout": config.HEARTBEAT_TIMEOUT, "preempt_gap": config.PREEMPT_GAP}
    finally:
        conn.close()


@app.get("/api/billing")
def api_billing(request: Request):
    conn = get_conn()
    try:
        u = _auth(request, conn)
        rows = conn.execute(
            "SELECT b.id, b.job_id, b.gpu_seconds, b.rate_per_hour, b.amount, b.ts, b.note, j.name job_name"
            " FROM billing b LEFT JOIN jobs j ON j.id=b.job_id WHERE b.user_id=? ORDER BY b.id DESC LIMIT 200",
            (u["id"],),
        ).fetchall()
        return {
            "balance": round(u["balance"], 4), "price_per_hour": config.PRICE_PER_GPU_HOUR,
            "rows": [dict(r) for r in rows],
        }
    finally:
        conn.close()


# ==========================================================================
# Worker 上报协议
# ==========================================================================
class WorkerRegisterIn(BaseModel):
    name: str
    hostname: str = ""
    gpu_ids: list = ["GPU-0"]


@app.post("/api/workers/register")
def api_worker_register(request: Request, body: WorkerRegisterIn):
    _check_worker(request)
    wid = body.name.strip()
    if not wid:
        raise HTTPException(400, "worker name 不能为空")
    now = time.time()
    conn = get_conn()
    try:
        with STATE_LOCK:
            row = conn.execute("SELECT id FROM workers WHERE id=?", (wid,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO workers(id, name, hostname, gpu_ids, status, last_hb, registered_at)"
                    " VALUES(?,?,?,?,?,?,?)",
                    (wid, wid, body.hostname, json.dumps(body.gpu_ids), "online", now, now),
                )
            else:
                conn.execute(
                    "UPDATE workers SET hostname=?, gpu_ids=?, status='online', last_hb=? WHERE id=?",
                    (body.hostname, json.dumps(body.gpu_ids), now, wid),
                )
            schedule_once(conn, now)
            conn.commit()
        return {"ok": True, "worker_id": wid, "heartbeat_timeout": config.HEARTBEAT_TIMEOUT}
    finally:
        conn.close()


class HeartbeatIn(BaseModel):
    job_id: Optional[str] = None


def _job_payload(conn, row) -> dict:
    ds = None
    if row["dataset_id"]:
        d = conn.execute("SELECT name FROM datasets WHERE id=?", (row["dataset_id"],)).fetchone()
        ds = d["name"] if d else None
    return {
        "id": row["id"], "name": row["name"], "base_model": row["base_model"],
        "dataset_id": row["dataset_id"], "dataset_name": ds,
        "config": json.loads(row["config_json"]), "current_step": row["current_step"],
        "max_steps": row["max_steps"], "priority": row["priority"],
    }


@app.post("/api/workers/{wid}/heartbeat")
def api_worker_heartbeat(wid: str, request: Request, body: HeartbeatIn):
    _check_worker(request)
    now = time.time()
    conn = get_conn()
    try:
        with STATE_LOCK:
            w = conn.execute("SELECT * FROM workers WHERE id=?", (wid,)).fetchone()
            if w is None:
                raise HTTPException(404, "worker 未注册")
            conn.execute("UPDATE workers SET last_hb=?, status='online' WHERE id=?", (now, wid))
            interrupts = []
            if body.job_id:
                j = conn.execute("SELECT * FROM jobs WHERE id=?", (body.job_id,)).fetchone()
                if j is None or j["worker_id"] != wid or j["status"] not in ACTIVE_STATUSES:
                    interrupts.append({"job_id": body.job_id, "action": "abort"})
            schedule_once(conn, now)
            assigned = []
            for j in conn.execute(
                "SELECT * FROM jobs WHERE worker_id=? AND status='SCHEDULED' ORDER BY created_at", (wid,)
            ).fetchall():
                assigned.append(_job_payload(conn, j))
            for j in conn.execute(
                "SELECT * FROM jobs WHERE worker_id=? AND status IN ('SCHEDULED','RUNNING')", (wid,)
            ).fetchall():
                if j["preempt_requested"]:
                    interrupts.append({"job_id": j["id"], "action": "preempt"})
                elif j["cancel_requested"]:
                    interrupts.append({"job_id": j["id"], "action": "cancel"})
            conn.commit()
        return {"ok": True, "assigned": assigned, "interrupts": interrupts,
                "heartbeat_timeout": config.HEARTBEAT_TIMEOUT, "server_time": now}
    finally:
        conn.close()


class StartedIn(BaseModel):
    job_id: str


@app.post("/api/workers/{wid}/started")
def api_worker_started(wid: str, request: Request, body: StartedIn):
    _check_worker(request)
    conn = get_conn()
    try:
        with STATE_LOCK:
            res = start_job(conn, wid, body.job_id)
        return res
    finally:
        conn.close()


class ProgressIn(BaseModel):
    job_id: str
    metrics: list = []
    logs: list = []


@app.post("/api/workers/{wid}/progress")
def api_worker_progress(wid: str, request: Request, body: ProgressIn):
    _check_worker(request)
    now = time.time()
    conn = get_conn()
    try:
        with STATE_LOCK:
            j = conn.execute("SELECT * FROM jobs WHERE id=?", (body.job_id,)).fetchone()
            if j is None or j["worker_id"] != wid or j["status"] not in ACTIVE_STATUSES:
                return {"ok": False, "error": "job not active on this worker"}
            if body.metrics:
                rows = []
                max_step = j["current_step"]
                last_tps = None
                for m in body.metrics[:500]:
                    step = int(m.get("step", 0))
                    max_step = max(max_step, step)
                    last_tps = m.get("tokens_per_sec", last_tps)
                    rows.append((body.job_id, step, m.get("loss"), m.get("lr"), m.get("grad_norm"),
                                 m.get("tokens_per_sec"), m.get("ts", now)))
                conn.executemany(
                    "INSERT INTO metrics(job_id, step, loss, lr, grad_norm, tokens_per_sec, ts)"
                    " VALUES(?,?,?,?,?,?,?)", rows)
                conn.execute("UPDATE jobs SET current_step=?, tokens_per_sec=? WHERE id=?",
                             (max_step, last_tps, body.job_id))
            if body.logs:
                rows = [(body.job_id, now, str(line)[:800]) for line in body.logs[:500]]
                conn.executemany("INSERT INTO logs(job_id, ts, line) VALUES(?,?,?)", rows)
            conn.commit()
        return {"ok": True}
    finally:
        conn.close()


@app.post("/api/workers/{wid}/checkpoint")
async def api_worker_checkpoint(wid: str, request: Request, job_id: str, step: int):
    _check_worker(request)
    data = await request.body()
    conn = get_conn()
    try:
        with STATE_LOCK:
            j = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if j is None or j["worker_id"] != wid or j["status"] not in ACTIVE_STATUSES:
                raise HTTPException(409, "job not active on this worker")
        if not data:
            raise HTTPException(400, "empty checkpoint body")
        key = f"{job_id}/checkpoint-{int(step):06d}.zip"
        st = get_storage()
        st.put_bytes("checkpoints", key, data)
        with STATE_LOCK:
            conn.execute("UPDATE jobs SET current_step=MAX(current_step, ?) WHERE id=?", (int(step), job_id))
            log_event(conn, job_id, "CHECKPOINT",
                      f"检查点已上传：checkpoints/{key}（第 {int(step)} 步，{len(data) / 1048576:.1f} MB）")
            keys = [k for k, _ in st.list_keys("checkpoints", prefix=f"{job_id}/")]
            if len(keys) > config.KEEP_CHECKPOINTS:
                for k in keys[:-config.KEEP_CHECKPOINTS]:
                    st.delete("checkpoints", k)
            conn.commit()
        return {"ok": True}
    finally:
        conn.close()


@app.get("/api/workers/{wid}/jobs/{job_id}/checkpoint_latest")
def api_worker_checkpoint_latest(wid: str, job_id: str, request: Request):
    _check_worker(request)
    st = get_storage()
    keys = [k for k, _ in st.list_keys("checkpoints", prefix=f"{job_id}/")]
    if not keys:
        raise HTTPException(404, "no checkpoint")
    latest = sorted(keys)[-1]
    data = st.get_bytes("checkpoints", latest)
    return Response(content=data, media_type="application/zip",
                    headers={"X-Checkpoint-Key": latest})


@app.post("/api/workers/{wid}/artifact")
async def api_worker_artifact(wid: str, request: Request, job_id: str, final_loss: Optional[float] = None,
                              tokens_per_sec: Optional[float] = None):
    _check_worker(request)
    data = await request.body()
    if not data:
        raise HTTPException(400, "empty artifact body")
    conn = get_conn()
    try:
        with STATE_LOCK:
            j = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if j is None or j["worker_id"] != wid:
                raise HTTPException(409, "job not assigned to this worker")
        key = f"{job_id}/adapter.zip"
        get_storage().put_bytes("artifacts", key, data)
        with STATE_LOCK:
            conn.execute(
                "UPDATE jobs SET artifact_key=?, artifact_size=?, final_loss=COALESCE(?, final_loss),"
                " tokens_per_sec=COALESCE(?, tokens_per_sec) WHERE id=?",
                (key, len(data), final_loss, tokens_per_sec, job_id))
            log_event(conn, job_id, "ARTIFACT", f"训练产物已上传：artifacts/{key}（{len(data) / 1048576:.1f} MB）")
            conn.commit()
        return {"ok": True}
    finally:
        conn.close()


class StopIn(BaseModel):
    job_id: str
    outcome: str
    step: Optional[int] = None
    message: str = ""
    final_loss: Optional[float] = None
    tokens_per_sec: Optional[float] = None
    samples: Optional[list] = None


@app.post("/api/workers/{wid}/stop")
def api_worker_stop(wid: str, request: Request, body: StopIn):
    _check_worker(request)
    conn = get_conn()
    try:
        with STATE_LOCK:
            res = stop_job(conn, wid, body.job_id, body.outcome, step=body.step, message=body.message,
                           final_loss=body.final_loss, tps=body.tokens_per_sec, samples=body.samples)
        return res
    finally:
        conn.close()


@app.get("/api/health")
def api_health():
    return {"ok": True, "service": "cloudforge-control-plane", "time": time.time()}


# ==========================================================================
# 静态前端（单页应用）
# ==========================================================================
class NoCacheStaticFiles(StaticFiles):
    """静态资源返回 Cache-Control: no-cache：浏览器每次协商缓存，前端更新后立即生效。"""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/static", NoCacheStaticFiles(directory=str(config.CF_STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(config.CF_STATIC_DIR / "index.html"), headers={"Cache-Control": "no-cache"})
