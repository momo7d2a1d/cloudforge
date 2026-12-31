# -*- coding: utf-8 -*-
"""云炼 CloudForge —— 核心调度器与任务状态机

算法（与报告伪代码一一对应）：
  1. 失联看门狗：心跳超时的节点标记离线，其上任务回退到队列（断点续训）
  2. 调度放置：QUEUED 任务按 (优先级降序, 提交时间升序) 遍历；
     跳过资源或配额不足的任务（回填 Backfill：后面的小任务可插空）
  3. 抢占：若队首高优先级任务比某个运行中任务高 ≥ PREEMPT_GAP 级，
     向低优先级任务发送抢占信号（优雅保存检查点后重新入队）
  4. 计费结算：任务终态时按实际占用 GPU·秒 结算并从余额扣费

状态机：
  QUEUED → SCHEDULED → RUNNING → SUCCEEDED / FAILED / CANCELED
              ↑___________|（心跳超时 / 抢占 → 回 QUEUED，可断点续训）
"""
import json
import time

from . import config
from .db import STATE_LOCK

ACTIVE_STATUSES = ("SCHEDULED", "RUNNING")
TERMINAL_STATUSES = ("SUCCEEDED", "FAILED", "CANCELED")


def log_event(conn, job_id: str, etype: str, message: str = "") -> None:
    conn.execute(
        "INSERT INTO job_events(job_id, ts, type, message) VALUES(?,?,?,?)",
        (job_id, time.time(), etype, message),
    )


# --------------------------------------------------------------------------
# 计费
# --------------------------------------------------------------------------
def _finalize_billing(conn, job, acc_seconds: float, now: float) -> float:
    """任务进入终态：按累计 GPU·秒 结算（幂等）。"""
    if job["billed"]:
        return job["cost_yuan"] or 0.0
    amount = round(acc_seconds * config.PRICE_PER_GPU_HOUR / 3600.0, 4)
    conn.execute("UPDATE users SET balance = balance - ? WHERE id=?", (amount, job["user_id"]))
    conn.execute(
        "INSERT INTO billing(job_id, user_id, gpu_seconds, rate_per_hour, amount, ts, note) VALUES(?,?,?,?,?,?,?)",
        (job["id"], job["user_id"], round(acc_seconds, 1), config.PRICE_PER_GPU_HOUR, amount, now,
         f"任务「{job['name']}」结束结算"),
    )
    conn.execute(
        "UPDATE jobs SET billed=1, cost_yuan=?, acc_gpu_seconds=? WHERE id=?",
        (amount, acc_seconds, job["id"]),
    )
    return amount


def _accumulate(conn, job, now: float) -> float:
    acc = job["acc_gpu_seconds"] or 0.0
    if job["running_since"]:
        acc += max(0.0, now - job["running_since"])
    return acc


# --------------------------------------------------------------------------
# 回退（失联 / 抢占）
# --------------------------------------------------------------------------
def _requeue(conn, job, now: float, etype: str, message: str) -> None:
    acc = _accumulate(conn, job, now)
    conn.execute(
        "UPDATE jobs SET status='QUEUED', worker_id=NULL, gpu_slot=NULL, running_since=NULL,"
        " acc_gpu_seconds=?, preempt_requested=0, resume_count=resume_count+1 WHERE id=?",
        (acc, job["id"]),
    )
    if job["worker_id"]:
        conn.execute("UPDATE workers SET current_job_id=NULL WHERE id=?", (job["worker_id"],))
    log_event(conn, job["id"], etype, message)


# --------------------------------------------------------------------------
# 调度主循环
# --------------------------------------------------------------------------
def schedule_once(conn, now: float = None) -> list:
    now = now or time.time()
    actions = []

    # ---- 1. 看门狗：心跳超时 → 节点离线 → 任务回队 ----
    for w in conn.execute("SELECT * FROM workers WHERE status='online'").fetchall():
        last = w["last_hb"] or 0
        if now - last > config.HEARTBEAT_TIMEOUT:
            conn.execute("UPDATE workers SET status='offline', current_job_id=NULL WHERE id=?", (w["id"],))
            actions.append(f"watchdog: worker {w['id']} offline")
            for job in conn.execute(
                "SELECT * FROM jobs WHERE worker_id=? AND status IN ('SCHEDULED','RUNNING')", (w["id"],)
            ).fetchall():
                _requeue(conn, job, now, "REQUEUED",
                         f"节点 {w['id']} 心跳超时（{now - last:.0f}s 无响应），任务重新入队并可断点续训")
                actions.append(f"watchdog: job {job['id']} requeued")

    # ---- 2. 计算集群槽位状态 ----
    alive = conn.execute("SELECT * FROM workers WHERE status='online' ORDER BY id").fetchall()
    slot_claimants = {}  # gpu_id -> [workers]（多 worker 可声明同一物理槽位，如主备进程）
    for w in alive:
        try:
            gids = json.loads(w["gpu_ids"] or "[]")
        except Exception:
            gids = []
        for g in gids:
            slot_claimants.setdefault(g, []).append(w)

    busy_slots = {r["gpu_slot"] for r in conn.execute(
        "SELECT gpu_slot FROM jobs WHERE status IN ('SCHEDULED','RUNNING') AND gpu_slot IS NOT NULL"
    ).fetchall()}
    all_slots = sorted(slot_claimants.keys())
    free_slots = [g for g in all_slots if g not in busy_slots]

    # 每个空闲槽位选一个承接 worker：优先选当前没有活跃任务的 worker（确定性排序）
    active_per_worker = {r["worker_id"]: r["n"] for r in conn.execute(
        "SELECT worker_id, COUNT(*) n FROM jobs WHERE status IN ('SCHEDULED','RUNNING') GROUP BY worker_id"
    ).fetchall()}
    slot_owner = {}
    for g in free_slots:
        cands = sorted(slot_claimants[g], key=lambda w: (active_per_worker.get(w["id"], 0), w["id"]))
        slot_owner[g] = cands[0]

    users = {u["id"]: u for u in conn.execute("SELECT * FROM users").fetchall()}
    running_gpus = {r["user_id"]: r["s"] for r in conn.execute(
        "SELECT user_id, COALESCE(SUM(gpus),0) s FROM jobs WHERE status IN ('SCHEDULED','RUNNING') GROUP BY user_id"
    ).fetchall()}

    # ---- 3. 放置：优先级降序 + 提交时间升序，配额不足/放不下的跳过（回填） ----
    queued = conn.execute(
        "SELECT * FROM jobs WHERE status='QUEUED' ORDER BY priority DESC, created_at ASC"
    ).fetchall()
    for job in queued:
        u = users.get(job["user_id"])
        if u is None or (u["balance"] or 0) <= 0:
            continue
        if running_gpus.get(job["user_id"], 0) + job["gpus"] > u["quota_gpus"]:
            continue  # 配额阻塞：跳过该任务，允许后面的任务回填（多租户公平）
        # 找同一 worker 上 slot 足够的一组空闲槽位
        by_worker = {}
        for g in free_slots:
            by_worker.setdefault(slot_owner[g]["id"], []).append(g)
        chosen = None
        for wid in sorted(by_worker):
            if len(by_worker[wid]) >= job["gpus"]:
                chosen = (wid, sorted(by_worker[wid])[: job["gpus"]])
                break
        if not chosen:
            continue  # 槽位不足：跳过（回填）
        wid, slots = chosen
        conn.execute(
            "UPDATE jobs SET status='SCHEDULED', worker_id=?, gpu_slot=? WHERE id=?",
            (wid, slots[0], job["id"]),
        )
        log_event(conn, job["id"], "SCHEDULED", f"调度至节点 {wid}（GPU 槽位 {slots[0]}）")
        actions.append(f"place: job {job['id']} → {wid}:{slots[0]}")
        for g in slots:
            free_slots.remove(g)
        running_gpus[job["user_id"]] = running_gpus.get(job["user_id"], 0) + job["gpus"]

    # ---- 4. 抢占：高优先级排队任务 ≥ PREEMPT_GAP → 抢占最低优先级的运行中任务 ----
    # 已发出抢占/取消请求但尚未退出的任务计入「待释放槽位」；同一需求不会被重复抢占。
    # 按优先级降序遍历排队任务：高优先级排队任务先「认领」可用/待释放槽位，
    # 使多个高优先级任务在同一轮调度里各自请求所需数量的受害者（无需等上一轮抢占完成）。
    queued = conn.execute(
        "SELECT * FROM jobs WHERE status='QUEUED' ORDER BY priority DESC, created_at ASC"
    ).fetchall()
    running = conn.execute("SELECT * FROM jobs WHERE status='RUNNING'").fetchall()
    pending_release = sum(j["gpus"] for j in running if j["preempt_requested"] or j["cancel_requested"])
    claimed = 0                # 更高优先级排队任务已认领的槽位（空闲 + 待释放的一部分）
    requested_now = set()      # 本轮已请求抢占的受害者 id（避免快照过期导致重复选中同一任务）
    for q in queued:
        u = users.get(q["user_id"])
        if u is None or (u["balance"] or 0) <= 0:
            continue
        if running_gpus.get(q["user_id"], 0) + q["gpus"] > u["quota_gpus"]:
            continue  # 被配额阻塞的任务不触发抢占
        avail = len(free_slots) + max(0, pending_release - claimed)
        need = q["gpus"] - avail                                  # 空闲 + 待释放 + 减去高优认领后还差多少
        while need > 0:
            candidates = [j for j in running
                          if j["id"] not in requested_now
                          and not j["preempt_requested"] and not j["cancel_requested"]
                          and q["priority"] - j["priority"] >= config.PREEMPT_GAP]
            if not candidates:
                break
            victim = min(candidates, key=lambda j: (j["priority"], -(j["started_at"] or 0)))
            conn.execute("UPDATE jobs SET preempt_requested=1 WHERE id=?", (victim["id"],))
            log_event(conn, victim["id"], "PREEMPT",
                      f"收到抢占信号：更高优先级任务「{q['name']}」({q['priority']} 级) 到达，本任务 ({victim['priority']} 级) 将保存检查点后让出 GPU")
            actions.append(f"preempt: {victim['id']} for {q['id']}")
            requested_now.add(victim["id"])
            pending_release += victim["gpus"]
            need -= victim["gpus"]
        if q["gpus"] <= len(free_slots) + pending_release - claimed:
            claimed += q["gpus"]                                  # 该任务将占用空闲/待释放槽位，供后续低优先级任务扣减

    conn.commit()
    return actions


# --------------------------------------------------------------------------
# 状态迁移（由 Worker 上报驱动）
# --------------------------------------------------------------------------
def start_job(conn, worker_id: str, job_id: str) -> dict:
    job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if job is None:
        return {"ok": False, "error": "job not found"}
    if job["worker_id"] != worker_id:
        return {"ok": False, "error": "job not assigned to this worker"}
    if job["status"] != "SCHEDULED":
        return {"ok": True, "noop": True}
    now = time.time()
    if job["started_at"]:
        log_event(conn, job_id, "STARTED",
                  f"节点 {worker_id} 断点续训（第 {job['resume_count']} 次恢复）：此前已训练至第 {job['current_step']} 步，从最新检查点继续")
    else:
        log_event(conn, job_id, "STARTED", f"节点 {worker_id} 开始执行训练")
    conn.execute(
        "UPDATE jobs SET status='RUNNING', running_since=?, started_at=COALESCE(started_at, ?) WHERE id=?",
        (now, now, job_id),
    )
    conn.execute("UPDATE workers SET current_job_id=?, total_jobs=total_jobs+1 WHERE id=?", (job_id, worker_id))
    conn.commit()
    return {"ok": True}


def stop_job(conn, worker_id: str, job_id: str, outcome: str, step: int = None,
             message: str = "", final_loss: float = None, tps: float = None,
             samples: list = None) -> dict:
    job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if job is None:
        return {"ok": False, "error": "job not found"}
    if job["worker_id"] != worker_id:
        return {"ok": False, "error": "job not assigned to this worker"}
    if job["status"] not in ACTIVE_STATUSES:
        return {"ok": True, "noop": True}
    now = time.time()
    acc = _accumulate(conn, job, now)
    if step is not None:
        step = max(int(step), job["current_step"] or 0)

    conn.execute("UPDATE workers SET current_job_id=NULL WHERE id=?", (worker_id,))

    if outcome == "succeeded":
        conn.execute(
            "UPDATE jobs SET status='SUCCEEDED', finished_at=?, running_since=NULL, acc_gpu_seconds=?,"
            " current_step=?, final_loss=?, tokens_per_sec=?, samples_json=?, preempt_requested=0,"
            " max_steps=CASE WHEN ?>max_steps THEN ? ELSE max_steps END WHERE id=?",
            (now, acc, step if step is not None else job["current_step"],
             final_loss, tps, json.dumps(samples, ensure_ascii=False) if samples else job["samples_json"],
             step or 0, step or 0, job_id),
        )
        job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        cost = _finalize_billing(conn, job, acc, now)
        log_event(conn, job_id, "SUCCEEDED",
                  f"训练完成：共 {step} 步，GPU 用时 {acc:.1f}s，费用 ¥{cost:.4f}")
    elif outcome == "preempted":
        conn.execute(
            "UPDATE jobs SET status='QUEUED', worker_id=NULL, gpu_slot=NULL, running_since=NULL,"
            " acc_gpu_seconds=?, preempt_requested=0, resume_count=resume_count+1,"
            " current_step=MAX(current_step, ?) WHERE id=?",
            (acc, step or 0, job_id),
        )
        log_event(conn, job_id, "REQUEUED",
                  f"被抢占：已保存第 {step} 步检查点，重新入队等待调度")
    elif outcome == "canceled":
        conn.execute(
            "UPDATE jobs SET status='CANCELED', finished_at=?, running_since=NULL, acc_gpu_seconds=?,"
            " cancel_requested=0, preempt_requested=0 WHERE id=?",
            (now, acc, job_id),
        )
        job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        cost = _finalize_billing(conn, job, acc, now)
        log_event(conn, job_id, "CANCELED", f"用户取消，已停止并结算 ¥{cost:.4f}")
    else:  # failed
        conn.execute(
            "UPDATE jobs SET status='FAILED', finished_at=?, running_since=NULL, acc_gpu_seconds=?,"
            " error=?, preempt_requested=0, cancel_requested=0 WHERE id=?",
            (now, acc, (message or "")[:2000], job_id),
        )
        job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        cost = _finalize_billing(conn, job, acc, now)
        log_event(conn, job_id, "FAILED", f"训练失败：{(message or '未知错误')[:200]}（已结算 ¥{cost:.4f}）")

    conn.commit()
    schedule_once(conn, now)
    return {"ok": True}


def cancel_job(conn, job_id: str, user_id: int) -> dict:
    job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if job is None or job["user_id"] != user_id:
        return {"ok": False, "error": "任务不存在"}
    if job["status"] in TERMINAL_STATUSES:
        return {"ok": False, "error": "任务已结束"}
    now = time.time()
    if job["status"] == "QUEUED":
        acc = job["acc_gpu_seconds"] or 0.0
        conn.execute("UPDATE jobs SET status='CANCELED', finished_at=?, preempt_requested=0, cancel_requested=0 WHERE id=?",
                     (now, job_id))
        if acc > 0:
            # 被抢占/失联回队的任务已有累计 GPU 用时：取消时照常结算一次
            job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            cost = _finalize_billing(conn, job, acc, now)
            log_event(conn, job_id, "CANCELED", f"用户取消（排队中）：按已累计 GPU 用时结算 ¥{cost:.4f}")
        else:
            log_event(conn, job_id, "CANCELED", "用户取消（排队中，未消耗 GPU，不扣费）")
        conn.commit()
        return {"ok": True}
    conn.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?", (job_id,))
    log_event(conn, job_id, "CANCEL_REQ", "已发送取消信号，等待节点安全退出")
    conn.commit()
    return {"ok": True}
