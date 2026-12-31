# -*- coding: utf-8 -*-
"""调度器单元测试（不经 HTTP）：直接对临时 SQLite 调用 scheduler 函数。

覆盖评审回归项：
  T1 两槽位各跑一个低优先级任务，单卡高优先级排队 → 连续两轮调度只发出 1 个抢占请求（不重复抢占）
  T2 被租户配额阻塞的排队任务不触发抢占（平台规则：只跳过，等待配额自然释放）
  T3 曾被运行过（acc_gpu_seconds>0）的任务回队后再取消 → 按累计 GPU 秒结算一次；
     从未运行过的排队任务取消 → 不扣费
"""
import os
import sys
import tempfile
import time

TMP = tempfile.mkdtemp(prefix="cf_sched_unit_")
os.environ["CF_DATA_DIR"] = TMP
os.environ.pop("CF_HEARTBEAT_TIMEOUT", None)   # 用默认 20s，验证不依赖短超时
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from control_plane import scheduler  # noqa: E402
from control_plane.db import get_conn, init_db  # noqa: E402

ok_cnt = 0
fail_cnt = 0


def check(name, cond, extra=""):
    global ok_cnt, fail_cnt
    if cond:
        ok_cnt += 1
        print(f"  PASS  {name}")
    else:
        fail_cnt += 1
        print(f"  FAIL  {name}  {extra}")


def add_worker(conn, wid, gpu_ids, now):
    conn.execute(
        "INSERT INTO workers(id, name, hostname, gpu_ids, status, last_hb, registered_at, total_jobs)"
        " VALUES(?,?,?,?,?,?,?,0)", (wid, wid, "unit", str(gpu_ids).replace("'", '"'), "online", now, now))


def add_job(conn, jid, uid, prio, status="QUEUED", gpus=1, created=None, worker=None, slot=None,
            running_since=None, started_at=None, step=0, acc=0.0):
    conn.execute(
        "INSERT INTO jobs(id, user_id, name, status, priority, base_model, config_json, gpus, created_at,"
        " max_steps, save_every, worker_id, gpu_slot, running_since, started_at, current_step, acc_gpu_seconds)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (jid, uid, jid, status, prio, "Qwen3.5-0.8B", "{}", gpus, created or time.time(),
         10, 5, worker, slot, running_since, started_at, step, acc))


def main():
    init_db()
    conn = get_conn()
    now = time.time()

    # ---------- T1: 两槽位、两个低优任务运行中、一个高优单卡排队 → 只抢占 1 个 ----------
    add_worker(conn, "w1", ["GPU-0", "GPU-1"], now)
    add_job(conn, "j-fan-low", 1, 1, status="RUNNING", created=now - 100, worker="w1", slot="GPU-0",
            running_since=now - 50, started_at=now - 50)
    add_job(conn, "j-wang-low", 2, 1, status="RUNNING", created=now - 90, worker="w1", slot="GPU-1",
            running_since=now - 40, started_at=now - 40)
    add_job(conn, "j-zhang-high", 3, 9, status="QUEUED", created=now - 1)
    conn.commit()

    scheduler.schedule_once(conn, now)          # 第 1 轮：应只抢占 1 个受害者（并列取最晚启动 → wang）
    conn.commit()
    row = {r["id"]: r["preempt_requested"] for r in conn.execute("SELECT id, preempt_requested FROM jobs").fetchall()}
    check("T1 round1: exactly one victim requested", row["j-fan-low"] + row["j-wang-low"] == 1, str(row))
    check("T1 round1: victim is latest-started low job (wang)", row["j-wang-low"] == 1, str(row))

    scheduler.schedule_once(conn, now + 1)      # 第 2 轮（受害者尚未退出）：不得再抢占另一个
    conn.commit()
    row = {r["id"]: r["preempt_requested"] for r in conn.execute("SELECT id, preempt_requested FROM jobs").fetchall()}
    check("T1 round2: no second victim (pending release counted)", row["j-fan-low"] == 0 and row["j-wang-low"] == 1, str(row))

    # ---------- T2: 被配额阻塞的排队任务不触发抢占 ----------
    conn.execute("DELETE FROM jobs")
    now2 = now + 100
    # 关键：把节点心跳时间同步到 now2，确保节点在线、任务仍是 RUNNING（否则看门狗先把它踢下线，测试会假通过）
    conn.execute("UPDATE workers SET last_hb=? WHERE id='w1'", (now2,))
    add_job(conn, "j-fan-run", 1, 1, status="RUNNING", created=now2 - 50, worker="w1", slot="GPU-0",
            running_since=now2 - 30, started_at=now2 - 30)
    add_job(conn, "j-fan-high", 1, 9, status="QUEUED", created=now2 - 1)   # fan 配额 1，已被自己占满
    conn.commit()
    scheduler.schedule_once(conn, now2)
    conn.commit()
    d = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM jobs").fetchall()}
    w1 = dict(conn.execute("SELECT * FROM workers WHERE id='w1'").fetchone())
    check("T2 worker still online & job still RUNNING (no watchdog interference)",
          w1["status"] == "online" and d["j-fan-run"]["status"] == "RUNNING", f"worker={w1['status']} job={d['j-fan-run']['status']}")
    check("T2 quota-blocked queued job does not preempt", d["j-fan-run"]["preempt_requested"] == 0
          and d["j-fan-high"]["status"] == "QUEUED", str({k: v["status"] for k, v in d.items()}))

    # ---------- T4: 两个高优先级任务同时排队 → 同一轮调度各自请求所需受害者 ----------
    conn.execute("DELETE FROM jobs")
    now4 = now2 + 100
    conn.execute("UPDATE workers SET last_hb=? WHERE id='w1'", (now4,))
    conn.execute("UPDATE users SET quota_gpus=2 WHERE id=3")   # 让 zhang 可同时容纳两个排队任务
    add_job(conn, "j-low-a", 1, 1, status="RUNNING", created=now4 - 80, worker="w1", slot="GPU-0",
            running_since=now4 - 50, started_at=now4 - 50)
    add_job(conn, "j-low-b", 2, 1, status="RUNNING", created=now4 - 70, worker="w1", slot="GPU-1",
            running_since=now4 - 40, started_at=now4 - 40)
    add_job(conn, "j-high-1", 3, 9, status="QUEUED", created=now4 - 2)
    add_job(conn, "j-high-2", 3, 9, status="QUEUED", created=now4 - 1)
    conn.commit()
    scheduler.schedule_once(conn, now4)      # 单轮：两个高优任务应各得一个受害者
    conn.commit()
    d = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM jobs").fetchall()}
    victims = sum(d[k]["preempt_requested"] for k in ("j-low-a", "j-low-b"))
    check("T4 one pass: both high jobs' victims requested (2 victims, not 1)", victims == 2, f"victims={victims}")
    check("T4 high jobs remain QUEUED until victims release", d["j-high-1"]["status"] == "QUEUED" and d["j-high-2"]["status"] == "QUEUED")

    # ---------- T3: 回队后再取消的计费 ----------
    conn.execute("DELETE FROM jobs")
    add_job(conn, "j-ran-45s", 2, 5, status="QUEUED", acc=45.0)   # 模拟：跑过 45s 后被抢占回队
    add_job(conn, "j-never-ran", 3, 5, status="QUEUED", acc=0.0)  # 从未运行
    conn.commit()
    bal2_before = conn.execute("SELECT balance FROM users WHERE id=2").fetchone()["balance"]
    bal3_before = conn.execute("SELECT balance FROM users WHERE id=3").fetchone()["balance"]

    r = scheduler.cancel_job(conn, "j-ran-45s", 2)
    r2 = scheduler.cancel_job(conn, "j-never-ran", 3)
    conn.commit()
    j_ran = dict(conn.execute("SELECT * FROM jobs WHERE id='j-ran-45s'").fetchone())
    j_never = dict(conn.execute("SELECT * FROM jobs WHERE id='j-never-ran'").fetchone())
    bal2_after = conn.execute("SELECT balance FROM users WHERE id=2").fetchone()["balance"]
    bal3_after = conn.execute("SELECT balance FROM users WHERE id=3").fetchone()["balance"]

    check("T3 requeued-then-canceled job billed once", j_ran["status"] == "CANCELED" and j_ran["billed"] == 1
          and j_ran["cost_yuan"] > 0 and bal2_after < bal2_before,
          f"billed={j_ran['billed']} cost={j_ran['cost_yuan']} bal {bal2_before}->{bal2_after}")
    expect_cost = round(45.0 * 2.50 / 3600.0, 4)
    check("T3 billed amount == 45s * 2.50/3600", abs(j_ran["cost_yuan"] - expect_cost) < 1e-9, f"{j_ran['cost_yuan']} vs {expect_cost}")
    n_bill = conn.execute("SELECT COUNT(*) c FROM billing WHERE job_id='j-ran-45s'").fetchone()["c"]
    check("T3 exactly one billing row", n_bill == 1, str(n_bill))
    check("T3 never-ran queued cancel is free", j_never["status"] == "CANCELED" and j_never["billed"] == 0
          and j_never["cost_yuan"] == 0 and bal3_after == bal3_before, f"cost={j_never['cost_yuan']}")
    ev = [x["message"] for x in conn.execute("SELECT message FROM job_events WHERE job_id='j-ran-45s' AND type='CANCELED'").fetchall()]
    check("T3 cancel event mentions settlement", any("按已累计 GPU 用时结算" in m for m in ev), str(ev))

    conn.close()
    print(f"\n===== SCHEDULER UNIT: {ok_cnt} passed, {fail_cnt} failed =====")
    sys.exit(0 if fail_cnt == 0 else 1)


if __name__ == "__main__":
    main()
