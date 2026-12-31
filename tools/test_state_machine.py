# -*- coding: utf-8 -*-
"""状态机端到端测试（伪 worker，不真正训练）：验证调度/配额/抢占/失联/续训/计费/取消全链路。

请对「独立的测试实例」运行（端口可用环境变量 CF_BASE 指定，如 CF_BASE=http://127.0.0.1:8100）（会用掉固定账号与演示数据），例如在临时数据目录起服务：
    CF_DATA_DIR=$(mktemp -d) python -m uvicorn control_plane.app:app --port 8000
看门狗等待时长取自 Worker 注册响应返回的 heartbeat_timeout（默认 20s 也可通过），
无需修改服务端配置；不要在已有正式数据的实例上运行本脚本。
"""
import io
import json
import os
import sys
import time
import zipfile

import requests

BASE = os.environ.get("CF_BASE", "http://127.0.0.1:8000")
SEC = {"X-Worker-Secret": "cloudforge-worker"}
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


def login(u, p="cloudforge"):
    r = requests.post(f"{BASE}/api/auth/login", json={"username": u, "password": p})
    r.raise_for_status()
    return {"Authorization": "Bearer " + r.json()["token"]}, r.json()["user"]


def job_detail(h, jid):
    return requests.get(f"{BASE}/api/jobs/{jid}", headers=h).json()


def make_zip_bytes():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("checkpoint-10/state.json", json.dumps({"step": 10}))
    return buf.getvalue()


def main():
    # 0. health
    h = requests.get(f"{BASE}/api/health").json()
    check("health", h.get("ok") is True)

    # 1. login 3 accounts
    h_fan, u_fan = login("fanhaoyu")
    h_wang, u_wang = login("wangyuxuan")
    h_zhang, u_zhang = login("zhangyihao")
    check("seed users exist", u_fan["display_name"] == "樊浩宇" and u_wang["display_name"] == "王宇轩"
          and u_zhang["display_name"] == "张益豪")
    check("quota default 1", u_fan["quota_gpus"] == 1)

    # 2. upload dataset
    rows = "\n".join(json.dumps({"instruction": f"问题 {i}", "input": "", "output": f"回答 {i}"}, ensure_ascii=False)
                     for i in range(5))
    r = requests.post(f"{BASE}/api/datasets", headers=h_fan,
                      data={"name": "冒烟数据集"}, files={"file": ("smoke.jsonl", rows.encode("utf-8"))})
    check("dataset upload", r.status_code == 200 and r.json()["num_rows"] == 5)
    ds_id = r.json()["id"]

    # 3. register worker w1
    r = requests.post(f"{BASE}/api/workers/register", headers=SEC,
                      json={"name": "test-w1", "hostname": "devbox", "gpu_ids": ["GPU-0"]})
    check("worker register", r.status_code == 200)
    hb_timeout = float(r.json().get("heartbeat_timeout", 20))   # 按服务端配置动态等待，不写死秒数
    hb = requests.post(f"{BASE}/api/workers/test-w1/heartbeat", headers=SEC, json={"job_id": None}).json()
    check("heartbeat empty", hb["assigned"] == [] and hb["interrupts"] == [])

    # 4. submit job1 (fan, prio 5)
    r = requests.post(f"{BASE}/api/jobs", headers=h_fan, json={
        "name": "job1-低优先级", "base_model": "Qwen3.5-0.8B", "dataset_id": ds_id, "priority": 5,
        "config": {"epochs": 2, "batch_size": 2, "grad_accum": 1, "max_steps": 0, "save_every": 5}})
    check("submit job1", r.status_code == 200, r.text[:200])
    j1 = r.json()
    check("job1 SCHEDULED", j1["status"] == "SCHEDULED" and j1["worker_id"] == "test-w1", j1["status"])
    check("job1 max_steps=4", j1["max_steps"] == 4, j1["max_steps"])

    hb = requests.post(f"{BASE}/api/workers/test-w1/heartbeat", headers=SEC, json={"job_id": None}).json()
    check("heartbeat gives job1", len(hb["assigned"]) == 1 and hb["assigned"][0]["id"] == j1["id"])

    r = requests.post(f"{BASE}/api/workers/test-w1/started", headers=SEC, json={"job_id": j1["id"]}).json()
    check("started", r.get("ok") is True)
    check("job1 RUNNING", job_detail(h_fan, j1["id"])["status"] == "RUNNING")

    # 5. progress + checkpoint
    r = requests.post(f"{BASE}/api/workers/test-w1/progress", headers=SEC, json={
        "job_id": j1["id"], "metrics": [{"step": 1, "loss": 2.5, "lr": 1e-4, "grad_norm": 1.0, "tokens_per_sec": 100.0}],
        "logs": ["[INFO] hello"]}).json()
    check("progress", r.get("ok") is True)
    r = requests.post(f"{BASE}/api/workers/test-w1/checkpoint", headers=SEC,
                      params={"job_id": j1["id"], "step": 10}, data=make_zip_bytes())
    check("checkpoint upload", r.status_code == 200)
    d = job_detail(h_fan, j1["id"])
    check("current_step=10", d["current_step"] == 10, d["current_step"])

    # keep w1 alive
    requests.post(f"{BASE}/api/workers/test-w1/heartbeat", headers=SEC, json={"job_id": j1["id"]})

    # 6. quota: fan submits job2 while job1 running -> stays QUEUED
    r = requests.post(f"{BASE}/api/jobs", headers=h_fan, json={
        "name": "job2-配额阻塞", "base_model": "Qwen3.5-0.8B", "dataset_id": ds_id, "priority": 5,
        "config": {"epochs": 1, "batch_size": 2, "grad_accum": 1}})
    j2 = r.json()
    check("job2 QUEUED (quota)", j2["status"] == "QUEUED", j2["status"])

    # zhang submits job3 (prio 5) -> queued (no free slot)
    r = requests.post(f"{BASE}/api/jobs", headers=h_zhang, json={
        "name": "job3-排队", "base_model": "Qwen3.5-0.8B", "dataset_id": ds_id, "priority": 5,
        "config": {"epochs": 1, "batch_size": 2, "grad_accum": 1}})
    j3 = r.json()
    check("job3 QUEUED (no slot)", j3["status"] == "QUEUED", j3["status"])

    # 7. zhang submits job4 prio 9 -> preempts job1 (prio 5, gap 4)
    r = requests.post(f"{BASE}/api/jobs", headers=h_zhang, json={
        "name": "job4-高优先级", "base_model": "Qwen3.5-0.8B", "dataset_id": ds_id, "priority": 9,
        "config": {"epochs": 1, "batch_size": 2, "grad_accum": 1}})
    j4 = r.json()
    check("job4 QUEUED", j4["status"] == "QUEUED", j4["status"])
    check("job1 preempt_requested", job_detail(h_fan, j1["id"])["preempt_requested"] is True)

    hb = requests.post(f"{BASE}/api/workers/test-w1/heartbeat", headers=SEC, json={"job_id": j1["id"]}).json()
    check("heartbeat interrupt preempt", any(i["action"] == "preempt" and i["job_id"] == j1["id"] for i in hb["interrupts"]),
          str(hb["interrupts"]))

    # worker 优雅退出 -> stop preempted
    r = requests.post(f"{BASE}/api/workers/test-w1/stop", headers=SEC, json={
        "job_id": j1["id"], "outcome": "preempted", "step": 10, "message": "preempted at 10"}).json()
    check("stop preempted ok", r.get("ok") is True)
    d1 = job_detail(h_fan, j1["id"])
    check("job1 back to QUEUED, resume_count=1", d1["status"] == "QUEUED" and d1["resume_count"] == 1,
          f"{d1['status']} rc={d1['resume_count']}")
    # after requeue schedule_once picks job4 (prio 9) for w1
    d4 = job_detail(h_zhang, j4["id"])
    check("job4 SCHEDULED after preempt", d4["status"] == "SCHEDULED" and d4["worker_id"] == "test-w1", d4["status"])

    # 8. run job4 to success
    hb = requests.post(f"{BASE}/api/workers/test-w1/heartbeat", headers=SEC, json={"job_id": None}).json()
    check("heartbeat gives job4", hb["assigned"] and hb["assigned"][0]["id"] == j4["id"], str(hb["assigned"]))
    requests.post(f"{BASE}/api/workers/test-w1/started", headers=SEC, json={"job_id": j4["id"]})
    r = requests.post(f"{BASE}/api/workers/test-w1/stop", headers=SEC, json={
        "job_id": j4["id"], "outcome": "succeeded", "step": 5, "final_loss": 1.5,
        "tokens_per_sec": 999.9, "samples": [{"prompt": "p", "base": "b", "tuned": "t"}]}).json()
    check("job4 succeeded", job_detail(h_zhang, j4["id"])["status"] == "SUCCEEDED")
    # 优先级相同按提交时间 FIFO：job1 最早提交 → 先被重新调度（断点续训）；job2 被 fan 配额阻塞，job3 无槽位
    check("job1 rescheduled for resume", job_detail(h_fan, j1["id"])["status"] == "SCHEDULED")
    check("job2 still QUEUED (quota)", job_detail(h_fan, j2["id"])["status"] == "QUEUED")
    check("job3 still QUEUED (no slot)", job_detail(h_zhang, j3["id"])["status"] == "QUEUED")
    requests.post(f"{BASE}/api/workers/test-w1/heartbeat", headers=SEC, json={"job_id": None})
    requests.post(f"{BASE}/api/workers/test-w1/started", headers=SEC, json={"job_id": j1["id"]})

    # 9. resume: job1 running on w1, gets checkpoint back, then w1 DIES mid-run
    r = requests.get(f"{BASE}/api/workers/test-w1/jobs/{j1['id']}/checkpoint_latest", headers=SEC)
    check("checkpoint_latest returns zip", r.status_code == 200 and b"checkpoint-10" in r.content)

    # simulate worker death: register w2 (same physical slot) and wait > timeout
    print(f"  ... 等待心跳超时（{hb_timeout:.0f}s + 1.5s，模拟节点失联）")
    time.sleep(hb_timeout + 1.5)
    requests.post(f"{BASE}/api/workers/register", headers=SEC,
                  json={"name": "test-w2", "hostname": "devbox2", "gpu_ids": ["GPU-0"]})
    d1 = job_detail(h_fan, j1["id"])
    check("watchdog requeued job1 (resume_count=2)", d1["status"] == "SCHEDULED" and d1["resume_count"] == 2
          and d1["worker_id"] == "test-w2", f"{d1['status']} rc={d1['resume_count']} w={d1['worker_id']}")

    # 10. w2 runs job1 to completion
    requests.post(f"{BASE}/api/workers/test-w2/heartbeat", headers=SEC, json={"job_id": None})
    requests.post(f"{BASE}/api/workers/test-w2/started", headers=SEC, json={"job_id": j1["id"]})
    r = requests.get(f"{BASE}/api/workers/test-w2/jobs/{j1['id']}/checkpoint_latest", headers=SEC)
    check("w2 can fetch checkpoint", r.status_code == 200 and b"checkpoint-10" in r.content)
    r = requests.post(f"{BASE}/api/workers/test-w2/stop", headers=SEC, json={
        "job_id": j1["id"], "outcome": "succeeded", "step": 10, "final_loss": 0.9, "tokens_per_sec": 666.0}).json()
    d1 = job_detail(h_fan, j1["id"])
    check("job1 SUCCEEDED after resume", d1["status"] == "SUCCEEDED", d1["status"])

    # job1 完成后：job2（fan，配额已释放）→ 接受调度并跑完 → job3（zhang）
    check("job2 SCHEDULED after job1", job_detail(h_fan, j2["id"])["status"] == "SCHEDULED")
    requests.post(f"{BASE}/api/workers/test-w2/heartbeat", headers=SEC, json={"job_id": None})
    requests.post(f"{BASE}/api/workers/test-w2/started", headers=SEC, json={"job_id": j2["id"]})
    requests.post(f"{BASE}/api/workers/test-w2/stop", headers=SEC, json={
        "job_id": j2["id"], "outcome": "succeeded", "step": 2, "final_loss": 1.2, "tokens_per_sec": 888.0})
    check("job3 SCHEDULED after job2", job_detail(h_zhang, j3["id"])["status"] == "SCHEDULED")
    requests.post(f"{BASE}/api/workers/test-w2/heartbeat", headers=SEC, json={"job_id": None})
    requests.post(f"{BASE}/api/workers/test-w2/started", headers=SEC, json={"job_id": j3["id"]})
    requests.post(f"{BASE}/api/workers/test-w2/stop", headers=SEC, json={
        "job_id": j3["id"], "outcome": "succeeded", "step": 2, "final_loss": 1.3, "tokens_per_sec": 777.0})

    # events timeline
    evs = requests.get(f"{BASE}/api/jobs/{j1['id']}/events", headers=h_fan).json()
    etypes = [e["type"] for e in evs]
    for must in ("CREATED", "SCHEDULED", "STARTED", "CHECKPOINT", "PREEMPT", "REQUEUED", "SUCCEEDED"):
        check(f"job1 event {must}", must in etypes, str(etypes))

    # 11. billing
    b = requests.get(f"{BASE}/api/billing", headers=h_fan).json()
    check("fan billing rows >= 2", len(b["rows"]) >= 2, str(len(b["rows"])))
    check("fan balance < 50", b["balance"] < 50.0, str(b["balance"]))
    check("job1 billed once", sum(1 for x in b["rows"] if x["job_id"] == j1["id"]) == 1)

    # 12. cancel queued job
    # fill the slot first (zhang submits queued job while empty? slot is free -> it'd schedule). Use fan quota trick: fan submits 2 jobs
    r = requests.post(f"{BASE}/api/jobs", headers=h_fan, json={
        "name": "job5-运行占位", "base_model": "Qwen3.5-0.8B", "dataset_id": ds_id, "priority": 5,
        "config": {"epochs": 1, "batch_size": 4, "grad_accum": 2}})
    j5 = r.json()
    # zhang submits job6: slot busy (job5 scheduled on w2) -> queued
    r = requests.post(f"{BASE}/api/jobs", headers=h_zhang, json={
        "name": "job6-待取消", "base_model": "Qwen3.5-0.8B", "dataset_id": ds_id, "priority": 5,
        "config": {"epochs": 1, "batch_size": 4, "grad_accum": 2}})
    j6 = r.json()
    check("job6 QUEUED", j6["status"] == "QUEUED", j6["status"])
    r = requests.post(f"{BASE}/api/jobs/{j6['id']}/cancel", headers=h_zhang).json()
    check("cancel queued job", r.get("ok") is True and job_detail(h_zhang, j6["id"])["status"] == "CANCELED")

    # 13. cluster view
    c = requests.get(f"{BASE}/api/cluster", headers=h_fan).json()
    check("cluster: 1 slot busy by job5", c["totals"]["gpus_total"] == 1 and c["totals"]["gpus_busy"] == 1,
          str(c["totals"]))
    check("cluster: 1 worker online (w1 lost, w2 alive)", c["totals"]["workers_online"] == 1, str(c["totals"]))

    # 14. 回队后再取消的计费（回归）：job5 在 w2 上运行过一段时间 → 被 job8 抢占回队 → 取消应结算累计 GPU 秒
    requests.post(f"{BASE}/api/workers/test-w2/heartbeat", headers=SEC, json={"job_id": None})
    requests.post(f"{BASE}/api/workers/test-w2/started", headers=SEC, json={"job_id": j5["id"]})
    time.sleep(1.2)
    r = requests.post(f"{BASE}/api/jobs", headers=h_zhang, json={
        "name": "job8-抢占者", "base_model": "Qwen3.5-0.8B", "dataset_id": ds_id, "priority": 9,
        "config": {"epochs": 1, "batch_size": 4, "grad_accum": 2}})
    j8 = r.json()
    d5 = job_detail(h_fan, j5["id"])
    check("job5 preempt_requested by job8", d5["preempt_requested"] is True)
    requests.post(f"{BASE}/api/workers/test-w2/stop", headers=SEC, json={
        "job_id": j5["id"], "outcome": "preempted", "step": 0, "message": "preempted"})
    d5 = job_detail(h_fan, j5["id"])
    check("job5 requeued with acc_gpu_seconds>0", d5["status"] == "QUEUED" and d5["acc_gpu_seconds"] > 0,
          f"{d5['status']} acc={d5['acc_gpu_seconds']}")
    bal_before = requests.get(f"{BASE}/api/me", headers=h_fan).json()["balance"]
    r = requests.post(f"{BASE}/api/jobs/{j5['id']}/cancel", headers=h_fan).json()
    d5 = job_detail(h_fan, j5["id"])
    bal_after = requests.get(f"{BASE}/api/me", headers=h_fan).json()["balance"]
    check("cancel requeued job → CANCELED", r.get("ok") is True and d5["status"] == "CANCELED", d5["status"])
    check("cancel requeued job → billed by accumulated gpu seconds",
          d5["cost_yuan"] > 0 and bal_after < bal_before, f"cost={d5['cost_yuan']} bal {bal_before}->{bal_after}")
    evs5 = requests.get(f"{BASE}/api/jobs/{j5['id']}/events", headers=h_fan).json()
    check("cancel event mentions settlement", any(e["type"] == "CANCELED" and "按已累计 GPU 用时结算" in (e["message"] or "") for e in evs5),
          str(evs5[-1])[:120])

    print(f"\n===== RESULT: {ok_cnt} passed, {fail_cnt} failed =====")
    sys.exit(0 if fail_cnt == 0 else 1)


if __name__ == "__main__":
    main()
