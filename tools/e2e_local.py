# -*- coding: utf-8 -*-
"""本地真实训练端到端验证：上传数据集 → 提交任务 → 等待 Worker 执行完成 → 检查产物"""
import argparse
import json
import sys
import time

import requests

BASE = "http://127.0.0.1:8000"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="zhangyihao")
    ap.add_argument("--name", default="local-cpu-smoke")
    ap.add_argument("--priority", type=int, default=5)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--ga", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--dataset", default="data/cloud_qa.jsonl")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    r = requests.post(f"{BASE}/api/auth/login", json={"username": args.user, "password": "cloudforge"})
    r.raise_for_status()
    h = {"Authorization": "Bearer " + r.json()["token"]}

    # dataset: reuse if a dataset named cloud-qa exists
    ds_list = requests.get(f"{BASE}/api/datasets", headers=h).json()
    ds = next((d for d in ds_list if d["name"] == "cloud-qa"), None)
    if ds is None:
        with open(args.dataset, "rb") as f:
            r = requests.post(f"{BASE}/api/datasets", headers=h, data={"name": "cloud-qa"},
                              files={"file": ("cloud_qa.jsonl", f)})
        r.raise_for_status()
        ds = r.json()
    print(f"dataset: {ds['id']} rows={ds['num_rows']}")

    r = requests.post(f"{BASE}/api/jobs", headers=h, json={
        "name": args.name, "base_model": "Qwen3.5-0.8B", "dataset_id": ds["id"], "priority": args.priority,
        "config": {"epochs": 1, "batch_size": args.bs, "grad_accum": args.ga, "seq_len": args.seq,
                   "max_steps": args.steps, "save_every": args.save_every, "lora_r": 8},
    })
    r.raise_for_status()
    job = r.json()
    jid = job["id"]
    print(f"job submitted: {jid} status={job['status']} max_steps={job['max_steps']}")

    t0 = time.time()
    last_line = ""
    while True:
        d = requests.get(f"{BASE}/api/jobs/{jid}", headers=h).json()
        line = f"[{time.time()-t0:6.0f}s] status={d['status']:9s} step={d['current_step']}/{d['max_steps']} loss={d.get('final_loss')} worker={d.get('worker_id')} resume={d['resume_count']}"
        if line != last_line:
            print(line, flush=True)
            last_line = line
        if d["status"] in ("SUCCEEDED", "FAILED", "CANCELED"):
            break
        if time.time() - t0 > args.timeout:
            print("TIMEOUT")
            sys.exit(2)
        time.sleep(3)

    evs = requests.get(f"{BASE}/api/jobs/{jid}/events", headers=h).json()
    print("\n--- events ---")
    for e in evs:
        print(f"  {e['type']:12s} {e['message'][:110]}")
    ms = requests.get(f"{BASE}/api/jobs/{jid}/metrics", headers=h).json()
    print(f"\nmetrics: {len(ms)} rows; last: {ms[-1] if ms else None}")
    if d["status"] == "SUCCEEDED":
        print("final_loss:", d["final_loss"], "tps:", d["tokens_per_sec"], "artifact_bytes:", d["artifact_size"])
        samples = d.get("samples") or []
        for s in samples:
            print("\nQ:", s["prompt"])
            print("  base :", s["base"][:150].replace("\n", " "))
            print("  tuned:", s["tuned"][:150].replace("\n", " "))
        r = requests.get(f"{BASE}/api/jobs/{jid}/artifact", headers=h)
        out = f"_artifact_{jid}.zip"
        with open(out, "wb") as f:
            f.write(r.content)
        print(f"\nartifact saved: {out} ({len(r.content)/1048576:.1f} MB)")
    if d["status"] == "FAILED":
        print("ERROR:", d.get("error"))
        logs = requests.get(f"{BASE}/api/jobs/{jid}/logs", headers=h).json()
        print("\n".join(l["line"] for l in logs[-15:]))


if __name__ == "__main__":
    main()
