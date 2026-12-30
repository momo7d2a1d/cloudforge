# -*- coding: utf-8 -*-
"""对照实验：把仿真 PREEMPT 的配额规则对齐平台调度器（评审建议）。

平台调度器（control_plane/scheduler.py）对「被租户配额阻塞」的排队任务只跳过、
不触发抢占；原仿真 PREEMPT 允许该任务抢占同租户低优先级任务来腾出配额。
本脚本在 8 卡、λ=0.20、种子 0–9（每次 400 任务）下比较四种条件：

  A. 原仿真 PRIORITY+BACKFILL（配额 4+4）        —— 不抢占的基线
  B. 原仿真 PREEMPT（配额 4+4，含租户内抢占）     —— 主实验中的 PREEMPT
  C. PREEMPT + 对齐平台配额判断（preempt_quota_blocked=True，配额 4+4）
  D. C + 放宽配额到 6+6（配额之和 > 集群容量，GPU 槽位可占满，抢占在槽位竞争时发生）

输出: sim/results/extra_contrast.json（含每行均值与标准差）

用法: python sim/extra_contrast.py
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import generate_workload, simulate  # noqa: E402

LAM = 0.20
N_GPUS = 8
N_JOBS = 400
SEEDS = range(10)


def run(policy, quotas, aligned):
    means = {"preemptions": [], "mean_wait_high": [], "mean_wait": [], "wasted_ratio": []}
    for seed in SEEDS:
        jobs = generate_workload(seed, LAM, n_jobs=N_JOBS)
        m, _ = simulate(policy, jobs, n_gpus=N_GPUS, quotas=quotas,
                        preempt_quota_blocked=aligned)
        for k in means:
            means[k].append(m[k])
    out = {}
    for k, v in means.items():
        nd = 4 if k == "wasted_ratio" else 2
        out[k] = round(statistics.mean(v), nd)
        out[k + "_std"] = round(statistics.stdev(v), nd)
    return out


def main():
    q4 = {"A": 4, "B": 4}
    q6 = {"A": 6, "B": 6}
    rows = [
        ("A 原仿真 PRIORITY+BACKFILL（配额 4+4）", "PRIORITY+BACKFILL", q4, False),
        ("B 原仿真 PREEMPT（配额 4+4，含租户内抢占）", "PREEMPT", q4, False),
        ("C PREEMPT + 对齐平台配额判断（配额 4+4）", "PREEMPT", q4, True),
        ("D 对齐规则 + 放宽配额（6+6，槽位可占满）", "PREEMPT", q6, True),
    ]
    results = []
    print(f"{'condition':<52}{'quota':>6}{'preemptions':>13}{'high_wait_s':>13}{'mean_wait_s':>13}{'wasted':>9}")
    for label, policy, quotas, aligned in rows:
        r = run(policy, quotas, aligned)
        r.update({"label": label, "policy": policy, "quotas": quotas,
                  "preempt_quota_blocked": aligned, "lam": LAM,
                  "n_gpus": N_GPUS, "n_jobs": N_JOBS, "seeds": list(SEEDS)})
        results.append(r)
        print(f"{label:<52}{quotas['A']:>6}{r['preemptions']:>10.1f}±{r['preemptions_std']:<4.1f}"
              f"{r['mean_wait_high']:>8.1f}±{r['mean_wait_high_std']:<4.1f}"
              f"{r['mean_wait']:>8.1f}±{r['mean_wait_std']:<4.1f}"
              f"{r['wasted_ratio'] * 100:>7.2f}%")
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "extra_contrast.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"desc": "PREEMPT alignment with platform quota-skip rule (review follow-up)",
                   "lam": LAM, "seeds": list(SEEDS), "rows": results}, f, ensure_ascii=False, indent=2)
    print("saved", out_path)


if __name__ == "__main__":
    main()
