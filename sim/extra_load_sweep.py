# -*- coding: utf-8 -*-
"""补充轻负载仿真（评审建议）：λ = 0.06 / 0.08 / 0.09（理论负载率 ρ ≈ 0.58 / 0.77 / 0.87）。

主实验六档 λ ∈ {0.05..0.30} 中四档处于过载（ρ = λ·E[G·T]/C，E[G·T]≈77.16 GPU·s，C=8）；
本脚本补齐接近饱和前的三档，用于说明调度策略在正常/临界负载下的表现。
固定 8 卡、2 租户（各 4 卡配额）、400 任务、种子 0–9。

输出: sim/results/extra_load_sweep.json
用法: python sim/extra_load_sweep.py
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import generate_workload, simulate  # noqa: E402

LAMBDAS = (0.06, 0.08, 0.09)
POLICIES = ("FIFO", "PRIORITY", "PRIORITY+BACKFILL")
SEEDS = range(10)
N_JOBS = 400
N_GPUS = 8
EGT = 77.1559   # 10×400 任务上 E[gpus × duration_required] 的均值（GPU·s）


def main():
    out = {"meta": {"lambdas": list(LAMBDAS), "policies": list(POLICIES), "seeds": list(SEEDS),
                    "n_gpus": N_GPUS, "n_jobs": N_JOBS, "expected_gpu_seconds_per_job": EGT},
           "rows": []}
    print(f"{'lam':>5}{'rho':>6}{'policy':>18}{'mean_wait':>12}{'mean_wait_high':>15}{'gpu_util':>10}")
    for lam in LAMBDAS:
        rho = lam * EGT / N_GPUS
        for pol in POLICIES:
            mw, mwh, gu = [], [], []
            for seed in SEEDS:
                jobs = generate_workload(seed, lam, n_jobs=N_JOBS)
                m, _ = simulate(pol, jobs, n_gpus=N_GPUS)
                mw.append(m["mean_wait"]); mwh.append(m["mean_wait_high"]); gu.append(m["gpu_util"])
            row = {"lam": lam, "rho": round(rho, 3), "policy": pol,
                   "mean_wait": round(statistics.mean(mw), 2), "mean_wait_std": round(statistics.stdev(mw), 2),
                   "mean_wait_high": round(statistics.mean(mwh), 2),
                   "gpu_util": round(statistics.mean(gu), 4)}
            out["rows"].append(row)
            print(f"{lam:>5.2f}{rho:>6.2f}{pol:>18}{row['mean_wait']:>12.1f}{row['mean_wait_high']:>15.1f}{row['gpu_util']:>10.3f}")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "extra_load_sweep.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
