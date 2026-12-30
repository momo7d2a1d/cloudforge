"""Experiment driver for the CloudForge scheduling simulator.

Runs 5 policies x 6 arrival rates x 10 seeds (3000 jobs per policy/lambda
across seeds; 400 jobs per run) and writes to ``results/``:

    summary.csv                 one row per (policy, lambda, seed) run
    summary_agg.csv             policy x lambda mean/std of every metric
    key_findings.json           6 data-backed headline findings
    timeline_lam0.20_seed1.json complete job timelines for lambda=0.20, seed=1
    chart_load_curves.png       mean_wait / p95_wait / mean_turnaround / gpu_util vs lambda
    chart_gantt.png             GPU occupancy Gantt: FIFO vs PRIORITY+BACKFILL
    chart_preempt.png           high-priority wait and wasted_ratio, PRIORITY+BACKFILL vs PREEMPT

Usage:  python run_experiments.py
All chart text is in English (no CJK fonts required).
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import defaultdict
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from simulator import (
    CHECKPOINT_INTERVAL,
    LAMBDAS,
    N_GPUS,
    N_JOBS,
    POLICIES,
    PREEMPT_PRIORITY_CAP,
    PREEMPT_PRIORITY_GAP,
    PREEMPT_PRIORITY_STEP,
    QUOTAS,
    SEEDS,
    generate_workload,
    simulate,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

HEADLINE_LAMBDA = 0.20
TIMELINE_LAMBDA = 0.20
TIMELINE_SEED = 1
GANTT_POLICIES = ('FIFO', 'PRIORITY+BACKFILL')

CSV_COLUMNS = [
    'policy', 'lam', 'seed', 'n_jobs', 'completed', 'mean_wait', 'p95_wait',
    'max_wait', 'mean_turnaround', 'gpu_util', 'preemptions', 'preempted_jobs',
    'wasted_ratio', 'makespan', 'busy_gpu_seconds', 'wasted_job_seconds',
    'mean_wait_high', 'mean_wait_medium', 'mean_wait_low',
]

AGG_METRICS = [
    'mean_wait', 'p95_wait', 'max_wait', 'mean_turnaround', 'gpu_util',
    'preemptions', 'preempted_jobs', 'wasted_ratio', 'makespan',
    'mean_wait_high', 'mean_wait_medium', 'mean_wait_low',
]

# Fixed, colour-blind friendly (Okabe-Ito based) policy styling
POLICY_COLORS = {
    'FIFO': '#8C8C8C',
    'PRIORITY': '#E69F00',
    'PRIORITY+BACKFILL': '#0072B2',
    'EASY_BACKFILL': '#009E73',
    'PREEMPT': '#D55E00',
}
POLICY_MARKERS = {
    'FIFO': 'o', 'PRIORITY': 's', 'PRIORITY+BACKFILL': '^',
    'EASY_BACKFILL': 'D', 'PREEMPT': 'v',
}
POLICY_LINESTYLES = {
    'FIFO': '-', 'PRIORITY': '-', 'PRIORITY+BACKFILL': '-',
    'EASY_BACKFILL': (0, (4, 3)), 'PREEMPT': '-',
}
POLICY_LINEWIDTHS = {
    'FIFO': 1.8, 'PRIORITY': 1.8, 'PRIORITY+BACKFILL': 2.3,
    'EASY_BACKFILL': 2.0, 'PREEMPT': 2.0,
}

PRIORITY_COLORS = {1: '#7FB3D5', 5: '#F4B942', 9: '#D9534F'}
PRIORITY_LABELS = {1: 'Low (P=1)', 5: 'Medium (P=5)', 9: 'High (P=9)'}

TEXT_COLOR = '#222222'
MUTED_COLOR = '#555555'


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 11.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10.5,
        'axes.edgecolor': '#444444',
        'axes.labelcolor': TEXT_COLOR,
        'text.color': TEXT_COLOR,
        'xtick.color': '#333333',
        'ytick.color': '#333333',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.color': '#bbbbbb',
        'grid.alpha': 0.35,
        'grid.linestyle': '--',
        'grid.linewidth': 0.7,
        'legend.frameon': False,
        'figure.dpi': 150,
        'savefig.dpi': 150,
    })


# --------------------------------------------------------------------------
# Experiment sweep
# --------------------------------------------------------------------------
def run_sweep():
    """Run all (lambda, seed, policy) simulations.

    Workloads use common random numbers: for a given seed the same job
    attributes are reused across all policies and lambdas, so policy
    comparisons are paired.

    Returns (rows, timeline_doc, workload_stats).
    """
    rows = []
    timelines = {}
    durations = []
    demands = []      # gpus * duration_required per job

    for lam in LAMBDAS:
        for seed in SEEDS:
            jobs = generate_workload(seed, lam, n_jobs=N_JOBS)
            if abs(lam - HEADLINE_LAMBDA) < 1e-9:
                durations.extend(j.duration_required for j in jobs)
                demands.extend(j.gpus * j.duration_required for j in jobs)
            for policy in POLICIES:
                record = (abs(lam - TIMELINE_LAMBDA) < 1e-9 and seed == TIMELINE_SEED)
                metrics, timeline = simulate(policy, jobs, n_gpus=N_GPUS,
                                             quotas=QUOTAS, record_timeline=record)
                row = {'policy': policy, 'lam': lam, 'seed': seed}
                for key, val in metrics.items():
                    if key == 'policy':
                        continue
                    row[key] = val
                rows.append(row)
                if record:
                    timelines[policy] = [_round_segment(s) for s in timeline]
        print(f'  lambda={lam:.2f} done ({len(rows)} runs so far)', flush=True)

    rows.sort(key=lambda r: (POLICIES.index(r['policy']), r['lam'], r['seed']))
    workload_stats = {
        'mean_duration_required_s': mean(durations),
        'mean_gpu_demand_per_job_gpu_s': mean(demands),
    }
    timeline_doc = {
        'meta': {
            'lam': TIMELINE_LAMBDA,
            'seed': TIMELINE_SEED,
            'n_jobs': len(generate_workload(TIMELINE_SEED, TIMELINE_LAMBDA, n_jobs=N_JOBS)),
            'n_gpus': N_GPUS,
            'quotas': dict(QUOTAS),
            'policies': list(timelines.keys()),
        },
        'timelines': timelines,
    }
    return rows, timeline_doc, workload_stats


def _round_segment(seg):
    out = {
        'job': seg['job'],
        'tenant': seg['tenant'],
        'gpus': seg['gpus'],
        'slots': list(seg['slots']),
        'priority': seg['priority'],
        'init_priority': seg['init_priority'],
        'start': round(seg['start'], 3),
        'end': round(seg['end'], 3),
        'outcome': seg['outcome'],
    }
    if 'lost' in seg:
        out['lost'] = round(seg['lost'], 3)
    return out


def aggregate(rows):
    """policy x lambda x metric -> (mean, std, n) over seeds."""
    buckets = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for metric in AGG_METRICS:
            val = r.get(metric)
            if val is not None:
                buckets[(r['policy'], r['lam'])][metric].append(float(val))
    agg = {}
    for key, metrics in buckets.items():
        agg[key] = {}
        for metric in AGG_METRICS:
            vals = metrics.get(metric, [])
            mu = mean(vals) if vals else None
            sd = stdev(vals) if len(vals) > 1 else 0.0
            agg[key][metric] = (mu, sd, len(vals))
    return agg


# --------------------------------------------------------------------------
# File output: CSV / JSON
# --------------------------------------------------------------------------
def _fmt_cell(val):
    if val is None:
        return ''
    if isinstance(val, float):
        return f'{val:.6f}'
    return str(val)


def write_summary_csv(rows, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for r in rows:
            cells = []
            for col in CSV_COLUMNS:
                val = r.get(col)
                if col == 'lam':
                    cells.append(f'{val:.2f}')
                else:
                    cells.append(_fmt_cell(val))
            writer.writerow(cells)


def write_summary_agg_csv(agg, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['policy', 'lam', 'metric', 'mean', 'std', 'n'])
        for policy in POLICIES:
            for lam in LAMBDAS:
                for metric in AGG_METRICS:
                    mu, sd, n = agg[(policy, lam)][metric]
                    writer.writerow([
                        policy, f'{lam:.2f}', metric,
                        '' if mu is None else f'{mu:.6f}',
                        f'{sd:.6f}', n,
                    ])


def build_key_findings(agg, rows, workload_stats):
    L = HEADLINE_LAMBDA

    def m(policy, metric, lam=L):
        val = agg[(policy, lam)][metric][0]
        return 0.0 if val is None else float(val)

    def pct(old, new):
        return (new - old) / old * 100.0 if old else 0.0

    headline = {}
    for policy in POLICIES:
        headline[policy] = {
            metric: (None if agg[(policy, L)][metric][0] is None
                     else round(agg[(policy, L)][metric][0], 4))
            for metric in AGG_METRICS
        }

    findings = []

    # ---- 1. backfill vs FIFO at lambda = 0.20 --------------------------
    f_w, p_w = m('FIFO', 'mean_wait'), m('PRIORITY+BACKFILL', 'mean_wait')
    f_p95, p_p95 = m('FIFO', 'p95_wait'), m('PRIORITY+BACKFILL', 'p95_wait')
    f_t, p_t = m('FIFO', 'mean_turnaround'), m('PRIORITY+BACKFILL', 'mean_turnaround')
    f_u, p_u = m('FIFO', 'gpu_util'), m('PRIORITY+BACKFILL', 'gpu_util')
    findings.append({
        'id': 'backfill_vs_fifo_lambda_0.2',
        'statement': (
            f'At lambda=0.20, PRIORITY+BACKFILL vs FIFO: mean wait '
            f'{f_w:.1f} s -> {p_w:.1f} s ({pct(f_w, p_w):+.1f}%), p95 wait '
            f'{f_p95:.1f} s -> {p_p95:.1f} s ({pct(f_p95, p_p95):+.1f}%), '
            f'mean turnaround {f_t:.1f} s -> {p_t:.1f} s ({pct(f_t, p_t):+.1f}%), '
            f'gpu_util {f_u:.3f} -> {p_u:.3f} ({pct(f_u, p_u):+.1f}%). '
            f'Skipping jobs that do not fit keeps the 8 GPU slots busy '
            f'instead of stalling behind a blocked head job.'
        ),
        'metrics': {
            'FIFO': {'mean_wait': round(f_w, 2), 'p95_wait': round(f_p95, 2),
                     'mean_turnaround': round(f_t, 2), 'gpu_util': round(f_u, 4)},
            'PRIORITY+BACKFILL': {'mean_wait': round(p_w, 2), 'p95_wait': round(p_p95, 2),
                                  'mean_turnaround': round(p_t, 2), 'gpu_util': round(p_u, 4)},
            'mean_wait_change_pct': round(pct(f_w, p_w), 2),
            'p95_wait_change_pct': round(pct(f_p95, p_p95), 2),
            'mean_turnaround_change_pct': round(pct(f_t, p_t), 2),
        },
    })

    # ---- 2. strict priority vs backfill: who pays for priority? --------
    pri_w = m('PRIORITY', 'mean_wait')
    pri_u = m('PRIORITY', 'gpu_util')
    hi_f, hi_pri, hi_pbf, hi_pre = (
        m('FIFO', 'mean_wait_high'), m('PRIORITY', 'mean_wait_high'),
        m('PRIORITY+BACKFILL', 'mean_wait_high'), m('PREEMPT', 'mean_wait_high'))
    lo_f, lo_pri, lo_pbf, lo_pre = (
        m('FIFO', 'mean_wait_low'), m('PRIORITY', 'mean_wait_low'),
        m('PRIORITY+BACKFILL', 'mean_wait_low'), m('PREEMPT', 'mean_wait_low'))
    findings.append({
        'id': 'priority_vs_backfill_lambda_0.2',
        'statement': (
            f'At lambda=0.20, strict PRIORITY cuts high-priority (P=9) mean wait from '
            f'{hi_f:.1f} s (FIFO) to {hi_pri:.1f} s ({pct(hi_f, hi_pri):+.1f}%) but '
            f'starves low-priority (P=1) jobs ({lo_f:.1f} s -> {lo_pri:.1f} s, '
            f'{pct(lo_f, lo_pri):+.1f}%) and leaves GPUs idle (gpu_util {f_u:.3f} -> '
            f'{pri_u:.3f}), so overall mean wait barely moves ({f_w:.1f} s -> '
            f'{pri_w:.1f} s, {pct(f_w, pri_w):+.1f}%). Backfill (PRIORITY+BACKFILL) '
            f'fixes overall wait ({p_w:.1f} s) but lets low/medium backfilled jobs hold '
            f'GPUs (and tenant quota) when a P=9 job arrives, so high-priority mean wait is '
            f'{hi_pbf:.1f} s - worse than strict PRIORITY ({hi_pri:.1f} s), which is '
            f'the motivation for priority preemption ({hi_pre:.1f} s).'
        ),
        'metrics': {
            'mean_wait_high': {'FIFO': round(hi_f, 2), 'PRIORITY': round(hi_pri, 2),
                               'PRIORITY+BACKFILL': round(hi_pbf, 2), 'PREEMPT': round(hi_pre, 2)},
            'mean_wait_low': {'FIFO': round(lo_f, 2), 'PRIORITY': round(lo_pri, 2),
                              'PRIORITY+BACKFILL': round(lo_pbf, 2), 'PREEMPT': round(lo_pre, 2)},
            'mean_wait': {'FIFO': round(f_w, 2), 'PRIORITY': round(pri_w, 2),
                          'PRIORITY+BACKFILL': round(p_w, 2)},
            'gpu_util': {'FIFO': round(f_u, 4), 'PRIORITY': round(pri_u, 4),
                         'PRIORITY+BACKFILL': round(p_u, 4)},
        },
    })

    # ---- 3. preemption benefit and cost --------------------------------
    pre_w = m('PREEMPT', 'mean_wait')
    pre_p95 = m('PREEMPT', 'p95_wait')
    w_pbf, w_pre = m('PRIORITY+BACKFILL', 'wasted_ratio'), m('PREEMPT', 'wasted_ratio')
    pre_n = m('PREEMPT', 'preemptions')
    pre_jobs = m('PREEMPT', 'preempted_jobs')
    w_all = [m('PREEMPT', 'wasted_ratio', lam) for lam in LAMBDAS]
    findings.append({
        'id': 'preempt_effect_lambda_0.2',
        'statement': (
            f'Priority preemption (PREEMPT vs PRIORITY+BACKFILL, lambda=0.20): '
            f'high-priority (P=9) mean wait {hi_pbf:.1f} s -> {hi_pre:.1f} s '
            f'({pct(hi_pbf, hi_pre):+.1f}%), overall mean wait {p_w:.1f} s -> '
            f'{pre_w:.1f} s ({pct(p_w, pre_w):+.1f}%), low-priority (P=1) mean wait '
            f'{lo_pbf:.1f} s -> {lo_pre:.1f} s ({pct(lo_pbf, lo_pre):+.1f}%), p95 wait '
            f'{p_p95:.1f} s -> {pre_p95:.1f} s ({pct(p_p95, pre_p95):+.1f}%). Cost: '
            f'wasted work rises from {100 * w_pbf:.2f}% to {100 * w_pre:.2f}% of total '
            f'required work ({pre_n:.1f} preemptions/run, {pre_jobs:.1f} distinct jobs, '
            f'each losing < 15 s since checkpoints save progress every '
            f'{CHECKPOINT_INTERVAL:.0f} s); across lambdas wasted_ratio spans '
            f'{100 * min(w_all):.2f}%-{100 * max(w_all):.2f}% '
            f'({100 * w_all[0]:.2f}% at lambda=0.05, {100 * w_all[1]:.2f}% at '
            f'lambda=0.10, {100 * w_all[-1]:.2f}% at lambda=0.30, since with a long '
            f'backlog most running jobs are already high-priority or '
            f'priority-boosted and thus immune to preemption).'
        ),
        'metrics': {
            'mean_wait_high': {'PRIORITY+BACKFILL': round(hi_pbf, 2), 'PREEMPT': round(hi_pre, 2)},
            'mean_wait_high_change_pct': round(pct(hi_pbf, hi_pre), 2),
            'mean_wait': {'PRIORITY+BACKFILL': round(p_w, 2), 'PREEMPT': round(pre_w, 2)},
            'mean_wait_change_pct': round(pct(p_w, pre_w), 2),
            'mean_wait_low': {'PRIORITY+BACKFILL': round(lo_pbf, 2), 'PREEMPT': round(lo_pre, 2)},
            'wasted_ratio': {'PRIORITY+BACKFILL': round(w_pbf, 6), 'PREEMPT': round(w_pre, 6)},
            'wasted_ratio_by_lambda': {f'{lam:.2f}': round(w, 6) for lam, w in zip(LAMBDAS, w_all)},
            'preemptions_per_run': round(pre_n, 2),
            'preempted_jobs_per_run': round(pre_jobs, 2),
        },
    })

    # ---- 4. EASY_BACKFILL vs PRIORITY+BACKFILL -------------------------
    diffs_by_metric = {metric: 0.0 for metric in AGG_METRICS}
    for r in rows:
        if r['policy'] == 'EASY_BACKFILL':
            other = next(o for o in rows
                         if o['policy'] == 'PRIORITY+BACKFILL'
                         and o['lam'] == r['lam'] and o['seed'] == r['seed'])
            for metric in AGG_METRICS:
                if r[metric] is not None and other[metric] is not None:
                    diffs_by_metric[metric] = max(
                        diffs_by_metric[metric],
                        abs(float(r[metric]) - float(other[metric])))
    easy_w = m('EASY_BACKFILL', 'mean_wait')
    easy_p95 = m('EASY_BACKFILL', 'p95_wait')
    easy_u = m('EASY_BACKFILL', 'gpu_util')
    easy_hi = m('EASY_BACKFILL', 'mean_wait_high')
    easy_lo = m('EASY_BACKFILL', 'mean_wait_low')
    lite = LAMBDAS[0]  # lightest load: EASY and BACKFILL stay nearly identical
    lite_w_seed_max = max(
        abs(float(r['mean_wait']) - float(next(
            o for o in rows
            if o['policy'] == 'PRIORITY+BACKFILL' and o['lam'] == r['lam']
            and o['seed'] == r['seed'])['mean_wait']))
        for r in rows
        if r['policy'] == 'EASY_BACKFILL' and abs(r['lam'] - lite) < 1e-9)
    lite_u_easy, lite_u_pbf = m('EASY_BACKFILL', 'gpu_util', lite), m('PRIORITY+BACKFILL', 'gpu_util', lite)
    findings.append({
        'id': 'easy_vs_priority_backfill_lambda_0.2',
        'statement': (
            f'EASY_BACKFILL now differs from PRIORITY+BACKFILL because the tenant '
            f'quotas (4+4 = 8 GPUs) no longer cap concurrency below the 8-slot '
            f'cluster, so GPU slots do fill up and an EASY reservation for a blocked '
            f'head job does trigger. At lambda=0.20, PRIORITY+BACKFILL -> EASY_BACKFILL: '
            f'overall mean wait {p_w:.1f} s -> {easy_w:.1f} s ({pct(p_w, easy_w):+.1f}%), '
            f'p95 wait {p_p95:.1f} s -> {easy_p95:.1f} s ({pct(p_p95, easy_p95):+.1f}%), '
            f'gpu_util {p_u:.3f} -> {easy_u:.3f} ({pct(p_u, easy_u):+.1f}%), '
            f'high-priority (P=9) mean wait {hi_pbf:.1f} s -> {easy_hi:.1f} s '
            f'({pct(hi_pbf, easy_hi):+.1f}%) and low-priority (P=1) mean wait '
            f'{lo_pbf:.1f} s -> {easy_lo:.1f} s ({pct(lo_pbf, easy_lo):+.1f}%). '
            f'The reservation stops later arrivals from backfilling if they would '
            f'finish after the reservation time, so EASY protects high-priority '
            f'head jobs (high-priority mean wait {m("PRIORITY+BACKFILL", "mean_wait_high", 0.30):.1f} s -> '
            f'{m("EASY_BACKFILL", "mean_wait_high", 0.30):.1f} s at lambda=0.30) at '
            f'the cost of higher overall and low-priority wait and slightly lower '
            f'utilization. At lambda=0.05 the two policies are still nearly identical '
            f'(mean wait {m("PRIORITY+BACKFILL", "mean_wait", lite):.1f} s vs '
            f'{m("EASY_BACKFILL", "mean_wait", lite):.1f} s, max per-seed |difference| '
            f'{lite_w_seed_max:.2f} s; gpu_util {lite_u_pbf:.3f} vs {lite_u_easy:.3f}) '
            f'because contention is light; the gap opens at lambda=0.10 '
            f'(high-priority mean wait {m("PRIORITY+BACKFILL", "mean_wait_high", 0.10):.1f} s '
            f'vs {m("EASY_BACKFILL", "mean_wait_high", 0.10):.1f} s), widens at '
            f'lambda=0.15 ({m("PRIORITY+BACKFILL", "mean_wait_high", 0.15):.1f} s vs '
            f'{m("EASY_BACKFILL", "mean_wait_high", 0.15):.1f} s) and stays wide '
            f'through lambda=0.30.'
        ),
        'metrics': {
            'mean_wait': {'PRIORITY+BACKFILL': round(p_w, 2),
                          'EASY_BACKFILL': round(easy_w, 2)},
            'p95_wait': {'PRIORITY+BACKFILL': round(p_p95, 2),
                         'EASY_BACKFILL': round(easy_p95, 2)},
            'gpu_util': {'PRIORITY+BACKFILL': round(p_u, 4),
                         'EASY_BACKFILL': round(easy_u, 4)},
            'mean_wait_high': {'PRIORITY+BACKFILL': round(hi_pbf, 2),
                               'EASY_BACKFILL': round(easy_hi, 2)},
            'mean_wait_low': {'PRIORITY+BACKFILL': round(lo_pbf, 2),
                              'EASY_BACKFILL': round(easy_lo, 2)},
            'mean_wait_change_pct': round(pct(p_w, easy_w), 2),
            'mean_wait_high_change_pct': round(pct(hi_pbf, easy_hi), 2),
            'by_lambda_mean_wait': {
                f'{lam:.2f}': {
                    'PRIORITY+BACKFILL': round(m('PRIORITY+BACKFILL', 'mean_wait', lam), 2),
                    'EASY_BACKFILL': round(m('EASY_BACKFILL', 'mean_wait', lam), 2),
                } for lam in LAMBDAS
            },
            'by_lambda_gpu_util': {
                f'{lam:.2f}': {
                    'PRIORITY+BACKFILL': round(m('PRIORITY+BACKFILL', 'gpu_util', lam), 4),
                    'EASY_BACKFILL': round(m('EASY_BACKFILL', 'gpu_util', lam), 4),
                } for lam in LAMBDAS
            },
            'by_lambda_mean_wait_high': {
                f'{lam:.2f}': {
                    'PRIORITY+BACKFILL': round(m('PRIORITY+BACKFILL', 'mean_wait_high', lam), 2),
                    'EASY_BACKFILL': round(m('EASY_BACKFILL', 'mean_wait_high', lam), 2),
                } for lam in LAMBDAS
            },
            'max_abs_diff_vs_priority_backfill_by_metric': {
                k: round(v, 4) for k, v in diffs_by_metric.items() if v > 0
            },
            'max_abs_seed_diff_mean_wait_at_lambda_0.05': round(lite_w_seed_max, 4),
            'n_gpu_slots': N_GPUS,
            'max_concurrent_gpus_allowed_by_quotas': sum(QUOTAS.values()),
        },
    })

    # ---- 5. utilization ceiling and saturation --------------------------
    u05 = m('PRIORITY+BACKFILL', 'gpu_util', 0.05)
    u10 = m('PRIORITY+BACKFILL', 'gpu_util', 0.10)
    u30 = m('PRIORITY+BACKFILL', 'gpu_util', 0.30)
    fifo_utils = [m('FIFO', 'gpu_util', lam) for lam in LAMBDAS]
    pri_utils = [m('PRIORITY', 'gpu_util', lam) for lam in LAMBDAS]
    ceiling = sum(QUOTAS.values()) / float(N_GPUS)
    dur_mean = workload_stats['mean_duration_required_s']
    demand = workload_stats['mean_gpu_demand_per_job_gpu_s']
    eff_capacity = float(sum(QUOTAS.values()))
    load_at_005 = 0.05 * demand / eff_capacity
    findings.append({
        'id': 'utilization_ceiling_and_saturation',
        'statement': (
            f'Tenant quotas (4+4 GPUs) sum to {sum(QUOTAS.values())} GPUs = the full '
            f'{N_GPUS}-slot cluster, so they no longer cap cluster-wide gpu_util below '
            f'the physical ceiling of {ceiling:.2f}; gpu_util can rise above 0.5 '
            f'(PRIORITY+BACKFILL reaches {u05:.3f} at lambda=0.05, {u10:.3f} at '
            f'lambda=0.10, {p_u:.3f} at lambda=0.20 and {u30:.3f} at lambda=0.30). '
            f'A tenant quota still binds when one tenant alone wants more than 4 '
            f'concurrent GPUs (e.g. tenant bursts), leaving slots idle for that tenant '
            f'while the other tenant can still use up to its own 4 GPUs. FIFO stays at '
            f'{min(fifo_utils):.3f}-{max(fifo_utils):.3f} and PRIORITY at '
            f'{min(pri_utils):.3f}-{max(pri_utils):.3f} across all lambdas because '
            f'of head-of-line blocking. Mean job demand is {demand:.1f} GPU-s '
            f'({dur_mean:.1f} s x ~1.3 GPUs) against {eff_capacity:.0f} GPU-s/s of '
            f'capacity, so offered load is {load_at_005:.2f} at lambda=0.05 and the '
            f'cluster approaches saturation for every larger lambda '
            f'(PRIORITY+BACKFILL gpu_util {u10:.3f}-{max(u30, p_u):.3f}).'
        ),
        'metrics': {
            'gpu_util_ceiling': ceiling,
            'quota_gpus_per_tenant': dict(QUOTAS),
            'priority_backfill_gpu_util_by_lambda': {
                f'{lam:.2f}': round(m('PRIORITY+BACKFILL', 'gpu_util', lam), 4)
                for lam in LAMBDAS
            },
            'fifo_gpu_util_by_lambda': {
                f'{lam:.2f}': round(m('FIFO', 'gpu_util', lam), 4) for lam in LAMBDAS
            },
            'mean_duration_required_s': round(dur_mean, 2),
            'mean_gpu_demand_per_job_gpu_s': round(demand, 2),
            'offered_load_at_lambda_0.05': round(load_at_005, 3),
        },
    })

    # ---- 6. load scaling ------------------------------------------------
    f_w05, f_w30 = m('FIFO', 'mean_wait', 0.05), m('FIFO', 'mean_wait', 0.30)
    p_w05, p_w30 = m('PRIORITY+BACKFILL', 'mean_wait', 0.05), m('PRIORITY+BACKFILL', 'mean_wait', 0.30)
    hi_pre05, hi_pre30 = m('PREEMPT', 'mean_wait_high', 0.05), m('PREEMPT', 'mean_wait_high', 0.30)
    pn05, pn30 = m('PREEMPT', 'preemptions', 0.05), m('PREEMPT', 'preemptions', 0.30)
    pn_all = [m('PREEMPT', 'preemptions', lam) for lam in LAMBDAS]
    pk_i = max(range(len(LAMBDAS)), key=lambda i: pn_all[i])
    pk_lam = LAMBDAS[pk_i]
    findings.append({
        'id': 'load_scaling',
        'statement': (
            f'Load scaling from lambda=0.05 to lambda=0.30: FIFO mean wait grows '
            f'{f_w05:.0f} s -> {f_w30:.0f} s ({pct(f_w05, f_w30):+.1f}%) and '
            f'PRIORITY+BACKFILL {p_w05:.0f} s -> {p_w30:.0f} s '
            f'(x{p_w30 / p_w05:.1f}); PREEMPT keeps high-priority mean wait at '
            f'{hi_pre05:.1f} s -> {hi_pre30:.1f} s. Preemption activity peaks at '
            f'intermediate load (lambda={pk_lam:.2f}: {pn_all[pk_i]:.0f} '
            f'preemptions/run, wasted_ratio {100 * w_all[pk_i]:.2f}%) and then '
            f'declines to {pn30:.0f} preemptions/run (wasted_ratio '
            f'{100 * w_all[-1]:.2f}%) at lambda=0.30, because with a long backlog '
            f'most running jobs are already high-priority or priority-boosted.'
        ),
        'metrics': {
            'FIFO_mean_wait': {'0.05': round(f_w05, 2), '0.30': round(f_w30, 2)},
            'PRIORITY+BACKFILL_mean_wait': {'0.05': round(p_w05, 2), '0.30': round(p_w30, 2)},
            'PREEMPT_mean_wait_high': {'0.05': round(hi_pre05, 2), '0.30': round(hi_pre30, 2)},
            'PREEMPT_preemptions': {'0.05': round(pn05, 2), '0.30': round(pn30, 2)},
            'PREEMPT_peak_preemptions_at_lambda': {
                f'{pk_lam:.2f}': round(pn_all[pk_i], 2)},
            'PREEMPT_wasted_ratio': {'0.05': round(w_all[0], 6), '0.30': round(w_all[-1], 6)},
        },
    })

    return {
        'meta': {
            'n_gpus': N_GPUS,
            'tenants': sorted(QUOTAS.keys()),
            'quota_gpus_per_tenant': dict(QUOTAS),
            'gpu_util_ceiling': ceiling,
            'n_jobs_per_run': N_JOBS,
            'lambdas': list(LAMBDAS),
            'seeds': list(SEEDS),
            'policies': list(POLICIES),
            'checkpoint_interval_s': CHECKPOINT_INTERVAL,
            'preempt_priority_gap': PREEMPT_PRIORITY_GAP,
            'preempt_priority_step': PREEMPT_PRIORITY_STEP,
            'preempt_priority_cap': PREEMPT_PRIORITY_CAP,
            'wasted_ratio_definition': 'sum of lost job-seconds on preemption / sum of duration_required',
            'gpu_util_definition': 'busy GPU-seconds / (n_gpus * time of last completion)',
        },
        'headline_lambda_0.20': headline,
        'findings': findings,
    }


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def chart_load_curves(agg, path):
    panels = [
        ('mean_wait', 'Mean wait', 'Mean wait (s, log scale)', True),
        ('p95_wait', 'P95 wait', 'P95 wait (s, log scale)', True),
        ('mean_turnaround', 'Mean turnaround', 'Mean turnaround (s, log scale)', True),
        ('gpu_util', 'GPU utilization', 'GPU utilization (share of 8 slots)', False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    xs = list(LAMBDAS)
    for ax, (metric, title, ylabel, logy) in zip(axes.flat, panels):
        for policy in POLICIES:
            ys = [agg[(policy, lam)][metric][0] for lam in LAMBDAS]
            sds = [agg[(policy, lam)][metric][1] for lam in LAMBDAS]
            color = POLICY_COLORS[policy]
            ax.plot(
                xs, ys, color=color, marker=POLICY_MARKERS[policy],
                markersize=5.2, linewidth=POLICY_LINEWIDTHS[policy],
                linestyle=POLICY_LINESTYLES[policy], label=policy,
                zorder=4 if policy == 'EASY_BACKFILL' else 3,
            )
            if logy:
                lo = [max(y - s, 0.1) for y, s in zip(ys, sds)]
                hi = [y + s for y, s in zip(ys, sds)]
                ax.fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0)
        if logy:
            ax.set_yscale('log')
        else:
            ax.axhline(1.0, color='#444444', linestyle=':', linewidth=1.3, zorder=2)
            ax.text(xs[0] + 0.002, 0.985,
                    '8-GPU cluster capacity = 1.00 (quotas 4+4 = 8 GPUs)',
                    fontsize=8.5, color='#444444', va='top')
            ax.set_ylim(0.0, 1.04)
        ax.set_title(title, loc='left')
        ax.set_xlabel('Arrival rate lambda (jobs/s)')
        ax.set_ylabel(ylabel)
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{x:.2f}' for x in xs])
        ax.set_xlim(xs[0] - 0.012, xs[-1] + 0.012)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, fontsize=9.2,
               bbox_to_anchor=(0.5, 0.945), frameon=False, columnspacing=1.8,
               handlelength=2.6)
    fig.suptitle(
        'CloudForge scheduling policies vs. arrival rate '
        '(N=400 jobs, mean of 10 seeds, shaded band = +/-1 SD)',
        fontsize=12.5, fontweight='bold', y=0.985,
    )
    hi_easy = agg[('EASY_BACKFILL', HEADLINE_LAMBDA)]['mean_wait_high'][0]
    hi_pbf = agg[('PRIORITY+BACKFILL', HEADLINE_LAMBDA)]['mean_wait_high'][0]
    w_easy = agg[('EASY_BACKFILL', HEADLINE_LAMBDA)]['mean_wait'][0]
    w_pbf = agg[('PRIORITY+BACKFILL', HEADLINE_LAMBDA)]['mean_wait'][0]
    fig.text(
        0.5, 0.006,
        'Note: tenant quotas are 4+4 = 8 GPUs, so gpu_util is bounded only by the 8-slot cluster '
        'capacity (a per-tenant quota binds only when one tenant alone wants > 4 GPUs).\n'
        f'EASY_BACKFILL reserves for a blocked head job and differs from PRIORITY+BACKFILL: at lambda=0.20 '
        f'high-priority mean wait is {hi_easy:.1f} s vs {hi_pbf:.1f} s,\n'
        f'overall mean wait {w_easy:.1f} s vs {w_pbf:.1f} s (the two are nearly identical only at lambda=0.05).',
        ha='center', va='bottom', fontsize=8.3, color=MUTED_COLOR,
    )
    fig.tight_layout(rect=(0, 0.062, 1, 0.915))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_gantt(timeline_doc, path):
    timelines = timeline_doc['timelines']
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.4), sharex=True)
    for ax, policy in zip(axes, GANTT_POLICIES):
        segs = [s for s in timelines[policy] if s['outcome'] != 'cancelled']
        by_slot = defaultdict(list)
        for s in segs:
            for slot in s['slots']:
                by_slot[(slot, s['priority'])].append((s['start'], s['end'] - s['start']))
        for prio in (1, 5, 9):
            for slot in range(N_GPUS):
                ranges = by_slot.get((slot, prio))
                if ranges:
                    ax.broken_barh(ranges, (slot - 0.38, 0.76),
                                   facecolors=PRIORITY_COLORS[prio], edgecolor='none')
        makespan = max(s['end'] for s in segs)
        ax.set_yticks(range(N_GPUS))
        ax.set_yticklabels([f'slot {i}' for i in range(N_GPUS)])
        ax.set_ylim(-0.6, N_GPUS - 0.4)
        ax.set_xlim(0, makespan * 1.01)
        ax.set_ylabel('GPU slot')
        ax.set_title(
            f'{policy}  -  lambda={timeline_doc["meta"]["lam"]:.2f}, '
            f'seed={timeline_doc["meta"]["seed"]}, '
            f'{timeline_doc["meta"]["n_jobs"]} jobs, makespan = {makespan:,.0f} s',
            loc='left',
        )
        ax.grid(False)
        ax.grid(axis='x', linestyle='--', alpha=0.3)
        handles = [Patch(facecolor=PRIORITY_COLORS[p], label=PRIORITY_LABELS[p])
                   for p in (1, 5, 9)]
        ax.legend(handles=handles, loc='upper right', ncol=3, fontsize=8.8,
                  frameon=True, framealpha=0.92, edgecolor='#cccccc')
    axes[1].set_xlabel('Time (s)')
    fig.suptitle(
        'GPU occupancy timeline: FIFO vs. PRIORITY+BACKFILL (bars coloured by job priority)',
        fontsize=12.5, fontweight='bold',
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_preempt(agg, path, lam=HEADLINE_LAMBDA):
    pols = ['PRIORITY+BACKFILL', 'PREEMPT']
    xlabels = ['PRIORITY\n+BACKFILL', 'PREEMPT']
    colors = [POLICY_COLORS[p] for p in pols]
    x = [0, 1]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))

    # (a) high-priority mean wait
    ax = axes[0]
    vals = [agg[(p, lam)]['mean_wait_high'][0] for p in pols]
    errs = [agg[(p, lam)]['mean_wait_high'][1] for p in pols]
    ax.bar(x, vals, yerr=errs, width=0.55, color=colors, capsize=4, zorder=3,
           error_kw={'elinewidth': 1.1, 'ecolor': '#333333'})
    top = max(v + e for v, e in zip(vals, errs))
    for xi, v, e in zip(x, vals, errs):
        ax.text(xi, v + e + 0.025 * top, f'{v:.1f} s', ha='center', va='bottom',
                fontsize=10.5, fontweight='bold')
    delta = (vals[1] - vals[0]) / vals[0] * 100.0 if vals[0] else 0.0
    ax.set_title('(a) High-priority (P=9) mean wait, lambda=0.20', loc='left')
    ax.set_ylabel('Mean wait (s)')
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, top * 1.24)
    ax.text(0.5, 0.955, f'change: {delta:+.1f}%', transform=ax.transAxes,
            ha='center', va='top', fontsize=10.5, fontweight='bold', color='#222222')
    all_pbf = agg[('PRIORITY+BACKFILL', lam)]['mean_wait'][0]
    all_pre = agg[('PREEMPT', lam)]['mean_wait'][0]
    all_delta = (all_pre - all_pbf) / all_pbf * 100.0
    ax.text(0.78, 0.52,
            f'all-job mean wait\n{all_pbf:,.0f} s -> {all_pre:,.0f} s\n({all_delta:+.1f}%)',
            transform=ax.transAxes, ha='center', va='center', fontsize=8.8,
            color='#333333',
            bbox=dict(boxstyle='round,pad=0.35', fc='#f5f5f5', ec='#cccccc', lw=0.8))

    # (b) wasted work ratio
    ax = axes[1]
    vals = [100.0 * agg[(p, lam)]['wasted_ratio'][0] for p in pols]
    errs = [100.0 * agg[(p, lam)]['wasted_ratio'][1] for p in pols]
    ax.bar(x, vals, yerr=errs, width=0.55, color=colors, capsize=4, zorder=3,
           error_kw={'elinewidth': 1.1, 'ecolor': '#333333'})
    top = max(v + e for v, e in zip(vals, errs))
    for xi, v, e in zip(x, vals, errs):
        ax.text(xi, v + e + 0.025 * top, f'{v:.2f}%', ha='center', va='bottom',
                fontsize=10.5, fontweight='bold')
    pre_n = agg[('PREEMPT', lam)]['preemptions'][0]
    pre_jobs = agg[('PREEMPT', lam)]['preempted_jobs'][0]
    ax.set_title('(b) Wasted work ratio, lambda=0.20', loc='left')
    ax.set_ylabel('Lost work / total required work (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, max(top * 1.30, 0.6))
    ax.text(0.5, 0.975,
            f'PREEMPT: {pre_n:.1f} preemptions/run, {pre_jobs:.1f} jobs preempted',
            transform=ax.transAxes, ha='center', va='top', fontsize=8.8, color='#333333')

    fig.suptitle(
        'Benefit and cost of priority preemption at lambda=0.20 '
        '(mean +/- SD over 10 seeds)',
        fontsize=12.2, fontweight='bold',
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    _configure_matplotlib()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print('Running sweep: 5 policies x 6 lambdas x 10 seeds (N=400 jobs/run)...', flush=True)
    rows, timeline_doc, workload_stats = run_sweep()
    agg = aggregate(rows)

    summary_path = os.path.join(RESULTS_DIR, 'summary.csv')
    agg_path = os.path.join(RESULTS_DIR, 'summary_agg.csv')
    findings_path = os.path.join(RESULTS_DIR, 'key_findings.json')
    timeline_path = os.path.join(RESULTS_DIR, 'timeline_lam0.20_seed1.json')
    load_curve_path = os.path.join(RESULTS_DIR, 'chart_load_curves.png')
    gantt_path = os.path.join(RESULTS_DIR, 'chart_gantt.png')
    preempt_path = os.path.join(RESULTS_DIR, 'chart_preempt.png')

    write_summary_csv(rows, summary_path)
    write_summary_agg_csv(agg, agg_path)

    findings_doc = build_key_findings(agg, rows, workload_stats)
    with open(findings_path, 'w', encoding='utf-8') as f:
        json.dump(findings_doc, f, indent=2)
    with open(timeline_path, 'w', encoding='utf-8') as f:
        json.dump(timeline_doc, f, indent=1)

    chart_load_curves(agg, load_curve_path)
    chart_gantt(timeline_doc, gantt_path)
    chart_preempt(agg, preempt_path)

    # ---- console report (ASCII only) -----------------------------------
    print()
    print('=== Headline table at lambda=0.20 (mean over 10 seeds) ===')
    print(f"{'policy':18s} {'mean_wait':>10s} {'p95_wait':>10s} {'turnaround':>11s} "
          f"{'gpu_util':>9s} {'hi_wait':>9s} {'low_wait':>9s} {'wasted%':>8s} {'preempt':>8s}")
    for policy in POLICIES:
        mu = lambda k: agg[(policy, HEADLINE_LAMBDA)][k][0]
        print(f"{policy:18s} {mu('mean_wait'):10.1f} {mu('p95_wait'):10.1f} "
              f"{mu('mean_turnaround'):11.1f} {mu('gpu_util'):9.3f} "
              f"{mu('mean_wait_high'):9.1f} {mu('mean_wait_low'):9.1f} "
              f"{100 * mu('wasted_ratio'):8.2f} {mu('preemptions'):8.1f}")

    print()
    print('=== Key findings ===')
    for i, fd in enumerate(findings_doc['findings'], 1):
        print(f'{i}. [{fd["id"]}]')
        print(f'   {fd["statement"]}')

    elapsed = time.perf_counter() - t0
    print()
    print('=== Output files ===')
    for p in (summary_path, agg_path, findings_path, timeline_path,
              load_curve_path, gantt_path, preempt_path):
        ok = os.path.isfile(p)
        size = os.path.getsize(p) if ok else 0
        print(f'  {p}  ({size:,} bytes)')
    print(f'Total runtime: {elapsed:.1f} s ({len(rows)} simulation runs)')


if __name__ == '__main__':
    main()
