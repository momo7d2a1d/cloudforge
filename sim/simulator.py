"""CloudForge discrete-event scheduling simulator.

Pure research/experiment code: no network, no cloud resources.

Simulates an 8-GPU slot cluster shared by two tenants (A, B) with a
concurrency quota of 4 GPUs per tenant (running jobs of a tenant may occupy
at most 4 GPUs in total; the combined quota 4+4 = 8 GPUs equals the whole
cluster, so quotas do not cap overall utilization, but a single tenant's
quota can still bind when that tenant alone has > 4 GPUs of running work).
Five scheduling policies are provided:

    FIFO               strict head-of-line blocking, submit-time order
    PRIORITY           strict head-of-line blocking, (priority desc, submit asc)
    PRIORITY+BACKFILL  priority order, jobs that do not fit (not enough free
                       GPUs, or tenant quota exhausted) are skipped so later
                       jobs can backfill the gap
    EASY_BACKFILL      like PRIORITY+BACKFILL, but the first job that does not
                       fit (head) gets an EASY-style reservation time; jobs
                       behind it may only backfill if they finish no later
                       than the reservation time
    PREEMPT            PRIORITY+BACKFILL + priority preemption: after
                       backfilling, if a queued job is blocked (cannot start)
                       and its priority is >= 3 above some running job(s), the
                       blocked job is enabled by preempting its lowest-priority
                       eligible running jobs (ties: latest start) that actually
                       free the resources it needs.  A victim stops
                       immediately, loses the work since its last checkpoint,
                       is re-queued with priority + 1 (capped at 9) and
                       resumes from the last checkpoint at a later event.
                       Details of the PREEMPT rule as implemented:
                         * with priority levels {1, 5, 9} a gap >= 3 means
                           P=9 can preempt P=5 and P=1, P=5 can preempt P=1;
                         * preemption only happens when it enables the blocked
                           higher-priority job to start (a victim of another
                           tenant is never preempted when only the blocked
                           job's tenant quota is short), and the minimal set
                           of lowest-priority victims is chosen;
                         * victims preempted at instant t are not restarted in
                           the same dispatch round; a job that would be
                           preempted after zero execution time (started at t)
                           is simply un-started (no lost work, no priority
                           boost).  This keeps the dispatch/preempt loop
                           free of zero-cost preemption churn;
                         * every real preemption raises the victim's priority
                           by 1 (cap 9) and only jobs >= 3 below a blocked job
                           are eligible, so a job can be preempted at most 6
                           times over the whole run and the loop converges.

Model summary
-------------
* Jobs arrive as a Poisson process (rate lam jobs/s); N jobs are generated or
  the process stops at ARRIVAL_HORIZON = 30 000 s.  Every submitted job is
  simulated until completion (the makespan may exceed 30 000 s under heavy
  load).
* gpus_required in {1, 2} with P(2) = 0.3; priority in {1, 5, 9} with
  probabilities 0.2 / 0.6 / 0.2; duration ~ Lognormal(mean 60 s, sigma 0.6)
  truncated to [5, 600] s.
* Checkpoint every 15 s of execution: when a running job is preempted after a
  segment of length `seg`, the work since the last checkpoint is lost::

      checkpointed = floor(seg / 15) * 15
      remaining   -= checkpointed
      lost         = seg - checkpointed        (0 <= lost < 15)

  Progress saved in earlier segments is cumulative because `remaining` carries
  over from segment to segment.  A job that runs to completion finishes
  regardless of checkpoint boundaries.
* gpu_util = busy GPU-seconds / (n_gpus * last_completion_time).  Busy
  GPU-seconds include work that is later lost to preemption.
* wasted_ratio = sum(lost job-seconds) / sum(duration_required).
* mean_wait / p95_wait / max_wait are computed from submit -> FIRST start;
  turnaround is submit -> final completion.

All randomness is confined to ``generate_workload`` via an independent
``random.Random(seed)``, so results are deterministic and reproducible.
"""

from __future__ import annotations

import bisect
import heapq
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# Model constants
# --------------------------------------------------------------------------
CHECKPOINT_INTERVAL = 15.0      # seconds of execution between checkpoints
PREEMPT_PRIORITY_GAP = 3        # min priority gap that justifies a preemption
PREEMPT_PRIORITY_STEP = 1       # victim priority boost per preemption
PREEMPT_PRIORITY_CAP = 9        # upper bound of the boosted priority

DURATION_MEAN = 60.0            # mean of the (untruncated) lognormal, seconds
DURATION_SIGMA = 0.6
DURATION_MIN = 5.0
DURATION_MAX = 600.0
DURATION_MU = math.log(DURATION_MEAN) - 0.5 * DURATION_SIGMA ** 2

P_GPUS_2 = 0.3                  # P(gpus_required == 2)
P_TENANT_A = 0.5                # P(tenant == 'A')
PRIORITY_PROBS = ((1, 0.2), (5, 0.6), (9, 0.2))   # (priority, cumulative-prob)

ARRIVAL_HORIZON = 30000.0       # no new jobs are submitted after this time (s)
N_GPUS = 8
QUOTAS = {'A': 4, 'B': 4}
N_JOBS = 400

LAMBDAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
SEEDS = tuple(range(10))
POLICIES = ('FIFO', 'PRIORITY', 'PRIORITY+BACKFILL', 'EASY_BACKFILL', 'PREEMPT')


# --------------------------------------------------------------------------
# Workload
# --------------------------------------------------------------------------
@dataclass
class Job:
    """A simulation job.

    ``priority`` and ``remaining_work`` are the *current* scheduling state and
    are mutated by the simulator (on a private copy).  ``init_priority`` is the
    priority the job was submitted with and is used for per-class statistics.
    """

    idx: int
    submit_time: float
    tenant: str
    gpus: int
    priority: int
    init_priority: int
    duration_required: float
    remaining_work: float
    first_start: Optional[float] = None
    finish_time: Optional[float] = None
    preempt_count: int = 0


def _clone_job(job: Job) -> Job:
    """Fresh runtime copy of a job (input workload is never mutated)."""
    return Job(
        idx=job.idx,
        submit_time=job.submit_time,
        tenant=job.tenant,
        gpus=job.gpus,
        priority=job.init_priority,
        init_priority=job.init_priority,
        duration_required=job.duration_required,
        remaining_work=job.duration_required,
    )


def generate_workload(seed: int, lam: float, n_jobs: int = N_JOBS,
                      arrival_horizon: float = ARRIVAL_HORIZON) -> List[Job]:
    """Generate a reproducible Poisson workload.

    Job attributes (tenant, gpus, priority, duration) are drawn in a fixed
    order for every job, and arrivals use inter-arrival times ~ Exp(lam).
    Generation stops after ``n_jobs`` jobs or when the next arrival would be
    later than ``arrival_horizon`` seconds.
    """
    if lam <= 0:
        raise ValueError('lam must be positive')
    rng = random.Random(seed)
    jobs: List[Job] = []
    t = 0.0
    for idx in range(n_jobs):
        t += rng.expovariate(lam)
        if t > arrival_horizon:
            break
        tenant = 'A' if rng.random() < P_TENANT_A else 'B'
        gpus = 2 if rng.random() < P_GPUS_2 else 1
        u = rng.random()
        cum = 0.0
        priority = PRIORITY_PROBS[-1][0]
        for level, prob in PRIORITY_PROBS:
            cum += prob
            if u < cum:
                priority = level
                break
        duration = rng.lognormvariate(DURATION_MU, DURATION_SIGMA)
        duration = min(DURATION_MAX, max(DURATION_MIN, duration))
        jobs.append(Job(
            idx=idx,
            submit_time=t,
            tenant=tenant,
            gpus=gpus,
            priority=priority,
            init_priority=priority,
            duration_required=duration,
            remaining_work=duration,
        ))
    return jobs


# --------------------------------------------------------------------------
# Small statistics helpers (stdlib only)
# --------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, ``q`` in [0, 1] (numpy 'linear')."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    frac = pos - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def _mean(values: Sequence[float]) -> Optional[float]:
    return (sum(values) / len(values)) if values else None


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------
class _Run:
    """State of one running segment of a job."""

    __slots__ = ('job', 'start', 'end', 'slots', 'gpus', 'tenant', 'run_id',
                 'prio_at_start', 'tl_idx')

    def __init__(self, job: Job, start: float, end: float, slots: List[int],
                 tenant: str, run_id: int, prio_at_start: int, tl_idx: int):
        self.job = job
        self.start = start
        self.end = end                  # expected completion (start + remaining)
        self.slots = slots
        self.gpus = len(slots)
        self.tenant = tenant
        self.run_id = run_id
        self.prio_at_start = prio_at_start
        self.tl_idx = tl_idx            # index into timeline (or -1)


def simulate(policy: str, jobs: Sequence[Job], n_gpus: int = N_GPUS,
             quotas: Optional[Dict[str, int]] = None,
             record_timeline: bool = False,
             preempt_quota_blocked: bool = False
             ) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    """Discrete-event simulation of one (policy, workload) run.

    Returns ``(metrics, timeline)`` where ``timeline`` is a list of executed
    job segments (``None`` unless ``record_timeline`` is True).  The input
    ``jobs`` are not mutated.

    ``preempt_quota_blocked`` (default False, original PREEMPT semantics):
    when True, a queued job blocked by its tenant quota is never allowed to
    preempt running jobs (it is only skipped) -- this aligns the simulated
    PREEMPT rule with the real platform scheduler (scheduler.py skips
    quota-blocked jobs in the preemption loop).  Used by extra_contrast.py.
    """
    if policy not in POLICIES:
        raise ValueError(f'unknown policy: {policy!r}')
    quotas = dict(QUOTAS if quotas is None else quotas)

    clones = [_clone_job(j) for j in jobs]
    n_jobs = len(clones)

    # ---- mutable simulation state -------------------------------------
    now = 0.0
    free_slots: List[int] = list(range(n_gpus))       # sorted free slot ids
    tenant_used: Dict[str, int] = {t: 0 for t in quotas}
    running: Dict[int, _Run] = {}                     # job idx -> _Run
    completion_heap: List[Tuple[float, int, int]] = []  # (end, run_id, job_idx)
    queue: List[Tuple[Tuple[float, float, int], Job]] = []  # sorted entries
    next_run_id = 0
    finished: List[Job] = []
    timeline: Optional[List[Dict[str, Any]]] = [] if record_timeline else None

    busy_gpu_seconds = 0.0
    wasted_job_seconds = 0.0
    wasted_gpu_seconds = 0.0
    preemptions = 0

    # ---- helpers -------------------------------------------------------
    def _queue_key(job: Job) -> Tuple[float, float, int]:
        if policy == 'FIFO':
            return (0.0, job.submit_time, job.idx)
        return (-float(job.priority), job.submit_time, job.idx)

    def _enqueue(job: Job) -> None:
        bisect.insort(queue, (_queue_key(job), job))

    def _fits(job: Job) -> bool:
        return (job.gpus <= len(free_slots)
                and tenant_used[job.tenant] + job.gpus <= quotas[job.tenant])

    def _start(job: Job, t: float) -> None:
        nonlocal next_run_id
        k = job.gpus
        slots = free_slots[:k]
        del free_slots[:k]
        tenant_used[job.tenant] += k
        if job.first_start is None:
            job.first_start = t
        end = t + job.remaining_work
        tl_idx = -1
        if timeline is not None:
            tl_idx = len(timeline)
            timeline.append({
                'job': job.idx,
                'tenant': job.tenant,
                'gpus': k,
                'slots': list(slots),
                'priority': job.priority,
                'init_priority': job.init_priority,
                'start': t,
                'end': end,
                'outcome': 'running',
            })
        run = _Run(job, t, end, slots, job.tenant, next_run_id,
                   job.priority, tl_idx)
        next_run_id += 1
        running[job.idx] = run
        heapq.heappush(completion_heap, (end, run.run_id, job.idx))

    def _release(run: _Run) -> None:
        for s in run.slots:
            bisect.insort(free_slots, s)
        tenant_used[run.tenant] -= run.gpus

    def _finish(job_idx: int, t: float) -> None:
        nonlocal busy_gpu_seconds
        run = running.pop(job_idx)
        job = run.job
        busy_gpu_seconds += run.gpus * (t - run.start)
        _release(run)
        job.finish_time = t
        if timeline is not None:
            seg = timeline[run.tl_idx]
            seg['end'] = t
            seg['outcome'] = 'completed'
        finished.append(job)

    def _preempt(job_idx: int, t: float) -> None:
        nonlocal busy_gpu_seconds, wasted_job_seconds, wasted_gpu_seconds, preemptions
        run = running.pop(job_idx)
        job = run.job
        seg = t - run.start
        checkpointed = int((seg + 1e-9) // CHECKPOINT_INTERVAL) * CHECKPOINT_INTERVAL
        if checkpointed > seg:              # numerical guard only
            checkpointed = seg
        lost = max(0.0, seg - checkpointed)
        job.remaining_work -= checkpointed
        if job.remaining_work < 1e-9:       # never expected (seg < remaining)
            job.remaining_work = 1e-9
        job.preempt_count += 1
        job.priority = min(PREEMPT_PRIORITY_CAP,
                           job.priority + PREEMPT_PRIORITY_STEP)
        busy_gpu_seconds += run.gpus * seg
        wasted_job_seconds += lost
        wasted_gpu_seconds += run.gpus * lost
        preemptions += 1
        _release(run)
        if timeline is not None:
            seg_rec = timeline[run.tl_idx]
            seg_rec['end'] = t
            seg_rec['outcome'] = 'preempted'
            seg_rec['lost'] = lost
        _enqueue(job)

    # ---- dispatch rules ------------------------------------------------
    def _dispatch_hol(t: float) -> None:
        """FIFO / PRIORITY: strict head-of-line blocking."""
        while queue:
            job = queue[0][1]
            if _fits(job):
                queue.pop(0)
                _start(job, t)
            else:
                break

    def _dispatch_backfill(t: float, skip: Optional[set] = None) -> None:
        """PRIORITY+BACKFILL: scan the sorted queue, start jobs that fit,
        skip jobs that do not fit (free GPUs or tenant quota exhausted).

        ``skip`` optionally holds job indices that must not be (re)started in
        this dispatch round (jobs preempted at this very instant: they stay
        queued and resume at the next event instead of bouncing at t).
        """
        if not queue or not free_slots:
            return
        kept: List[Tuple[Tuple[float, float, int], Job]] = []
        stopped = False
        for entry in queue:
            if stopped:
                kept.append(entry)
                continue
            job = entry[1]
            if skip is not None and job.idx in skip:
                kept.append(entry)
            elif _fits(job):
                _start(job, t)
            else:
                kept.append(entry)
            # nothing further can start once GPUs or all tenant quotas are full
            if not free_slots or all(tenant_used[t2] >= quotas[t2]
                                     for t2 in quotas):
                stopped = True
        queue[:] = kept

    def _reservation_time(need: int, t: float) -> float:
        """Earliest time at which ``need`` slots are free (GPU only)."""
        avail = len(free_slots)
        if avail >= need:
            return t
        finishes = sorted((r.end, r.gpus) for r in running.values())
        for end, g in finishes:
            avail += g
            if avail >= need:
                return end
        return math.inf

    def _dispatch_easy(t: float) -> None:
        """EASY_BACKFILL: reservation for the first job that cannot start.

        The reservation is derived from the first blocked job only; if that
        head job is blocked by its tenant quota alone (GPUs are available) no
        reservation is set and the rest of the queue behaves like plain
        backfill (skip and continue).
        """
        if not queue:
            return
        reservation: Optional[float] = None
        head_blocked = False
        kept: List[Tuple[Tuple[float, float, int], Job]] = []
        for entry in queue:
            job = entry[1]
            free = len(free_slots)
            gpu_ok = free >= job.gpus
            quota_ok = tenant_used[job.tenant] + job.gpus <= quotas[job.tenant]
            if gpu_ok and quota_ok:
                if reservation is None or t + job.remaining_work <= reservation + 1e-9:
                    _start(job, t)
                else:
                    kept.append(entry)
                continue
            # job cannot start
            if not head_blocked:
                head_blocked = True
                if not gpu_ok:
                    reservation = _reservation_time(job.gpus, t)
            kept.append(entry)
        queue[:] = kept

    def _unstart(job_idx: int, t: float) -> None:
        """Undo the start of a job that began at this very instant ``t``.

        A job that has executed zero time cannot lose any work; when preemption
        selects such a job it is simply not started in this dispatch round (no
        preemption is counted, no priority boost, first_start is restored).
        """
        run = running.pop(job_idx)
        job = run.job
        _release(run)
        if job.first_start is not None and job.first_start >= t - 1e-12:
            job.first_start = None
        if timeline is not None:
            seg = timeline[run.tl_idx]
            seg['end'] = t
            seg['outcome'] = 'cancelled'
        _enqueue(job)

    def _plan_victims(q: Job) -> Optional[List[_Run]]:
        """Lowest-priority-first victim set that makes blocked job ``q`` fit.

        Eligible victims are running jobs whose priority is at least
        PREEMPT_PRIORITY_GAP below ``q.priority``; ties are broken by latest
        start (then highest job index).  Victims are taken greedily in that
        order, skipping jobs whose preemption would not reduce any resource
        deficit of ``q`` (e.g. another tenant when only the tenant quota of
        ``q`` is short).  Returns None when ``q`` cannot be enabled.
        """
        free = len(free_slots)
        used_t = tenant_used[q.tenant]
        if preempt_quota_blocked and used_t + q.gpus > quotas[q.tenant]:
            # 对齐平台规则：被配额阻塞的排队任务不触发抢占（只跳过，等待配额自然释放）
            return None
        eligible = sorted(
            (r for r in running.values()
             if q.priority - r.job.priority >= PREEMPT_PRIORITY_GAP),
            key=lambda r: (r.job.priority, -r.start, -r.job.idx))
        victims: List[_Run] = []
        for r in eligible:
            need_gpu = q.gpus - free
            need_quota = used_t + q.gpus - quotas[q.tenant]
            if need_gpu <= 0 and need_quota <= 0:
                break
            helps = (need_gpu > 0) or (need_quota > 0 and r.tenant == q.tenant)
            if not helps:
                continue
            victims.append(r)
            free += r.gpus
            if r.tenant == q.tenant:
                used_t -= r.gpus
        if victims and free >= q.gpus and used_t + q.gpus <= quotas[q.tenant]:
            return victims
        return None

    def _dispatch_preempt(t: float) -> None:
        """PREEMPT: backfill + priority preemption loop.

        Repeat until stable: (1) backfill-dispatch all queued jobs that fit,
        (2) if some blocked queued job can be enabled by preempting eligible
        running jobs (priority gap >= 3), preempt its lowest-priority victims
        and go back to (1).  Victims preempted at this instant are not
        restarted in the same round; jobs that would be preempted after zero
        execution time are simply un-started (no work lost, no priority boost).
        Convergence: every real preemption raises a victim's priority by 1
        (cap 9) and only jobs at least 3 below a blocked job are eligible, so
        each job can be preempted at most 6 times over the whole run.
        """
        if not queue:
            return
        excluded: set = set()
        while True:
            _dispatch_backfill(t, skip=excluded)
            acted = False
            for entry in queue:
                q = entry[1]
                if q.idx in excluded or _fits(q):
                    continue
                victims = _plan_victims(q)
                if victims is None:
                    continue
                for r in victims:
                    excluded.add(r.job.idx)
                    if r.start >= t - 1e-12:
                        _unstart(r.job.idx, t)
                    else:
                        _preempt(r.job.idx, t)
                acted = True
                break
            if not acted:
                break

    def _dispatch(t: float) -> None:
        if policy in ('FIFO', 'PRIORITY'):
            _dispatch_hol(t)
        elif policy == 'PRIORITY+BACKFILL':
            _dispatch_backfill(t)
        elif policy == 'EASY_BACKFILL':
            _dispatch_easy(t)
        else:  # PREEMPT
            _dispatch_preempt(t)

    # ---- event loop ----------------------------------------------------
    next_arr = 0
    while next_arr < n_jobs or queue or running:
        t_arr = clones[next_arr].submit_time if next_arr < n_jobs else math.inf
        # drop stale completion events at the top of the heap
        while completion_heap:
            e_end, e_run, e_idx = completion_heap[0]
            r = running.get(e_idx)
            if r is None or r.run_id != e_run:
                heapq.heappop(completion_heap)
                continue
            break
        t_cmp = completion_heap[0][0] if completion_heap else math.inf
        t_next = t_arr if t_arr <= t_cmp else t_cmp
        if t_next == math.inf:
            raise RuntimeError('no runnable event: scheduler deadlock')
        now = t_next

        # 1) arrivals at this instant
        while next_arr < n_jobs and clones[next_arr].submit_time <= now:
            _enqueue(clones[next_arr])
            next_arr += 1

        # 2) completions at this instant
        while completion_heap:
            e_end, e_run, e_idx = completion_heap[0]
            r = running.get(e_idx)
            if r is None or r.run_id != e_run:
                heapq.heappop(completion_heap)
                continue
            if e_end > now:
                break
            heapq.heappop(completion_heap)
            _finish(e_idx, now)

        # 3) (re-)dispatch
        _dispatch(now)
        if not running and queue:
            raise RuntimeError('queue non-empty but nothing is running')

    # ---- metrics -------------------------------------------------------
    waits = [j.first_start - j.submit_time for j in finished
             if j.first_start is not None]
    turnarounds = [j.finish_time - j.submit_time for j in finished
                   if j.finish_time is not None]
    makespan = max((j.finish_time for j in finished
                    if j.finish_time is not None), default=0.0)
    total_required = sum(j.duration_required for j in clones)

    by_prio: Dict[int, List[float]] = {1: [], 5: [], 9: []}
    for j in finished:
        if j.first_start is not None:
            by_prio[j.init_priority].append(j.first_start - j.submit_time)

    # consistency check: busy GPU-seconds == required GPU work + lost GPU work
    if __debug__ and n_jobs:
        expected_busy = sum(j.gpus * j.duration_required for j in clones) + wasted_gpu_seconds
        if abs(busy_gpu_seconds - expected_busy) > 1e-6 * max(1.0, expected_busy):
            raise AssertionError(
                f'busy GPU-seconds mismatch: {busy_gpu_seconds} != {expected_busy}')

    metrics: Dict[str, Any] = {
        'policy': policy,
        'n_jobs': n_jobs,
        'completed': len(finished),
        'mean_wait': _mean(waits) if waits else 0.0,
        'p95_wait': percentile(waits, 0.95),
        'max_wait': max(waits) if waits else 0.0,
        'mean_turnaround': _mean(turnarounds) if turnarounds else 0.0,
        'gpu_util': (busy_gpu_seconds / (n_gpus * makespan)) if makespan > 0 else 0.0,
        'preemptions': preemptions,
        'preempted_jobs': sum(1 for j in clones if j.preempt_count > 0),
        'wasted_ratio': (wasted_job_seconds / total_required) if total_required > 0 else 0.0,
        'makespan': makespan,
        'busy_gpu_seconds': busy_gpu_seconds,
        'wasted_job_seconds': wasted_job_seconds,
        'mean_wait_high': _mean(by_prio[9]),
        'mean_wait_medium': _mean(by_prio[5]),
        'mean_wait_low': _mean(by_prio[1]),
    }
    return metrics, timeline


# --------------------------------------------------------------------------
# Self-test / invariant checks (``python simulator.py``)
# --------------------------------------------------------------------------
def _self_test() -> None:
    import statistics
    import time as _time

    t0 = _time.perf_counter()
    jobs = generate_workload(seed=1, lam=0.20, n_jobs=400)
    assert len(jobs) == 400
    assert all(jobs[i].submit_time <= jobs[i + 1].submit_time for i in range(len(jobs) - 1))
    durs = [j.duration_required for j in jobs]
    print(f'workload: n={len(jobs)} dur_mean={statistics.mean(durs):.2f}s '
          f'dur_min={min(durs):.2f}s dur_max={max(durs):.2f}s '
          f'P(gpus=2)={sum(j.gpus == 2 for j in jobs) / len(jobs):.2f} '
          f'prio_counts={{1: {sum(j.priority == 1 for j in jobs)}, '
          f'5: {sum(j.priority == 5 for j in jobs)}, '
          f'9: {sum(j.priority == 9 for j in jobs)}}}')

    for policy in POLICIES:
        m1, tl1 = simulate(policy, jobs, record_timeline=True)
        m2, _ = simulate(policy, jobs)
        assert m1 == m2, f'non-deterministic metrics for {policy}'
        assert m1['completed'] == len(jobs), policy
        assert 0.0 <= m1['gpu_util'] <= 1.0 + 1e-9, (policy, m1['gpu_util'])
        if policy != 'PREEMPT':
            assert m1['preemptions'] == 0 and m1['wasted_ratio'] == 0.0, policy
        else:
            assert m1['preemptions'] > 0, 'PREEMPT should preempt under load'
        if tl1 is not None:
            # effective executed time per job (segment lengths minus lost time)
            # must equal the job's required duration exactly
            eff: Dict[int, float] = {}
            for s in tl1:
                assert s['end'] >= s['start']
                eff[s['job']] = (eff.get(s['job'], 0.0)
                                 + (s['end'] - s['start']) - s.get('lost', 0.0))
            for j in jobs:
                assert abs(eff[j.idx] - j.duration_required) < 1e-6, (policy, j.idx)
        print(f'{policy:18s} wait={m1["mean_wait"]:8.2f} p95={m1["p95_wait"]:8.2f} '
              f'turn={m1["mean_turnaround"]:8.2f} util={m1["gpu_util"]:.3f} '
              f'preempt={m1["preemptions"]:3d} wasted={m1["wasted_ratio"]:.4f} '
              f'makespan={m1["makespan"]:.1f}')

    # input workload must not be mutated by simulate
    assert all(j.first_start is None and j.finish_time is None
               and j.priority == j.init_priority
               and j.remaining_work == j.duration_required for j in jobs)

    # checkpoint loss bound: every preemption loses < 15 s per job
    m, tl = simulate('PREEMPT', jobs, record_timeline=True)
    lost = [s.get('lost', 0.0) for s in tl if s['outcome'] == 'preempted']
    assert all(0.0 <= x < CHECKPOINT_INTERVAL for x in lost), max(lost)
    assert len(lost) == m['preemptions']
    print(f'checkpoint losses: n={len(lost)} max={max(lost) if lost else 0:.2f}s '
          f'mean={statistics.mean(lost) if lost else 0:.2f}s')
    print(f'self-test OK in {(_time.perf_counter() - t0) * 1000:.0f} ms')


if __name__ == '__main__':
    _self_test()
