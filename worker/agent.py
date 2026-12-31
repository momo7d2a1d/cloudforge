#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""云炼 CloudForge Worker Agent —— 计算节点上的执行代理

生命周期：
  注册(register) → 心跳循环(heartbeat)：领取 SCHEDULED 任务 / 接收抢占·取消中断
  → 任务执行：拉取最新检查点（断点续训）→ 下载数据集 → 拉起 trainer 子进程
  → 流式上报 metrics / logs → 检测到新检查点即压缩上传对象存储
  → 结束上报（succeeded / preempted / canceled / failed）
"""
import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import zipfile

import requests

BEIJING_TZ_FMT = "%H:%M:%S"


def ts() -> str:
    return time.strftime(BEIJING_TZ_FMT)


class Worker:
    def __init__(self, args):
        self.server = args.server.rstrip("/")
        self.name = args.name
        self.secret = args.secret
        self.gpu_ids = [g.strip() for g in args.gpu_ids.split(",") if g.strip()]
        self.work_dir = os.path.abspath(args.work_dir)
        self.model_dir = os.path.abspath(args.model_dir)
        self.trainer = os.path.abspath(args.trainer)
        self.cuda_visible = args.cuda_visible
        self.sess = requests.Session()
        self.hdr = {"X-Worker-Secret": self.secret}
        self.wid = self.name
        self.heartbeat_interval = 2.0
        self.stop_event = threading.Event()
        self.current_job_id = None
        self._interrupt_actions = {}   # job_id -> "preempt" | "cancel" | "abort"
        self._buf_lock = threading.Lock()
        self._metrics_buf = []
        self._logs_buf = []
        os.makedirs(os.path.join(self.work_dir, "flags"), exist_ok=True)
        os.makedirs(os.path.join(self.work_dir, "jobs"), exist_ok=True)

    # ------------------------------------------------------------------ utils
    def log(self, msg: str):
        print(f"[{ts()}] [worker:{self.name}] {msg}", flush=True)

    def flag_path(self, job_id: str) -> str:
        return os.path.join(self.work_dir, "flags", f"{job_id}.flag")

    def _touch_flag(self, job_id: str):
        try:
            with open(self.flag_path(job_id), "w") as f:
                f.write(str(time.time()))
        except Exception as e:
            self.log(f"touch flag failed: {e!r}")

    # --------------------------------------------------------------- register
    def register(self):
        hostname = socket.gethostname()
        while not self.stop_event.is_set():
            try:
                r = self.sess.post(f"{self.server}/api/workers/register",
                                   json={"name": self.name, "hostname": hostname, "gpu_ids": self.gpu_ids},
                                   headers=self.hdr, timeout=10)
                if r.status_code == 200:
                    data = r.json()
                    self.heartbeat_interval = min(2.0, max(0.5, data.get("heartbeat_timeout", 20) / 4.0))
                    self.log(f"注册成功 worker_id={data.get('worker_id')} gpu_ids={self.gpu_ids} "
                             f"server={self.server} hb_interval={self.heartbeat_interval:.1f}s")
                    return
                self.log(f"注册失败 HTTP {r.status_code}: {r.text[:200]}")
            except Exception as e:
                self.log(f"注册异常（3s 后重试）: {e!r}")
            time.sleep(3)

    # -------------------------------------------------------------- heartbeat
    def heartbeat_loop(self):
        while not self.stop_event.is_set():
            try:
                r = self.sess.post(f"{self.server}/api/workers/{self.wid}/heartbeat",
                                   json={"job_id": self.current_job_id}, headers=self.hdr, timeout=10)
                if r.status_code == 200:
                    data = r.json()
                    for it in data.get("interrupts", []):
                        jid, action = it.get("job_id"), it.get("action")
                        if jid:
                            self._interrupt_actions[jid] = action
                            self._touch_flag(jid)
                            self.log(f"收到中断信号 action={action} job={jid} → 已写入中断标志")
                    if self.current_job_id is None and data.get("assigned"):
                        payload = data["assigned"][0]
                        self.current_job_id = payload["id"]
                        self.log(f"领取任务 {payload['id']}「{payload['name']}」")
                        t = threading.Thread(target=self._run_job, args=(payload,), daemon=True)
                        t.start()
            except Exception as e:
                self.log(f"心跳异常: {e!r}")
            time.sleep(self.heartbeat_interval)

    # ----------------------------------------------------------------- buffer
    def _buf_log(self, line: str):
        with self._buf_lock:
            self._logs_buf.append(line[:800])

    def _buf_metric(self, m: dict):
        with self._buf_lock:
            self._metrics_buf.append(m)

    def _flush_loop(self, job_id: str, stop_evt: threading.Event):
        while not stop_evt.wait(1.5) and not self.stop_event.is_set():
            self._flush_once(job_id)

    def _flush_once(self, job_id: str):
        with self._buf_lock:
            metrics = self._metrics_buf[:]
            self._metrics_buf.clear()
            logs = self._logs_buf[:]
            self._logs_buf.clear()
        if not metrics and not logs:
            return
        try:
            r = self.sess.post(f"{self.server}/api/workers/{self.wid}/progress",
                               json={"job_id": job_id, "metrics": metrics, "logs": logs},
                               headers=self.hdr, timeout=30)
            if r.status_code != 200 or (r.headers.get("content-type", "").startswith("application/json")
                                        and r.json().get("ok") is False):
                self.log(f"上报被拒绝 job={job_id}: HTTP {r.status_code} {r.text[:150]}")
        except Exception as e:
            self.log(f"上报进度失败: {e!r}")

    # ---------------------------------------------------------- checkpoint zip
    def _upload_checkpoint(self, job_id: str, ckpt_dir: str, step: int) -> bool:
        """打包上传检查点：最多重试 3 次，仅在服务端确认（HTTP 200 且 ok）后才记录成功。

        返回值：True = 该检查点已成功持久化到对象存储；False = 未获确认（不得当作已保存）。
        """
        zpath = ckpt_dir.rstrip("\\/") + ".zip"
        top = os.path.basename(os.path.normpath(ckpt_dir))
        ok = False
        try:
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
                for root, _dirs, files in os.walk(ckpt_dir):
                    for fn in files:
                        fp = os.path.join(root, fn)
                        z.write(fp, os.path.join(top, os.path.relpath(fp, ckpt_dir)))
            size_mb = os.path.getsize(zpath) / 1048576.0
            last_err = ""
            for attempt in range(3):
                try:
                    with open(zpath, "rb") as f:
                        r = self.sess.post(f"{self.server}/api/workers/{self.wid}/checkpoint",
                                           params={"job_id": job_id, "step": step}, data=f, headers=self.hdr, timeout=300)
                    if r.status_code == 200 and r.json().get("ok"):
                        ok = True
                        break
                    last_err = f"HTTP {r.status_code} {r.text[:120]}"
                except Exception as e:
                    last_err = repr(e)
                self.log(f"检查点上传未确认 step={step}（第 {attempt + 1}/3 次）：{last_err}")
                time.sleep(1.5)
            if ok:
                self.log(f"检查点上传已确认 step={step} HTTP 200 ({size_mb:.1f} MB)")
                self._buf_log(f"[worker] 检查点 checkpoint-{step} 已上传对象存储（{size_mb:.1f} MB）")
                self._trim_local_checkpoints(ckpt_dir)
            else:
                self.log(f"检查点上传失败 step={step}（重试 3 次未获服务端确认）：{last_err}")
                self._buf_log(f"[worker] 检查点 checkpoint-{step} 上传失败（重试 3 次未获服务端确认）：{last_err}")
            return ok
        except Exception as e:
            self.log(f"检查点上传失败: {e!r}")
            self._buf_log(f"[worker] 检查点上传失败: {e!r}")
            return False
        finally:
            try:
                if os.path.exists(zpath):
                    os.remove(zpath)
            except Exception:
                pass

    def _trim_local_checkpoints(self, keep_dir: str):
        try:
            root = os.path.dirname(os.path.normpath(keep_dir))
            dirs = [d for d in os.listdir(root) if d.startswith("checkpoint-")]
            dirs.sort(key=lambda d: int(d.split("-")[1]))
            for d in dirs[:-2]:
                shutil.rmtree(os.path.join(root, d), ignore_errors=True)
        except Exception:
            pass

    # ---------------------------------------------------------------- run job
    def _run_job(self, payload: dict):
        job_id = payload["id"]
        started_ok = False
        pending_uploads = []
        last_step = 0
        ok_steps = []          # 成功持久化到对象存储的检查点步号（供抢占/失败上报如实引用）
        stop_flush = threading.Event()
        flusher = None
        try:
            jdir = os.path.join(self.work_dir, "jobs", job_id)
            if os.path.isdir(jdir):
                shutil.rmtree(jdir, ignore_errors=True)
            os.makedirs(jdir, exist_ok=True)
            flag = self.flag_path(job_id)
            if os.path.exists(flag) and not self._interrupt_actions.get(job_id):
                os.remove(flag)

            # 1) 拉取最新检查点（断点续训）：404 = 无历史检查点（全新训练）；
            #    网络/服务异常重试 3 次；仍失败且任务此前已有进度时中止本次执行，
            #    避免静默从头重算（重复计费）
            resume_dir = ""
            prev_step = int(payload.get("current_step") or 0)
            fetch_err = ""
            for attempt in range(3):
                try:
                    r = self.sess.get(f"{self.server}/api/workers/{self.wid}/jobs/{job_id}/checkpoint_latest",
                                      headers=self.hdr, timeout=60)
                    if r.status_code == 404:
                        break
                    r.raise_for_status()
                    if r.content:
                        zpath = os.path.join(jdir, "resume.zip")
                        with open(zpath, "wb") as f:
                            f.write(r.content)
                        ck = os.path.join(jdir, "resume_ckpt")
                        os.makedirs(ck, exist_ok=True)
                        with zipfile.ZipFile(zpath) as z:
                            z.extractall(ck)
                        for root, _dirs, files in os.walk(ck):
                            if "state.json" in files:
                                resume_dir = root
                                break
                        if resume_dir:
                            self.log(f"检测到历史检查点，将断点续训：{resume_dir}")
                        else:
                            fetch_err = "checkpoint zip 中未找到 state.json"
                    break
                except Exception as e:
                    fetch_err = repr(e)
                    self.log(f"拉取检查点失败（第 {attempt + 1}/3 次）: {e!r}")
                    time.sleep(2)
            if prev_step > 0 and not resume_dir:
                msg = (f"无法拉取历史检查点（此前进度 {prev_step} 步）：{fetch_err[:200]}；"
                       f"中止本次执行以避免从头重算")
                self.log(msg)
                self.sess.post(f"{self.server}/api/workers/{self.wid}/stop", json={
                    "job_id": job_id, "outcome": "failed", "step": prev_step, "message": msg},
                    headers=self.hdr, timeout=30)
                return

            # 2) 下载数据集
            ds_path = os.path.join(jdir, "dataset.jsonl")
            r = self.sess.get(f"{self.server}/api/datasets/{payload['dataset_id']}/download",
                              headers=self.hdr, timeout=120)
            r.raise_for_status()
            with open(ds_path, "wb") as f:
                f.write(r.content)

            # 3) 写出训练配置
            cfg_path = os.path.join(jdir, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(payload["config"], f, ensure_ascii=False)

            out_dir = os.path.join(jdir, "out")
            os.makedirs(out_dir, exist_ok=True)
            base_model_path = os.path.join(self.model_dir, payload["base_model"])
            cmd = [sys.executable, self.trainer, "--base-model", base_model_path, "--dataset", ds_path,
                   "--config", cfg_path, "--out-dir", out_dir, "--preempt-flag", flag,
                   "--resume", resume_dir, "--job-id", job_id]

            # 4) 上报 started
            r = self.sess.post(f"{self.server}/api/workers/{self.wid}/started",
                               json={"job_id": job_id}, headers=self.hdr, timeout=10)
            if r.status_code != 200 or not r.json().get("ok"):
                self.log(f"started 上报失败，放弃该任务：{r.status_code} {r.text[:200]}")
                return
            started_ok = True

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            if self.cuda_visible is not None:
                env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible

            self.log(f"启动训练子进程: {self.trainer} (base={base_model_path}, resume={bool(resume_dir)})")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace", env=env, bufsize=1)
            flusher = threading.Thread(target=self._flush_loop, args=(job_id, stop_flush), daemon=True)
            flusher.start()

            for line in proc.stdout:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                if line.startswith("[METRIC] "):
                    try:
                        m = json.loads(line[9:])
                        m["ts"] = time.time()
                        last_step = max(last_step, int(m.get("step", 0)))
                        self._buf_metric(m)
                    except Exception:
                        self._buf_log(line)
                elif line.startswith("[CHECKPOINT] "):
                    try:
                        info = json.loads(line[13:])
                        step = int(info["step"])
                        last_step = max(last_step, step)
                        def _do_upload(_step=step, _path=info["path"]):
                            if self._upload_checkpoint(job_id, _path, _step):
                                ok_steps.append(_step)
                        t = threading.Thread(target=_do_upload, daemon=True)
                        t.start()
                        pending_uploads.append(t)
                    except Exception:
                        self._buf_log(line)
                else:
                    self._buf_log(line)
            code = proc.wait()
            stop_flush.set()
            if flusher is not None:
                flusher.join(timeout=5)
            self._flush_once(job_id)

            # 等待所有检查点上传完成（保证抢占/续训时对象存储里是最新的）
            for t in pending_uploads:
                t.join(timeout=180)

            if code == 0:
                result, samples = {}, []
                try:
                    with open(os.path.join(out_dir, "result.json"), encoding="utf-8") as f:
                        result = json.load(f)
                    with open(os.path.join(out_dir, "samples.json"), encoding="utf-8") as f:
                        samples = json.load(f)
                except Exception as e:
                    self.log(f"读取 result 失败: {e!r}")
                # 打包产物（adapter + result + samples）
                zpath = os.path.join(jdir, "artifact.zip")
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
                    for fn in ("adapter", "result.json", "samples.json"):
                        fp = os.path.join(out_dir, fn)
                        if os.path.isdir(fp):
                            for root, _dirs, files in os.walk(fp):
                                for f2 in files:
                                    f3 = os.path.join(root, f2)
                                    z.write(f3, os.path.join(fn, os.path.relpath(f3, fp)))
                        elif os.path.isfile(fp):
                            z.write(fp, fn)
                art_ok = False
                for attempt in range(3):
                    try:
                        with open(zpath, "rb") as f:
                            r = self.sess.post(f"{self.server}/api/workers/{self.wid}/artifact",
                                               params={"job_id": job_id,
                                                       "final_loss": result.get("final_loss"),
                                                       "tokens_per_sec": result.get("avg_tokens_per_sec")},
                                               data=f, headers=self.hdr, timeout=300)
                        if r.status_code == 200 and r.json().get("ok"):
                            art_ok = True
                            break
                        self.log(f"产物上传未获确认（第 {attempt + 1}/3 次）：HTTP {r.status_code} {r.text[:120]}")
                    except Exception as e:
                        self.log(f"产物上传异常（第 {attempt + 1}/3 次）: {e!r}")
                    time.sleep(2)
                if not art_ok:
                    self.sess.post(f"{self.server}/api/workers/{self.wid}/stop", json={
                        "job_id": job_id, "outcome": "failed", "step": int(result.get("steps", last_step)),
                        "message": "训练完成但产物上传未获服务端确认（重试 3 次失败），标记失败以便重跑",
                    }, headers=self.hdr, timeout=30)
                    self.log(f"任务 {job_id} 产物上传失败，已上报 failed")
                    return
                self.log(f"产物上传已确认 HTTP 200 ({os.path.getsize(zpath) / 1048576.0:.1f} MB)")
                self.sess.post(f"{self.server}/api/workers/{self.wid}/stop", json={
                    "job_id": job_id, "outcome": "succeeded",
                    "step": int(result.get("steps", last_step)),
                    "message": "", "final_loss": result.get("final_loss"),
                    "tokens_per_sec": result.get("avg_tokens_per_sec"), "samples": samples,
                }, headers=self.hdr, timeout=30)
                self.log(f"任务 {job_id} 训练完成（{result.get('steps')} 步，final_loss={result.get('final_loss')}）")
            elif code == 42:
                action = self._interrupt_actions.get(job_id, "preempt")
                latest_ok = max(ok_steps) if ok_steps else 0
                if action == "cancel":
                    outcome = "canceled"
                    msg = f"中断信号 cancel：已在第 {last_step} 步优雅退出"
                else:
                    outcome = "preempted"
                    if latest_ok:
                        extra = "" if latest_ok >= last_step else \
                            f"（最新一次检查点上传未确认，续训将从第 {latest_ok} 步的检查点恢复）"
                        msg = (f"中断信号 preempt：已保存第 {last_step} 步检查点并优雅退出；"
                               f"对象存储中最近成功持久化的检查点为第 {latest_ok} 步{extra}")
                    else:
                        msg = "中断信号 preempt：没有成功持久化的检查点，任务将从头开始训练"
                self.sess.post(f"{self.server}/api/workers/{self.wid}/stop", json={
                    "job_id": job_id, "outcome": outcome, "step": last_step, "message": msg,
                }, headers=self.hdr, timeout=30)
                self.log(f"任务 {job_id} 响应中断 {action}（last_step={last_step}，成功持久化检查点={latest_ok or '无'}）")
            else:
                with self._buf_lock:
                    tail = "\n".join(self._logs_buf[-6:])
                self.sess.post(f"{self.server}/api/workers/{self.wid}/stop", json={
                    "job_id": job_id, "outcome": "failed", "step": last_step,
                    "message": f"训练子进程异常退出 code={code}: {tail[-400:]}",
                }, headers=self.hdr, timeout=30)
                self.log(f"任务 {job_id} 训练失败 code={code}")
        except Exception as e:
            self.log(f"任务 {job_id} 执行异常: {e!r}")
            if started_ok:
                try:
                    self.sess.post(f"{self.server}/api/workers/{self.wid}/stop", json={
                        "job_id": job_id, "outcome": "failed", "step": last_step,
                        "message": f"worker 执行异常: {e!r}"[:1000],
                    }, headers=self.hdr, timeout=30)
                except Exception:
                    pass
        finally:
            stop_flush.set()
            try:
                fp = self.flag_path(job_id)
                if os.path.exists(fp):
                    os.remove(fp)
            except Exception:
                pass
            self._interrupt_actions.pop(job_id, None)
            self.current_job_id = None


def main():
    ap = argparse.ArgumentParser(description="云炼 CloudForge Worker Agent")
    ap.add_argument("--server", default=os.environ.get("CF_SERVER", "http://127.0.0.1:8000"))
    ap.add_argument("--name", default=os.environ.get("CF_WORKER_NAME", socket.gethostname()))
    ap.add_argument("--secret", default=os.environ.get("CF_WORKER_SECRET", "cloudforge-worker"))
    ap.add_argument("--gpu-ids", default=os.environ.get("CF_GPU_IDS", "GPU-0"))
    ap.add_argument("--work-dir", default=os.environ.get("CF_WORK_DIR", "./worker_work"))
    ap.add_argument("--model-dir", default=os.environ.get("CF_MODEL_DIR", "./models"))
    ap.add_argument("--trainer", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "trainer", "train.py"))
    ap.add_argument("--cuda-visible", default=os.environ.get("CF_CUDA_VISIBLE_DEVICES"))
    args = ap.parse_args()

    w = Worker(args)
    signal.signal(signal.SIGINT, lambda *_: (w.stop_event.set(), sys.exit(0)))
    signal.signal(signal.SIGTERM, lambda *_: (w.stop_event.set(), sys.exit(0)))
    w.register()
    w.heartbeat_loop()


if __name__ == "__main__":
    main()
