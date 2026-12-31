# -*- coding: utf-8 -*-
"""Worker 检查点上传异常回归：服务端返回 HTTP 500 时，Worker 不得记录「已上传」。

用法: python tools/test_worker_ckpt_fail.py
"""
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "worker"))
import agent  # noqa: E402


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"detail": "simulated failure"}')

    def log_message(self, *a):
        pass


def main():
    srv = HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    tmp = tempfile.mkdtemp(prefix="ckptfail_")
    ck = os.path.join(tmp, "checkpoint-7")
    os.makedirs(os.path.join(ck, "adapter"))
    with open(os.path.join(ck, "adapter", "state.pt"), "wb") as f:
        f.write(b"x" * 2048)
    with open(os.path.join(ck, "state.json"), "w") as f:
        f.write("{}")

    class Args:
        pass

    a = Args()
    a.server = f"http://127.0.0.1:{port}"
    a.name = "ckpt-fail-test"
    a.secret = "s"
    a.gpu_ids = "GPU-0"
    a.work_dir = os.path.join(tmp, "work")
    a.model_dir = tmp
    a.trainer = os.path.join(ROOT, "worker", "trainer", "train.py")
    a.cuda_visible = None

    w = agent.Worker(a)
    ret = w._upload_checkpoint("j-test", ck, 7)   # 内部重试 3 次，均收到 HTTP 500
    logs = list(w._logs_buf)
    srv.shutdown()

    claims_ok = any("上传失败" in l for l in logs)
    claims_success = any("已上传对象存储" in l for l in logs)
    print("logs:", logs)
    ok = claims_ok and not claims_success and (ret is False)
    print("PASS" if ok else "FAIL", "| noted failure:", claims_ok, "| wrongly claimed success:", claims_success)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
