/* 云炼 CloudForge —— 控制台单页应用 */
"use strict";

const state = {
  token: localStorage.getItem("cf_token") || null,
  user: null,
  routeName: "",
  onTick: null,
  busy: false,
  jd: null,
  authMode: "login",
};

const $ = (sel, el) => (el || document).querySelector(sel);
const $$ = (sel, el) => Array.from((el || document).querySelectorAll(sel));

/* ------------------------------ 基础工具 ------------------------------ */
function esc(s) {
  return String(s === null || s === undefined ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}
function fmtTime(ts) {
  if (!ts) return "—";
  const d = new Date(ts * 1000);
  const p = (n) => String(n).padStart(2, "0");
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}
function fmtClock(ts) {
  const d = new Date(ts * 1000);
  const p = (n) => String(n).padStart(2, "0");
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}
function fmtDur(sec) {
  if (sec === null || sec === undefined) return "—";
  if (sec < 60) return sec.toFixed(1) + "s";
  const m = Math.floor(sec / 60), s = Math.round(sec % 60);
  return `${m}m${String(s).padStart(2, "0")}s`;
}
function fmtBytes(n) {
  if (!n && n !== 0) return "—";
  if (n < 1024) return n + " B";
  if (n < 1048576) return (n / 1024).toFixed(1) + " KB";
  return (n / 1048576).toFixed(1) + " MB";
}
function fmtInt(n) { return (n === null || n === undefined) ? "—" : Number(n).toLocaleString("en-US"); }

const STATUS_LABEL = { QUEUED: "排队中", SCHEDULED: "已调度", RUNNING: "训练中", SUCCEEDED: "已完成", FAILED: "失败", CANCELED: "已取消" };
function statusBadge(st) {
  return `<span class="badge ${esc(st)}"><span class="dot"></span>${STATUS_LABEL[st] || esc(st)}</span>`;
}
function prioTag(p) {
  const cls = p >= 7 ? "high" : (p >= 4 ? "normal" : "low");
  const label = p >= 7 ? "高" : (p >= 4 ? "普通" : "低");
  return `<span class="prio ${cls}">${label} · ${p}</span>`;
}
function isActive(st) { return st === "QUEUED" || st === "SCHEDULED" || st === "RUNNING"; }

function toast(msg, type) {
  const div = document.createElement("div");
  div.className = "toast " + (type || "ok");
  div.textContent = msg;
  $("#toast-container").appendChild(div);
  setTimeout(() => div.remove(), 3600);
}

async function api(path, opts) {
  opts = opts || {};
  const headers = {};
  if (state.token) headers["Authorization"] = "Bearer " + state.token;
  let body;
  if (opts.form) body = opts.form;
  else if (opts.body !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(opts.body); }
  const res = await fetch(path, { method: opts.method || "GET", headers, body });
  if (res.status === 401 && path !== "/api/auth/login") { logout(); throw new Error("登录已失效"); }
  const ct = res.headers.get("content-type") || "";
  const data = ct.includes("json") ? await res.json() : await res.text();
  if (!res.ok) {
    let msg = "HTTP " + res.status;
    if (data && data.detail) msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    throw new Error(msg);
  }
  return data;
}

async function downloadBlob(path, filename) {
  const res = await fetch(path, { headers: { Authorization: "Bearer " + state.token } });
  if (!res.ok) throw new Error("下载失败 HTTP " + res.status);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

function updateUserChip(me) {
  if (!me) return;
  state.user = me;
  $("#chip-name").textContent = me.display_name;
  $("#chip-balance").textContent = "¥" + Number(me.balance).toFixed(2);
}

/* ------------------------------ 登录 / 注册 ------------------------------ */
function showLogin() {
  $("#login-view").classList.remove("hidden");
  $("#app-shell").classList.add("hidden");
  $("#main").innerHTML = "";
  state.onTick = null;
}
function showApp() {
  $("#login-view").classList.add("hidden");
  $("#app-shell").classList.remove("hidden");
}
function setAuthMode(mode) {
  state.authMode = mode;
  $("#tab-login").classList.toggle("active", mode === "login");
  $("#tab-register").classList.toggle("active", mode === "register");
  $("#lf-name-field").classList.toggle("hidden", mode === "login");
  $("#lf-submit").textContent = mode === "login" ? "登 录" : "注册并登录";
  $("#lf-error").classList.add("hidden");
}
async function doAuth(ev) {
  ev.preventDefault();
  const username = $("#lf-username").value.trim();
  const password = $("#lf-password").value;
  const display = $("#lf-display").value.trim();
  const errEl = $("#lf-error");
  errEl.classList.add("hidden");
  try {
    const out = state.authMode === "login"
      ? await api("/api/auth/login", { method: "POST", body: { username, password } })
      : await api("/api/auth/register", { method: "POST", body: { username, password, display_name: display } });
    state.token = out.token;
    localStorage.setItem("cf_token", out.token);
    updateUserChip(out.user);
    showApp();
    if (!location.hash) location.hash = "#/dashboard";
    route();
  } catch (e) {
    errEl.textContent = e.message;
    errEl.classList.remove("hidden");
  }
}
function logout() {
  state.token = null;
  state.user = null;
  localStorage.removeItem("cf_token");
  showLogin();
  setAuthMode("login");
}

/* ------------------------------ 路由 ------------------------------ */
function route() {
  if (!state.token) { showLogin(); return; }
  const seg = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const name = seg[0] || "dashboard";
  state.routeName = name;
  state.onTick = null;
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === name));
  const main = $("#main");
  const run = async () => {
    try {
      if (name === "dashboard") await renderDashboard();
      else if (name === "submit") await renderSubmit();
      else if (name === "jobs") await renderJobs();
      else if (name === "job") await renderJobDetail(seg[1]);
      else if (name === "data") await renderData();
      else if (name === "billing") await renderBilling();
      else if (name === "cluster") await renderCluster();
      else location.hash = "#/dashboard";
    } catch (e) {
      main.innerHTML = `<div class="card"><div class="empty">页面加载失败：${esc(e.message)}</div></div>`;
    }
  };
  run();
}

/* ------------------------------ 槽位渲染 ------------------------------ */
function slotsHtml(slots) {
  if (!slots.length) return `<div class="empty">暂无在线计算节点 — 在装有 Worker 的机器上运行
    <code style="background:#f1f5f9;border-radius:6px;padding:1px 6px">python worker/agent.py --name gpu-node-1 --gpu-ids GPU-0</code>
    后，节点与 GPU 槽位会自动注册到这里</div>`;
  return `<div class="slot-grid">${slots.map((s) => {
    if (!s.busy) {
      return `<div class="slot"><div class="slot-head"><span class="slot-name">${esc(s.gpu_id)}</span>
        <span class="slot-state idle">空闲</span></div>
        <div class="slot-job"><div class="slot-job-name muted">等待任务调度</div>
        <div class="slot-job-meta">节点 ${esc(s.worker_id)}</div></div></div>`;
    }
    const j = s.job;
    const pct = j.max_steps ? Math.min(100, Math.round((j.current_step / j.max_steps) * 100)) : 0;
    return `<div class="slot busy"><div class="slot-head"><span class="slot-name">${esc(s.gpu_id)}</span>
      ${statusBadge(j.status)}</div>
      <div class="slot-job"><div class="slot-job-name"><a href="#/job/${esc(j.id)}">${esc(j.name)}</a></div>
      <div class="slot-job-meta">${esc(j.owner)} · 第 ${j.current_step}/${j.max_steps} 步 · ${pct}%</div>
      <div class="progress thin"><i style="width:${pct}%"></i></div></div></div>`;
  }).join("")}</div>`;
}

function jobRowHtml(j, withActions) {
  const pct = j.max_steps ? Math.min(100, Math.round((j.current_step / j.max_steps) * 100)) : 0;
  const loss = j.final_loss != null ? Number(j.final_loss).toFixed(4) : (j.status === "RUNNING" ? "…" : "—");
  return `<tr class="clickable" data-href="#/job/${esc(j.id)}">
    <td><b>${esc(j.name)}</b><div class="mono muted">${esc(j.id)}</div></td>
    <td>${statusBadge(j.status)}</td>
    <td>${prioTag(j.priority)}</td>
    <td style="min-width:150px">第 ${j.current_step}/${j.max_steps} 步
      <div class="progress thin"><i style="width:${pct}%"></i></div></td>
    <td class="mono">${loss}</td>
    <td>${esc(j.owner)}</td>
    <td class="mono">${fmtTime(j.created_at)}</td>
    ${withActions ? `<td><button class="btn btn-ghost btn-sm" data-open="${esc(j.id)}">查看</button>
      ${isActive(j.status) ? `<button class="btn btn-danger btn-sm" data-cancel="${esc(j.id)}">取消</button>` : ""}</td>` : ""}
  </tr>`;
}
function bindJobTable(root) {
  $$("tr.clickable", root).forEach((tr) => tr.addEventListener("click", (ev) => {
    if (ev.target.closest("button")) return;
    location.hash = tr.dataset.href;
  }));
  $$("button[data-open]", root).forEach((b) => b.addEventListener("click", () => { location.hash = "#/job/" + b.dataset.open; }));
  $$("button[data-cancel]", root).forEach((b) => b.addEventListener("click", async (ev) => {
    ev.stopPropagation();
    try { await api(`/api/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }); toast("已提交取消请求"); state.onTick && state.onTick(); }
    catch (e) { toast(e.message, "err"); }
  }));
}

/* ------------------------------ 总览 ------------------------------ */
async function renderDashboard() {
  $("#main").innerHTML = `
    <div class="page-head">
      <div><h1 class="page-title">集群总览</h1><div class="page-sub">云炼 CloudForge 控制台 · 多租户 GPU 训练集群</div></div>
      <div class="row">
        <a class="btn btn-primary" href="#/submit">提交训练任务</a>
        <a class="btn btn-ghost" href="#/data">上传数据集</a>
      </div>
    </div>
    <div class="grid cols-5 mb12" id="dash-stats"></div>
    <div id="dash-guide"></div>
    <div class="grid cols-main-side">
      <div>
        <div class="card mb12">
          <div class="row" style="margin-bottom:10px">
            <div class="card-title" style="margin:0">GPU 槽位 <span class="muted">（实时）</span></div>
            <span class="spacer"></span>
            <div class="ring" id="dash-ring" title="已占用槽位 ÷ 总槽位（调度占用率，不代表 GPU 硬件计算负载）"><div class="ring-inner"><b id="dash-ring-num">0%</b><span>槽位占用率</span></div></div>
          </div>
          <div id="dash-slots"></div>
        </div>
        <div class="card"><div class="card-title">排队队列 <span class="muted">调度顺序 = 优先级降序 → 提交时间升序</span></div><div id="dash-queue"></div></div>
      </div>
      <div>
        <div class="card mb12"><div class="card-title">最近任务</div><div id="dash-jobs"></div></div>
        <div class="card"><div class="card-title">计费规则</div>
          <div class="kv"><span>计费单价</span><b>¥2.50 / GPU·小时</b></div>
          <div class="kv"><span>计费方式</span><b>按实际占用 GPU·秒</b></div>
          <div class="kv"><span>抢占策略</span><b>高优先级可抢占低 3 级任务</b></div>
          <div class="kv"><span>断点续训</span><b>检查点滚动存对象存储</b></div>
        </div>
      </div>
    </div>`;
  state.onTick = refreshDashboard;
  await refreshDashboard();
}
async function refreshDashboard() {
  const [c, jobs, me] = await Promise.all([api("/api/cluster"), api("/api/jobs?limit=6"), api("/api/me")]);
  updateUserChip(me);
  const t = c.totals;
  $("#dash-stats").innerHTML = `
    <div class="stat"><div class="stat-label">GPU 槽位</div><div class="stat-value stat-accent">${t.gpus_busy}<small> / ${t.gpus_total} 使用中</small></div></div>
    <div class="stat"><div class="stat-label">运行中任务</div><div class="stat-value">${t.running}</div></div>
    <div class="stat"><div class="stat-label">排队任务</div><div class="stat-value ${t.queue_len ? "stat-amber" : ""}">${t.queue_len}</div></div>
    <div class="stat"><div class="stat-label">已完成任务</div><div class="stat-value stat-green">${t.succeeded}</div></div>
    <div class="stat"><div class="stat-label">我的余额</div><div class="stat-value">¥${Number(me.balance).toFixed(2)}</div></div>`;
  $("#dash-slots").innerHTML = slotsHtml(c.slots);
  // 环形 GPU 槽位占用率（已占用槽位/总槽位）
  const pctG = t.gpus_total ? Math.round((t.gpus_busy / t.gpus_total) * 100) : 0;
  const ringEl = $("#dash-ring");
  if (ringEl) { ringEl.style.setProperty("--p", pctG); $("#dash-ring-num").textContent = pctG + "%"; }
  // 空状态引导 / 无节点提示
  const guideEl = $("#dash-guide");
  if (guideEl) {
    if (t.workers_online === 0 && jobs.length === 0) {
      guideEl.innerHTML = `<div class="guide">
        <div class="guide-title">还没有接入计算节点 —— 三步把平台跑起来</div>
        <div class="guide-sub">平台软件已在运行；接入一个 Worker 节点后，GPU 槽位、调度与训练即就绪。（也可以在「数据与模型」先查看已导入的数据集）</div>
        <div class="guide-steps">
          <div class="guide-step"><div class="num">1</div><b>上传或选择数据集</b>到「数据与模型」上传 JSONL（instruction / input / output）</div>
          <div class="guide-step"><div class="num">2</div><b>提交训练任务</b>选择基座模型、数据集与超参，任务进入调度队列</div>
          <div class="guide-step"><div class="num">3</div><b>启动 Worker 节点</b><code>python worker/agent.py --name gpu-node-1 --gpu-ids GPU-0 --model-dir D:/models/Qwen</code></div>
        </div></div>`;
    } else if (t.workers_online === 0) {
      guideEl.innerHTML = `<div class="warn-note">当前没有在线 Worker 节点：新提交的任务会停在「排队中」，启动 Worker 后自动调度。</div>`;
    } else {
      guideEl.innerHTML = "";
    }
  }
  $("#dash-queue").innerHTML = c.queue.length
    ? c.queue.map((j, i) => `<div class="queue-item"><span class="queue-idx">${i + 1}</span>
        <b><a href="#/job/${esc(j.id)}">${esc(j.name)}</a></b> ${prioTag(j.priority)}
        <span class="muted">${esc(j.owner)} · ${j.max_steps} 步</span><span class="spacer"></span>${statusBadge(j.status)}</div>`).join("")
    : `<div class="empty">队列为空 — 所有任务均已调度</div>`;
  $("#dash-jobs").innerHTML = jobs.length
    ? `<div class="table-wrap"><table class="tbl"><tbody>${jobs.map((j) => `<tr class="clickable" data-href="#/job/${esc(j.id)}">
        <td><b>${esc(j.name)}</b><div class="mono muted">${esc(j.owner)}</div></td>
        <td>${statusBadge(j.status)}</td><td class="mono">${j.current_step}/${j.max_steps}</td></tr>`).join("")}</tbody></table></div>`
    : `<div class="empty">还没有任务，去提交第一个训练任务吧</div>`;
  $$("#dash-jobs tr.clickable").forEach((tr) => tr.addEventListener("click", () => { location.hash = tr.dataset.href; }));
}

/* ------------------------------ 提交训练 ------------------------------ */
async function renderSubmit() {
  const [models, datasets, cluster] = await Promise.all([api("/api/models"), api("/api/datasets"), api("/api/cluster")]);
  const noWorkerNote = cluster.totals.workers_online === 0
    ? `<div class="warn-note">当前没有在线 Worker 节点：任务提交后会先停在「排队中」，等节点上线后自动调度（可用于演示排队状态）。</div>` : "";
  $("#main").innerHTML = `
    <div class="page-head"><div><h1 class="page-title">提交训练任务</h1>
      <div class="page-sub">只需提供「基座模型 + 数据集 + 超参」，调度、执行、容错、计费由平台完成</div></div></div>
    ${noWorkerNote}
    <div class="grid cols-main-side">
      <div class="card">
        <form id="job-form" autocomplete="off">
          <div class="form-grid" style="grid-template-columns:repeat(2,minmax(0,1fr))">
            <label class="field"><span>任务名称</span><input id="f-name" value="cloud-qa-lora-v1" maxlength="40"></label>
            <label class="field"><span>优先级（高优先级可抢占低 3 级以上任务）</span>
              <select id="f-priority"><option value="9">高（9 级）</option><option value="5" selected>普通（5 级）</option><option value="1">低（1 级）</option></select></label>
            <label class="field"><span>基座模型</span>
              <select id="f-model">${models.map((m) => `<option value="${esc(m.name)}">${esc(m.display)} · ${esc(m.params)} · ${esc(m.license)}</option>`).join("")}</select></label>
            <label class="field"><span>训练数据集 <a href="#/data" class="hint">（上传新数据集）</a></span>
              <select id="f-dataset">${datasets.length ? datasets.map((d) => `<option value="${esc(d.id)}">${esc(d.name)} · ${d.num_rows} 条</option>`).join("") : `<option value="">（暂无数据集，请先到「数据与模型」上传）</option>`}</select></label>
          </div>
          <div class="card-title mt14">LoRA 微调超参数</div>
          <div class="form-grid">
            <label class="field"><span>epochs</span><input id="f-epochs" value="4"></label>
            <label class="field"><span>学习率 lr</span><input id="f-lr" value="2e-4"></label>
            <label class="field"><span>LoRA rank r</span><input id="f-lora" value="8"></label>
            <label class="field"><span>序列长度 seq_len</span><input id="f-seq" value="256"></label>
            <label class="field"><span>batch_size</span><input id="f-bs" value="4"></label>
            <label class="field"><span>梯度累积 grad_accum</span><input id="f-ga" value="2"></label>
            <label class="field"><span>最大步数 max_steps <span class="hint">0=自动</span></span><input id="f-maxsteps" value="0"></label>
            <label class="field"><span>检查点间隔 save_every</span><input id="f-saveevery" value="20"></label>
          </div>
          <div class="est-box" id="est-box">—</div>
          <button class="btn btn-primary btn-block" id="btn-submit-job" type="submit">提交训练任务（进入调度队列）</button>
        </form>
      </div>
      <div>
        <div class="card mb12"><div class="card-title">提交须知</div>
          <div class="pill-note mb12">任务提交后进入队列：按 <b>优先级降序 → 提交时间升序</b> 调度；配额不足或资源不足时会被跳过（<b>回填</b>），不阻塞后续可执行的任务。</div>
          <div class="pill-note mb12">每个账号并发配额 <b>1 张 GPU</b>。高优先级（9 级）可<b>抢占</b>低优先级（1 级）运行中任务：被抢占任务保存检查点后重新排队，稍后<b>断点续训</b>。</div>
          <div class="pill-note">训练过程实时上报 loss / 吞吐；每 <code>save_every</code> 步上传检查点到对象存储；结束时产出 LoRA 适配器与「微调前后」生成对比。</div>
        </div>
        <div class="card"><div class="card-title">计费估算</div>
          <div class="kv"><span>单价</span><b>¥2.50 / GPU·小时</b></div>
          <div class="kv"><span>计费口径</span><b>实际占用 GPU 秒数</b></div>
          <div class="kv"><span>预估示例</span><b>100 步 ≈ 2~4 分钟 ≈ ¥0.1~0.2</b></div>
        </div>
      </div>
    </div>`;
  const est = () => {
    const ds = datasets.find((d) => d.id === $("#f-dataset").value);
    const rows = ds ? ds.num_rows : 0;
    const epochs = parseInt($("#f-epochs").value) || 0;
    const bs = parseInt($("#f-bs").value) || 1;
    const ga = parseInt($("#f-ga").value) || 1;
    const cap = parseInt($("#f-maxsteps").value) || 0;
    const auto = Math.max(1, Math.floor(rows / (bs * ga))) * epochs;
    const total = cap > 0 ? Math.min(cap, auto) : auto;
    $("#est-box").textContent = `预计总步数：${total} 步（数据集 ${rows} 条，每步 ${bs}×${ga}=${bs * ga} 样本，${epochs} epochs`
      + (cap > 0 ? `，上限 ${cap} 步` : "") + `）· 实际费用按 GPU·秒 结算`;
  };
  ["f-epochs", "f-bs", "f-ga", "f-maxsteps", "f-dataset"].forEach((id) => $("#" + id).addEventListener("input", est));
  $("#f-dataset").addEventListener("change", est);
  est();
  $("#job-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (!$("#f-dataset").value) { toast("请先上传数据集", "err"); return; }
    const btn = $("#btn-submit-job");
    btn.disabled = true;
    try {
      const job = await api("/api/jobs", { method: "POST", body: {
        name: $("#f-name").value.trim(),
        base_model: $("#f-model").value,
        dataset_id: $("#f-dataset").value,
        priority: parseInt($("#f-priority").value),
        config: {
          epochs: parseInt($("#f-epochs").value),
          lr: parseFloat($("#f-lr").value),
          lora_r: parseInt($("#f-lora").value),
          seq_len: parseInt($("#f-seq").value),
          batch_size: parseInt($("#f-bs").value),
          grad_accum: parseInt($("#f-ga").value),
          max_steps: parseInt($("#f-maxsteps").value),
          save_every: parseInt($("#f-saveevery").value),
        },
      }});
      toast(`任务 ${job.id} 已提交，状态：${STATUS_LABEL[job.status] || job.status}`);
      location.hash = "#/job/" + job.id;
    } catch (e) {
      toast(e.message, "err");
    } finally {
      btn.disabled = false;
    }
  });
}

/* ------------------------------ 任务中心 ------------------------------ */
async function renderJobs() {
  $("#main").innerHTML = `
    <div class="page-head"><div><h1 class="page-title">任务中心</h1>
      <div class="page-sub">所有租户的训练任务 · 点击行查看详情</div></div>
      <a class="btn btn-primary" href="#/submit">提交训练任务</a></div>
    <div class="card"><div class="table-wrap"><table class="tbl">
      <thead><tr><th>任务</th><th>状态</th><th>优先级</th><th>进度</th><th>Loss</th><th>所有者</th><th>创建时间</th><th>操作</th></tr></thead>
      <tbody id="jobs-tbody"></tbody></table></div></div>`;
  state.onTick = refreshJobs;
  await refreshJobs();
}
async function refreshJobs() {
  const jobs = await api("/api/jobs?limit=100");
  const tb = $("#jobs-tbody");
  if (!tb) return;
  tb.innerHTML = jobs.length ? jobs.map((j) => jobRowHtml(j, true)).join("")
    : `<tr><td colspan="8"><div class="empty">暂无任务</div></td></tr>`;
  bindJobTable(tb);
}

/* ------------------------------ 任务详情 ------------------------------ */
function drawLossChart(canvas, pts) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 600, h = canvas.clientHeight || 260;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 56, r: 20, t: 16, b: 30 };
  const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
  ctx.font = "11.5px ui-monospace, Consolas, monospace";
  if (!pts || !pts.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("等待训练指标上报…", w / 2, h / 2);
    return;
  }
  const steps = pts.map((p) => p.step);
  const losses = pts.map((p) => Number(p.loss));
  let minL = Math.min(...losses), maxL = Math.max(...losses);
  if (maxL - minL < 1e-6) { maxL += 0.05; minL -= 0.05; }
  const padY = (maxL - minL) * 0.08;
  minL -= padY; maxL += padY;
  const minS = Math.min(...steps), maxS = Math.max(...steps);
  const sx = (s) => pad.l + (maxS === minS ? 0.5 : (s - minS) / (maxS - minS)) * iw;
  const sy = (v) => pad.t + (1 - (v - minL) / (maxL - minL)) * ih;

  // 网格与 y 轴刻度
  ctx.strokeStyle = "#eef2f7"; ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const v = minL + ((maxL - minL) * i) / ticks;
    const y = sy(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(v.toFixed(2), pad.l - 8, y);
  }
  // x 轴刻度
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  const xt = Math.min(6, Math.max(2, maxS - minS + 1));
  for (let i = 0; i < xt; i++) {
    const s = minS + ((maxS - minS) * i) / (xt - 1);
    const x = sx(s);
    ctx.fillText("step " + Math.round(s), x, h - pad.b + 8);
  }
  // 面积
  const grad = ctx.createLinearGradient(0, pad.t, 0, h - pad.b);
  grad.addColorStop(0, "rgba(99,102,241,.22)");
  grad.addColorStop(1, "rgba(99,102,241,0)");
  ctx.beginPath();
  pts.forEach((p, i) => { const x = sx(p.step), y = sy(Number(p.loss)); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.lineTo(sx(steps[steps.length - 1]), h - pad.b);
  ctx.lineTo(sx(steps[0]), h - pad.b);
  ctx.closePath(); ctx.fillStyle = grad; ctx.fill();
  // 折线
  ctx.beginPath();
  pts.forEach((p, i) => { const x = sx(p.step), y = sy(Number(p.loss)); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.strokeStyle = "#4f46e5"; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();
  // 末点标注
  const last = pts[pts.length - 1];
  const lx = sx(last.step), ly = sy(Number(last.loss));
  ctx.beginPath(); ctx.arc(lx, ly, 3.5, 0, Math.PI * 2); ctx.fillStyle = "#4f46e5"; ctx.fill();
  ctx.fillStyle = "#4338ca"; ctx.textAlign = lx > w - 120 ? "right" : "left"; ctx.textBaseline = "bottom";
  ctx.fillText("loss " + Number(last.loss).toFixed(4), lx + (lx > w - 120 ? -8 : 8), ly - 6);
}

async function renderJobDetail(jobId) {
  state.jd = { id: jobId, metricId: 0, logId: 0, metrics: [], logs: [], evSig: "", sampleSig: "" };
  const job = await api("/api/jobs/" + jobId);
  $("#main").innerHTML = `
    <div class="page-head">
      <div>
        <div class="row"><a class="btn btn-ghost btn-sm" href="#/jobs">← 任务中心</a></div>
        <div class="jd-head mt8">
          <h1 class="jd-title">${esc(job.name)}</h1>
          <span id="jd-status"></span>
          <span id="jd-prio"></span>
          <span class="mono muted">${esc(job.id)}</span>
        </div>
        <div class="page-sub">${esc(job.base_model)} · 数据集「${esc(job.dataset_name || "—")}」 · 所有者 ${esc(job.owner)} · 创建于 ${fmtTime(job.created_at)}</div>
      </div>
      <div class="jd-actions" id="jd-actions"></div>
    </div>
    <div class="stepper" id="jd-steps"></div>
    <div class="grid cols-5 mb12" id="jd-cards"></div>
    <div class="card mb12">
      <div class="card-title">训练损失曲线 <span class="muted" id="jd-chart-sub"></span></div>
      <canvas id="loss-chart" style="width:100%;height:260px"></canvas>
    </div>
    <div class="grid cols-2 mb12">
      <div class="card"><div class="card-title">任务生命周期时间线</div><div class="timeline" id="jd-timeline"></div></div>
      <div class="card"><div class="card-title">任务信息</div><div id="jd-info"></div></div>
    </div>
    <div class="card mb12 hidden" id="jd-samples-card">
      <div class="card-title">微调效果对比 <span class="muted">基座模型 vs LoRA 微调后（贪心解码）</span></div>
      <div id="jd-samples"></div>
    </div>
    <div class="card"><div class="card-title">训练日志 <span class="muted">（实时流）</span></div><div class="logs" id="jd-logs"></div></div>`;
  state.onTick = () => refreshJobDetail(jobId);
  await refreshJobDetail(jobId);
}

async function refreshJobDetail(jobId) {
  const jd = state.jd;
  if (!jd || jd.id !== jobId) return;
  const [job, events] = await Promise.all([api("/api/jobs/" + jobId), api(`/api/jobs/${jobId}/events`)]);
  const newMetrics = await api(`/api/jobs/${jobId}/metrics?after=${jd.metricId}`);
  if (newMetrics.length) {
    jd.metricId = newMetrics[newMetrics.length - 1].id;
    jd.metrics.push(...newMetrics);
  }
  const newLogs = await api(`/api/jobs/${jobId}/logs?after=${jd.logId}&limit=300`);
  if (newLogs.length) {
    jd.logId = newLogs[newLogs.length - 1].id;
    jd.logs.push(...newLogs.map((l) => `[${fmtClock(l.ts)}] ${l.line}`));
    if (jd.logs.length > 500) jd.logs = jd.logs.slice(-500);
  }

  $("#jd-status").innerHTML = statusBadge(job.status);
  $("#jd-prio").innerHTML = prioTag(job.priority);
  // 状态步骤条
  const stepsEl = $("#jd-steps");
  if (stepsEl) {
    const finalLabel = job.status === "SUCCEEDED" ? "已完成" : job.status === "FAILED" ? "失败" : job.status === "CANCELED" ? "已取消" : "完成";
    const labels = ["已提交", "排队中", "已调度", "训练中", finalLabel];
    let reach = job.status === "QUEUED" ? 1 : job.status === "SCHEDULED" ? 2 : job.status === "RUNNING" ? 3 : 4;
    if (job.status === "CANCELED") reach = job.started_at ? 4 : 1;   // 未开始训练即取消：停在排队阶段
    let sHtml = "";
    for (let i = 0; i < 5; i++) {
      let cls = "step";
      let inner = labels[i];
      if (i < reach) cls += " done";
      else if (i === reach) {
        if (job.status === "SUCCEEDED") cls += " done";
        else if (job.status === "FAILED") cls += " fail";
        else if (job.status === "CANCELED") cls += " cancel";
        else { cls += " active"; inner = `<span class="pulse-dot"></span>${labels[i]}`; }
      }
      sHtml += `<div class="${cls}">${inner}</div>`;
    }
    stepsEl.innerHTML = sHtml;
  }
  $("#jd-actions").innerHTML =
    (isActive(job.status) && state.user && state.user.id === job.user_id
      ? `<button class="btn btn-danger btn-sm" id="jd-cancel">取消任务</button>` : "")
    + (job.has_artifact && state.user && state.user.id === job.user_id
      ? `<button class="btn btn-green btn-sm" id="jd-download">下载 LoRA 适配器 (${fmtBytes(job.artifact_size)})</button>` : "");
  const cancelBtn = $("#jd-cancel");
  if (cancelBtn) cancelBtn.addEventListener("click", async () => {
    try { await api(`/api/jobs/${jobId}/cancel`, { method: "POST" }); toast("已提交取消请求"); } catch (e) { toast(e.message, "err"); }
  });
  const dlBtn = $("#jd-download");
  if (dlBtn) dlBtn.addEventListener("click", () => downloadBlob(`/api/jobs/${jobId}/artifact`, `${job.id}-lora-adapter.zip`).catch((e) => toast(e.message, "err")));

  const pct = job.max_steps ? Math.min(100, Math.round((job.current_step / job.max_steps) * 100)) : 0;
  const lastM = jd.metrics.length ? jd.metrics[jd.metrics.length - 1] : null;
  const curLoss = lastM ? Number(lastM.loss).toFixed(4) : (job.final_loss != null ? Number(job.final_loss).toFixed(4) : "—");
  const curTps = lastM && lastM.tokens_per_sec ? Number(lastM.tokens_per_sec).toFixed(0) : (job.tokens_per_sec ? Number(job.tokens_per_sec).toFixed(0) : "—");
  const runDur = job.started_at ? ((job.finished_at || Date.now() / 1000) - job.started_at) : null;
  $("#jd-cards").innerHTML = `
    <div class="stat"><div class="stat-label">训练进度</div><div class="stat-value">${job.current_step}<small> / ${job.max_steps} 步</small></div>
      <div class="progress"><i style="width:${pct}%"></i></div><div class="stat-label mt8">${pct}%</div></div>
    <div class="stat"><div class="stat-label">${job.status === "SUCCEEDED" ? "最终 Loss" : "当前 Loss"}</div><div class="stat-value stat-accent">${curLoss}</div>
      <div class="stat-label">${lastM && lastM.lr ? "lr " + Number(lastM.lr).toExponential(2) : ""}</div></div>
    <div class="stat"><div class="stat-label">吞吐</div><div class="stat-value">${curTps}<small> tok/s</small></div><div class="stat-label">tokens per second</div></div>
    <div class="stat"><div class="stat-label">GPU 用时 / 费用</div><div class="stat-value">${fmtDur(job.acc_gpu_seconds)}</div>
      <div class="stat-label">≈ ¥${Number(job.live_cost_yuan || 0).toFixed(4)}（按 GPU·秒）</div></div>
    <div class="stat"><div class="stat-label">调度与续训</div><div class="stat-value" style="font-size:19px">${job.worker_id ? esc(job.worker_id) : "—"}</div>
      <div class="stat-label">${job.gpu_slot ? esc(job.gpu_slot) + " · " : ""}断点续训 ${job.resume_count} 次</div></div>`;

  // 图表
  const canvas = $("#loss-chart");
  if (canvas) drawLossChart(canvas, jd.metrics);
  $("#jd-chart-sub").textContent = jd.metrics.length ? `（${jd.metrics.length} 个上报点）` : "";

  // 时间线
  const evSig = events.length + ":" + (events.length ? events[events.length - 1].id : 0);
  if (jd.evSig !== evSig) {
    jd.evSig = evSig;
    const tl = $("#jd-timeline");
    tl.innerHTML = events.map((e) => `<div class="tl-item t-${esc(e.type)}">
      <span class="tl-time">${fmtClock(e.ts)}</span><span class="tl-type">${esc(e.type)}</span>
      <div class="tl-msg">${esc(e.message || "")}</div></div>`).join("");
    tl.scrollTop = tl.scrollHeight;
  }

  // 信息面板
  const cfg = job.config || {};
  $("#jd-info").innerHTML = `
    <div class="kv"><span>任务 ID</span><b class="mono">${esc(job.id)}</b></div>
    <div class="kv"><span>基座模型</span><b>${esc(job.base_model)}</b></div>
    <div class="kv"><span>数据集</span><b>${esc(job.dataset_name || "—")}（${job.dataset_rows || "—"} 条）</b></div>
    <div class="kv"><span>LoRA 超参</span><b>r=${esc(cfg.lora_r)} · alpha=${esc(cfg.lora_alpha)} · lr=${esc(cfg.lr)} · seq=${esc(cfg.seq_len)}</b></div>
    <div class="kv"><span>批大小</span><b>batch ${esc(cfg.batch_size)} × 梯度累积 ${esc(cfg.grad_accum)} · epochs ${esc(cfg.epochs)}</b></div>
    <div class="kv"><span>检查点间隔</span><b>每 ${esc(job.save_every)} 步上传对象存储</b></div>
    <div class="kv"><span>创建 / 开始 / 结束</span><b>${fmtClock(job.created_at)} / ${job.started_at ? fmtClock(job.started_at) : "—"} / ${job.finished_at ? fmtClock(job.finished_at) : "—"}</b></div>
    ${job.error ? `<div class="kv"><span>错误信息</span><b style="color:var(--red)">${esc(job.error)}</b></div>` : ""}`;

  // 样例对比
  const samples = job.samples || [];
  const sampleSig = samples.length + "|" + job.status;
  if (samples.length && jd.sampleSig !== sampleSig) {
    jd.sampleSig = sampleSig;
    $("#jd-samples-card").classList.remove("hidden");
    $("#jd-samples").innerHTML = samples.map((s) => `<div class="sample"><div class="sample-q">Q：${esc(s.prompt)}</div>
      <div class="sample-cols">
        <div class="sample-box base"><span class="tag">微调前 · 基座模型</span>\n${esc(s.base || "（空）")}</div>
        <div class="sample-box tuned"><span class="tag">微调后 · LoRA 适配器</span>\n${esc(s.tuned || "（空）")}</div>
      </div></div>`).join("");
  }

  // 日志
  const logEl = $("#jd-logs");
  if (logEl) {
    const nearBottom = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 30;
    logEl.textContent = jd.logs.length ? jd.logs.join("\n") : "（暂无日志）";
    if (nearBottom) logEl.scrollTop = logEl.scrollHeight;
  }
}

/* ------------------------------ 数据与模型 ------------------------------ */
async function renderData() {
  const [datasets, models] = await Promise.all([api("/api/datasets"), api("/api/models")]);
  $("#main").innerHTML = `
    <div class="page-head"><div><h1 class="page-title">数据与模型</h1>
      <div class="page-sub">数据集（JSONL：instruction / input / output）存入对象存储 datasets 桶 · 模型目录来自平台镜像仓库</div></div></div>
    <div class="grid cols-main-side">
      <div>
        <div class="card mb12"><div class="card-title">数据集列表</div>
          <div class="table-wrap"><table class="tbl"><thead><tr><th>名称</th><th>ID</th><th>行数</th><th>大小</th><th>上传者</th><th>时间</th><th></th></tr></thead>
          <tbody>${datasets.length ? datasets.map((d) => `<tr>
            <td><b>${esc(d.name)}</b></td><td class="mono">${esc(d.id)}</td><td>${d.num_rows}</td><td>${fmtBytes(d.size_bytes)}</td>
            <td>${esc(d.owner)}</td><td class="mono">${fmtTime(d.created_at)}</td>
            <td>${d.mine ? `<button class="btn btn-ghost btn-sm" data-dl="${esc(d.id)}" data-name="${esc(d.name)}">下载</button>` : `<span class="muted" style="font-size:12px">仅所有者可下载</span>`}</td></tr>`).join("")
            : `<tr><td colspan="7"><div class="empty">还没有数据集，右侧上传第一个</div></td></tr>`}</tbody></table></div></div>
        <div class="card"><div class="card-title">模型目录</div>
          <div class="grid cols-2">${models.map((m) => `<div class="slot">
            <div class="slot-head"><span class="slot-name">${esc(m.display)}</span><span class="slot-state idle">可用</span></div>
            <div class="slot-job"><div class="slot-job-meta">${esc(m.desc)}</div>
            <div class="slot-job-meta mt8">参数 ${esc(m.params)} · 上下文 ${esc(m.context)} · ${esc(m.size_gb)} GB · ${esc(m.license)}</div></div>
          </div>`).join("")}</div></div>
      </div>
      <div class="card" style="align-self:start"><div class="card-title">上传数据集</div>
        <form id="ds-form" autocomplete="off">
          <label class="field"><span>数据集名称</span><input id="ds-name" value="cloud-qa" maxlength="40"></label>
          <label class="field"><span>JSONL 文件（每行 {"instruction","input","output"}）</span><input id="ds-file" type="file" accept=".jsonl,.json,.txt"></label>
          <button class="btn btn-primary btn-block" id="ds-submit" type="submit">上传到对象存储</button>
        </form>
        <div class="pill-note mt14">对象存储桶：<code>datasets</code> 数据集 · <code>checkpoints</code> 检查点（滚动保留最近 2 个）· <code>artifacts</code> 训练产物（LoRA 适配器 zip）· <code>models</code> 模型登记</div>
      </div>
    </div>`;
  $$("button[data-dl]").forEach((b) => b.addEventListener("click", () =>
    downloadBlob(`/api/datasets/${b.dataset.dl}/download`, b.dataset.name + ".jsonl").catch((e) => toast(e.message, "err"))));
  $("#ds-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const f = $("#ds-file").files[0];
    if (!f) { toast("请选择 JSONL 文件", "err"); return; }
    const fd = new FormData();
    fd.append("name", $("#ds-name").value.trim() || f.name);
    fd.append("file", f);
    const btn = $("#ds-submit");
    btn.disabled = true;
    try {
      const ds = await api("/api/datasets", { method: "POST", form: fd });
      toast(`数据集已上传：${ds.name}（${ds.num_rows} 条）`);
      await renderData();
    } catch (e) { toast(e.message, "err"); } finally { btn.disabled = false; }
  });
}

/* ------------------------------ 计费 ------------------------------ */
async function renderBilling() {
  $("#main").innerHTML = `
    <div class="page-head"><div><h1 class="page-title">计费中心</h1>
      <div class="page-sub">按实际占用 GPU 秒数结算 · ¥2.50 / GPU·小时</div></div></div>
    <div class="grid cols-main-side">
      <div class="card"><div class="card-title">账单明细</div>
        <div class="table-wrap"><table class="tbl"><thead><tr><th>时间</th><th>说明</th><th>GPU 秒</th><th>单价(元/时)</th><th>金额</th></tr></thead>
        <tbody id="bill-tbody"></tbody></table></div></div>
      <div class="card balance-card" style="align-self:start">
        <div class="stat-label">账户余额</div>
        <div class="balance-num" id="bill-balance">¥0.00</div>
        <div class="row"><button class="btn btn-sm" data-recharge="10">充值 +¥10</button>
          <button class="btn btn-sm" data-recharge="50">充值 +¥50</button></div>
        <div class="stat-label mt14">演示环境在线充值即时到账</div>
      </div>
    </div>`;
  state.onTick = refreshBilling;
  await refreshBilling();
  $$("button[data-recharge]").forEach((b) => b.addEventListener("click", async () => {
    try {
      const me = await api("/api/me/recharge", { method: "POST", body: { amount: parseFloat(b.dataset.recharge) } });
      updateUserChip(me);
      toast("充值成功");
      await refreshBilling();
    } catch (e) { toast(e.message, "err"); }
  }));
}
async function refreshBilling() {
  const b = await api("/api/billing");
  const balEl = $("#bill-balance");
  if (!balEl) return;
  balEl.textContent = "¥" + Number(b.balance).toFixed(2);
  const tb = $("#bill-tbody");
  tb.innerHTML = b.rows.length ? b.rows.map((r) => {
    const isRecharge = (r.amount || 0) < 0 || r.job_id === null;
    return `<tr><td class="mono">${fmtTime(r.ts)}</td><td>${esc(r.note || "")}</td>
      <td class="mono">${r.gpu_seconds ? Number(r.gpu_seconds).toFixed(1) : "—"}</td>
      <td class="mono">${Number(r.rate_per_hour || 2.5).toFixed(2)}</td>
      <td class="mono" style="font-weight:700;color:${isRecharge ? "var(--green)" : "var(--ink)"}">${isRecharge ? "+" : "-"}¥${Math.abs(Number(r.amount)).toFixed(4)}</td></tr>`;
  }).join("") : `<tr><td colspan="5"><div class="empty">暂无账单记录</div></td></tr>`;
}

/* ------------------------------ 节点 ------------------------------ */
async function renderCluster() {
  $("#main").innerHTML = `
    <div class="page-head"><div><h1 class="page-title">节点与调度</h1>
      <div class="page-sub">Worker 节点心跳注册 · GPU 槽位实时状态 · 调度算法参数</div></div></div>
    <div class="card mb12"><div class="card-title">GPU 槽位</div><div id="cl-slots"></div></div>
    <div class="grid cols-main-side">
      <div class="card"><div class="card-title">计算节点（Worker）</div>
        <div class="table-wrap"><table class="tbl"><thead><tr><th>节点 ID</th><th>主机名</th><th>GPU 槽位</th><th>状态</th><th>最近心跳</th><th>当前任务</th><th>累计执行</th></tr></thead>
        <tbody id="cl-workers"></tbody></table></div></div>
      <div class="card" style="align-self:start"><div class="card-title">调度算法</div>
        <div class="pill-note mb12"><b>1. 失联看门狗</b><br>节点心跳超过 <b id="cl-hbt">—</b> 秒未上报 → 标记离线，其上任务回退队列并断点续训。</div>
        <div class="pill-note mb12"><b>2. 优先级回填放置</b><br>队列按「优先级降序 → 提交时间升序」遍历；放不下（GPU 不足 / 配额已满 / 余额不足）的任务跳过，允许后面的小任务<b>插空回填</b>。</div>
        <div class="pill-note mb12"><b>3. 抢占</b><br>排队任务比运行中任务优先级高 ≥ <b id="cl-gap">—</b> 级 → 向低优先级任务发送抢占信号：保存检查点 → 重新入队 → 稍后从检查点续训。</div>
        <div class="pill-note"><b>4. 结算</b><br>任务终态时按累计 GPU·秒 × ¥2.50/时 扣费。</div>
      </div>
    </div>`;
  state.onTick = refreshCluster;
  await refreshCluster();
}
async function refreshCluster() {
  const c = await api("/api/cluster");
  const sl = $("#cl-slots");
  if (!sl) return;
  sl.innerHTML = slotsHtml(c.slots);
  $("#cl-hbt").textContent = c.heartbeat_timeout;
  $("#cl-gap").textContent = c.preempt_gap;
  $("#cl-workers").innerHTML = c.workers.length ? c.workers.map((w) => `<tr>
    <td><b>${esc(w.id)}</b></td><td>${esc(w.hostname || "—")}</td>
    <td class="mono">${esc((w.gpu_ids || []).join(", "))}</td>
    <td><span class="worker-state ${w.status}">${w.status === "online" ? "在线" : "离线"}</span></td>
    <td class="mono">${w.hb_age}s 前</td>
    <td>${w.current_job_id ? `<a href="#/job/${esc(w.current_job_id)}" class="mono">${esc(w.current_job_id)}</a>` : "—"}</td>
    <td>${w.total_jobs}</td></tr>`).join("") : `<tr><td colspan="7"><div class="empty">暂无节点注册</div></td></tr>`;
}

/* ------------------------------ 启动 ------------------------------ */
function tick() {
  if (!state.token || state.busy || !state.onTick) return;
  state.busy = true;
  Promise.resolve(state.onTick()).catch(() => {}).finally(() => { state.busy = false; });
}

window.addEventListener("hashchange", route);
document.addEventListener("DOMContentLoaded", async () => {
  $("#tab-login").addEventListener("click", () => setAuthMode("login"));
  $("#tab-register").addEventListener("click", () => setAuthMode("register"));
  $("#login-form").addEventListener("submit", doAuth);
  $("#btn-logout").addEventListener("click", logout);
  setInterval(tick, 2000);
  if (state.token) {
    try {
      const me = await api("/api/me");
      updateUserChip(me);
      showApp();
      route();
    } catch (e) { showLogin(); }
  } else {
    showLogin();
  }
});
