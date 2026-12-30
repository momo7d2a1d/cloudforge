# -*- coding: utf-8 -*-
"""云炼 CloudForge 训练执行器（Worker 侧子进程）

职责：加载基座模型 → 挂载 LoRA → 流式训练 → 周期保存检查点 → 响应中断信号
      → 正常结束时产出适配器与「微调前/后」生成样例对比。

stdout 协议（Worker 逐行解析）：
  [INFO] ...                    普通日志
  [METRIC] {...json...}         单步训练指标
  [CHECKPOINT] {"step","path"}  新检查点已落盘

退出码：0 = 完成；42 = 收到抢占/取消中断（已保存检查点）；其他 = 出错
"""
import argparse
import json
import math
import os
import random
import sys
import time


def emit(tag: str, obj=None, text: str = ""):
    if obj is not None:
        print(f"[{tag}] " + json.dumps(obj, ensure_ascii=False), flush=True)
    else:
        print(f"[{tag}] {text}", flush=True)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preempt-flag", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--job-id", default="")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_root = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_root, exist_ok=True)

    def interrupted() -> bool:
        return bool(args.preempt_flag) and os.path.exists(args.preempt_flag)

    if interrupted():
        emit("INFO", text="启动前已收到中断信号，直接退出")
        sys.exit(42)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    # ---------------- 分词与样本构造（仅对 assistant 回复计算损失） ----------------
    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    seq_len = int(cfg["seq_len"])

    rows = []
    with open(args.dataset, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    samples = []  # [(ids, labels)]
    skipped = 0
    for row in rows:
        user_msg = row["instruction"] + (("\n" + row["input"]) if row.get("input") else "")
        msgs = [{"role": "user", "content": user_msg},
                {"role": "assistant", "content": row["output"]}]
        try:
            prompt_txt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
            full_txt = tok.apply_chat_template(msgs, tokenize=False)
        except Exception:
            skipped += 1
            continue
        pid = tok.encode(prompt_txt, add_special_tokens=False)
        fid = tok.encode(full_txt, add_special_tokens=False)
        n = 0
        for a, b in zip(pid, fid):
            if a != b:
                break
            n += 1
        labels = [-100] * n + list(fid[n:])
        ids = list(fid)
        # 截断到 seq_len；若截断后监督区为空则跳过
        if len(ids) > seq_len:
            ids = ids[:seq_len]
            labels = labels[:seq_len]
            # 尽量保证至少保留一些监督 token：若截断后无监督 token 则丢弃
        if all(x == -100 for x in labels) or len(ids) < 2:
            skipped += 1
            continue
        samples.append((ids, labels))

    if not samples:
        emit("INFO", text="数据集无可用样本")
        sys.exit(1)

    avg_len = sum(len(x[0]) for x in samples) / len(samples)
    emit("INFO", text=f"数据集载入 {len(samples)} 条（跳过 {skipped} 条），平均 {avg_len:.0f} tokens，seq_len={seq_len}")

    # ---------------- 步数规划（与平台一致：steps_per_epoch = N // (bs*ga)） ----------------
    bs = int(cfg["batch_size"])
    ga = int(cfg["grad_accum"])
    epochs = int(cfg["epochs"])
    steps_per_epoch = max(1, len(samples) // (bs * ga))
    auto_steps = steps_per_epoch * epochs
    user_cap = int(cfg.get("max_steps") or 0)
    total_steps = min(user_cap, auto_steps) if user_cap > 0 else auto_steps

    rng = random.Random(int(cfg.get("seed", 42)))
    order = list(range(len(samples)))
    rng.shuffle(order)

    # ---------------- 模型与 LoRA ----------------
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype)
    model.to(device)
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg.get("lora_dropout", 0.0)), bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    emit("INFO", text=f"模型加载完成（{time.time() - t_load:.1f}s），设备 {device} / {dtype}，"
                      f"可训练参数 {trainable:,} / {total_p:,}（{100.0 * trainable / total_p:.2f}%）")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.01)))
    warmup = int(total_steps * float(cfg.get("warmup_ratio", 0.05)))
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup, num_training_steps=total_steps)

    # ---------------- 断点续训：恢复适配器权重 / 优化器 / 学习率调度 / 步数 ----------------
    start_step = 0
    elapsed_prev = 0.0
    tokens_prev = 0
    if args.resume and os.path.isdir(args.resume):
        sd = torch.load(os.path.join(args.resume, "adapter", "adapter_state.pt"), map_location=device, weights_only=True)
        set_peft_model_state_dict(model, sd)
        opt.load_state_dict(torch.load(os.path.join(args.resume, "optimizer.pt"), map_location=device, weights_only=False))
        sched.load_state_dict(torch.load(os.path.join(args.resume, "scheduler.pt"), map_location="cpu", weights_only=False))
        with open(os.path.join(args.resume, "state.json"), encoding="utf-8") as f:
            st = json.load(f)
        start_step = int(st.get("step", 0))
        elapsed_prev = float(st.get("elapsed", 0.0))
        tokens_prev = int(st.get("tokens", 0))
        emit("INFO", text=f"从检查点恢复：adapter + optimizer + scheduler，起始步 = {start_step}/{total_steps}，"
                          f"此前累计 {tokens_prev} tokens / {elapsed_prev:.1f}s")

    pad_id = tok.pad_token_id

    def collate(micro):
        L = max(len(x[0]) for x in micro)
        ids = torch.full((len(micro), L), pad_id, dtype=torch.long)
        lab = torch.full((len(micro), L), -100, dtype=torch.long)
        att = torch.zeros((len(micro), L), dtype=torch.long)
        for i, (s_ids, s_lab) in enumerate(micro):
            k = len(s_ids)
            ids[i, :k] = torch.tensor(s_ids, dtype=torch.long)
            lab[i, :k] = torch.tensor(s_lab, dtype=torch.long)
            att[i, :k] = 1
        return ids.to(device), lab.to(device), att.to(device)

    last_loss = None
    losses = []
    last_ckpt_step = start_step
    tokens_seen = 0

    def save_ckpt(step: int, elapsed: float):
        nonlocal last_ckpt_step
        d = os.path.join(ckpt_root, f"checkpoint-{step}")
        ad = os.path.join(d, "adapter")
        os.makedirs(ad, exist_ok=True)
        torch.save(get_peft_model_state_dict(model), os.path.join(ad, "adapter_state.pt"))
        torch.save(opt.state_dict(), os.path.join(d, "optimizer.pt"))
        torch.save(sched.state_dict(), os.path.join(d, "scheduler.pt"))
        with open(os.path.join(d, "state.json"), "w", encoding="utf-8") as f:
            json.dump({"step": step, "elapsed": round(elapsed, 2), "loss": last_loss,
                       "tokens": int(tokens_prev + tokens_seen)}, f)
        last_ckpt_step = step
        emit("CHECKPOINT", {"step": step, "path": d})

    # ---------------- 训练主循环 ----------------
    model.train()
    t_start = time.time()
    log_every = int(cfg.get("log_every", 1))
    save_every = int(cfg.get("save_every", 20))
    max_gn = float(cfg.get("max_grad_norm", 1.0))

    for step in range(start_step, total_steps):
        if interrupted():
            el = elapsed_prev + (time.time() - t_start)
            if step != last_ckpt_step:
                save_ckpt(step, el)
            emit("INFO", text=f"收到中断信号：已保存第 {step} 步检查点并退出")
            sys.exit(42)

        ts = time.time()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_tokens = 0
        for mi in range(ga):
            base = step * bs * ga + mi * bs
            idxs = [order[(base + j) % len(samples)] for j in range(bs)]
            ids, lab, att = collate([samples[i] for i in idxs])
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            (out.loss / ga).backward()
            step_loss += float(out.loss.detach().item()) / ga
            step_tokens += int(att.sum().item())

        gn = torch.nn.utils.clip_grad_norm_(params, max_gn)
        opt.step()
        sched.step()

        dt = max(1e-6, time.time() - ts)
        tokens_seen += step_tokens
        last_loss = step_loss
        losses.append(step_loss)
        completed = step + 1
        elapsed = elapsed_prev + (time.time() - t_start)

        if completed % log_every == 0 or completed == total_steps:
            emit("METRIC", {
                "step": completed, "loss": round(step_loss, 5),
                "lr": sched.get_last_lr()[0], "grad_norm": round(float(gn), 3),
                "tokens_per_sec": round(step_tokens / dt, 1), "elapsed": round(elapsed, 2),
                "tokens": int(tokens_seen),
            })
        if completed % save_every == 0 and completed < total_steps:
            save_ckpt(completed, elapsed)

    # ---------------- 收尾：最终适配器 / 结果 / 生成样例对比 ----------------
    seg_elapsed = max(time.time() - t_start, 1e-6)   # 本次执行（恢复后阶段）用时
    elapsed = elapsed_prev + seg_elapsed             # 全生命周期累计用时
    final_loss = sum(losses[-20:]) / len(losses[-20:]) if losses else None

    ad = os.path.join(args.out_dir, "adapter")
    os.makedirs(ad, exist_ok=True)
    torch.save(get_peft_model_state_dict(model), os.path.join(ad, "adapter_state.pt"))
    with open(os.path.join(ad, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "base_model": os.path.basename(os.path.normpath(args.base_model)),
            "method": "LoRA", "r": int(cfg["lora_r"]), "lora_alpha": int(cfg["lora_alpha"]),
            "lora_dropout": float(cfg.get("lora_dropout", 0.0)),
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "trainable_params": trainable, "total_params": total_p,
            "steps": total_steps, "final_loss": final_loss,
        }, f, ensure_ascii=False, indent=2)

    samples_out = []
    try:
        model.eval()
        for p in (cfg.get("eval_prompts") or []):
            text = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
            ins = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad():
                a = model.generate(**ins, max_new_tokens=int(cfg.get("sample_max_new_tokens", 80)), do_sample=False)
            tuned = tok.decode(a[0][ins["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            with model.disable_adapter():
                with torch.no_grad():
                    b = model.generate(**ins, max_new_tokens=int(cfg.get("sample_max_new_tokens", 80)), do_sample=False)
            base = tok.decode(b[0][ins["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            samples_out.append({"prompt": p, "base": base, "tuned": tuned})
    except Exception as e:  # 样例生成失败不影响训练交付
        emit("INFO", text=f"样例生成失败（不影响训练结果）：{repr(e)[:200]}")

    result = {
        "job_id": args.job_id, "steps": total_steps, "start_step": start_step,
        "final_loss": round(final_loss, 5) if final_loss is not None else None,
        "min_loss": round(min(losses), 5) if losses else None,
        "elapsed_s": round(seg_elapsed, 2),                    # 本次执行（恢复后阶段）用时
        "elapsed_total_s": round(elapsed, 2),                  # 含历史各段的累计用时
        "tokens_seen": int(tokens_seen),                       # 本次执行处理的 token 数
        "tokens_total": int(tokens_prev + tokens_seen),        # 全生命周期累计 token 数
        "avg_tokens_per_sec": round(tokens_seen / seg_elapsed, 1),  # 仅恢复后阶段口径（分子分母同段）
        "trainable_params": trainable, "total_params": total_p, "device": device, "dtype": str(dtype),
    }
    with open(os.path.join(args.out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples_out, f, ensure_ascii=False, indent=2)

    emit("INFO", text=f"训练完成：{total_steps} 步，final_loss={final_loss:.4f}，用时 {elapsed:.1f}s")
    sys.exit(0)


if __name__ == "__main__":
    main()
