"""训练器：在本机 CPU 上从零训练 / 增量训练微型 GPT。

要点：
  - 训练与推理使用同一套 ChatML 模板，避免格式漂移
  - 只对 assistant 回合计算 loss（user 回合做 -100 屏蔽），学会"回答"而不是"提问"
  - warmup + cosine 学习率、梯度裁剪、自动断点保存、可暂停/停止
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from . import corpus as C
from . import paths as P
from .model import GPTConfig, MicroGPT
from .tokenizer import BPETokenizer

torch.set_grad_enabled(True)


@dataclass
class TrainConfig:
    model_name: str = P.DEFAULT_MODEL
    size_preset: str = "small"
    vocab_size: int = 4000
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 192
    block_size: int = 192
    epochs: int = 6
    batch_size: int = 16
    lr: float = 6e-4
    min_lr_frac: float = 0.08
    warmup_steps: int = 40
    grad_clip: float = 1.0
    continue_train: bool = True
    rebuild_tokenizer: bool = True
    autosave_every: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, dict] = {
    "nano": dict(vocab_size=2600, n_layer=3, n_head=3, n_embd=144, block_size=128),
    "small": dict(vocab_size=4000, n_layer=4, n_head=4, n_embd=192, block_size=192),
    "medium": dict(vocab_size=6000, n_layer=6, n_head=8, n_embd=256, block_size=256),
    "large": dict(vocab_size=8000, n_layer=8, n_head=8, n_embd=320, block_size=256),
}


def apply_preset(cfg: TrainConfig) -> TrainConfig:
    for k, v in PRESETS.get(cfg.size_preset, {}).items():
        setattr(cfg, k, v)
    return cfg


class InterruptFlag:
    """暂停 / 停止控制。"""

    def __init__(self):
        self._stop = False
        self._pause = False

    def stop(self):
        self._stop = True
        self._pause = False

    def pause(self, v: bool = True):
        self._pause = v

    @property
    def stopped(self) -> bool:
        return self._stop

    def wait(self):
        while self._pause and not self._stop:
            time.sleep(0.2)


def load_conversations(sources: list[str | Path]) -> tuple[C.Conversations, list[str]]:
    convs: C.Conversations = []
    errs: list[str] = []
    for s in sources:
        c, e = C.load_corpus(s)
        convs.extend(c)
        errs.extend(e)
    convs, dropped = C.dedupe(convs)
    if dropped:
        errs.append("自动去重 " + str(dropped) + " 条重复语料")
    return convs, errs


def build_stream(convs: C.Conversations, tok: BPETokenizer):
    """把语料拼成 (ids, mask) 长流，mask=1 的位置参与 loss。

    注意：mask[j] 表示「模型在第 j-1 个 token 处预测 ids[j]」是否计入 loss，
    所以监督段必须从 assistant 回合的 '\\n'（answer 第一个被预测的 token）开始，
    而不是从正文第一个字开始——否则模型学不会"看到 assistant 标记后该开始输出"，
    生成时就会直接吐 EOS。
    """
    ids: list[int] = []
    mask: list[int] = []
    for conv in convs:
        for turn in conv:
            role = turn[0]
            piece = C.sample_text([turn])
            t = tok.encode(piece)
            if not t:
                continue
            ids.extend(t)
            if role == "assistant":
                # assistant 回合整体进入监督区（含标记与收尾换行），
                # 让模型学会「回答结束要输出 im_end」——这是生成能停下来的关键
                mask.extend([1] * len(t))
            else:
                mask.extend([0] * len(t))
        ids.append(P.EOS_ID)
        mask.append(1)
    # 每组对话之间的 EOS 属于 assistant 学要"收尾"的信号，已计入监督

    if sum(mask) < len(ids) * 0.02:
        return None, None
    return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)


def make_samples(convs: C.Conversations, tok: BPETokenizer, block_size: int):
    """按「对话」切样本，而不是对长流随机滑窗。

    随机滑窗会把大量"对话中段"喂给模型：上下文里没有 user 提问、
    assistant 正文直接开始，模型于是学歪成「assistant 标记后跟 EOS/新回合」，
    推理时 prompt 一给就立刻吐 EOS。按对话边界切，每个样本都以
    <|im_start|>user 开头，和推理时的 prompt 形态完全一致。
    """
    xs: list[list[int]] = []
    ys: list[list[int]] = []
    for conv in convs:
        ids: list[int] = []
        mask: list[int] = []
        for turn in conv:
            role = turn[0]
            t = tok.encode(C.sample_text([turn]))
            if not t:
                continue
            ids.extend(t)
            mask.extend([1] * len(t) if role == "assistant" else [0] * len(t))
        ids.append(P.EOS_ID)
        mask.append(1)
        if len(ids) < 8:
            continue
        # 关键：整条对话通常不足 block_size，直接整体作为样本，
        # 不要再"右移一位"切片——右移会把「<|im_end|>\n 之后预测 <|im_start|>」
        # 这类跨回合位置也纳入监督，模型就学会了在 assistant 回合开头接着
        # 预测新回合标记，推理时 prompt 末尾一放就立刻吐 EOS。
        if len(ids) - 1 <= block_size:
            xs.append(ids[:-1])
            ys.append(ids[1:])
            continue
        # 超长对话按 block_size 截成多段（保留全部内容，稍有过量覆盖）
        for s in range(0, len(ids) - 1, block_size):
            seg = ids[s : s + block_size]
            segm = mask[s : s + block_size]
            if len(seg) < 8:
                continue
            x = seg[:-1]
            y = seg[1:]
            ym = segm[1:]
            y = [tok_id if keep else -100 for tok_id, keep in zip(y, ym)]
            xs.append(x)
            ys.append(y)
    return xs, ys


def make_batches(ids: torch.Tensor, mask: torch.Tensor, block_size: int, batch_size: int, seed: int = 0):
    """切块并随机打乱，返回 (X, Y) 批次列表。"""
    n = ids.numel()
    if n <= block_size + 1:
        return []
    chunks = max(1, n // (block_size + 1))
    g = torch.Generator().manual_seed(seed)
    starts = [int(x) for x in torch.randint(0, n - block_size - 1, (chunks,), generator=g)]
    starts.sort()
    out = []
    for i in range(0, len(starts), batch_size):
        sel = starts[i : i + batch_size]
        if len(sel) < 2:
            continue
        x = torch.stack([ids[s : s + block_size] for s in sel])
        y = torch.stack([ids[s + 1 : s + 1 + block_size] for s in sel])
        m = torch.stack([mask[s + 1 : s + 1 + block_size] for s in sel])
        y = torch.where(m == 1, y, torch.tensor(-100))
        out.append((x, y))
    return out


def lr_at(step: int, total: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * cosine)


def init_model(cfg: TrainConfig, tok: BPETokenizer, weights: Path, log) -> MicroGPT:
    gcfg = GPTConfig(
        vocab_size=len(tok),
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        block_size=cfg.block_size,
        meta={"size_preset": cfg.size_preset},
    )
    model = MicroGPT(gcfg)
    if cfg.continue_train and weights.exists():
        try:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            if state.get("tok_emb.weight").shape == model.tok_emb.weight.shape:
                model.load_state_dict(state)
                log("已载入已有权重，执行增量训练")
            else:
                log("已有权重与新词表维度不匹配，改为重新初始化")
        except Exception as exc:
            log("载入旧权重失败：" + str(exc) + "，改为重新初始化")
    else:
        log("随机初始化新模型")
    return model


def save_model(model: MicroGPT, tok: BPETokenizer, cfg: TrainConfig, extra: dict) -> Path:
    d = P.model_dir(cfg.model_name)
    d.mkdir(parents=True, exist_ok=True)
    tok.save(P.tokenizer_path(cfg.model_name))
    torch.save(model.state_dict(), P.weights_path(cfg.model_name))
    model.cfg.save(d / ("cfg_" + cfg.model_name + ".json"))
    meta = {
        "model_name": cfg.model_name,
        "size_preset": cfg.size_preset,
        "params": model.num_params(),
        "vocab": len(tok),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_config": cfg.to_dict(),
    }
    meta.update(extra or {})
    (d / ("meta_" + cfg.model_name + ".json")).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return d


def get_meta(model_name: str) -> dict:
    f = P.model_dir(model_name) / ("meta_" + model_name + ".json")
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def train(cfg: TrainConfig, sources: list[str | Path], progress, flag: InterruptFlag,
          torch_threads: int = 0) -> dict:
    """主训练流程。progress(dict) 用于回传进度。"""
    P.ensure_dirs()
    if torch_threads > 0:
        torch.set_num_threads(torch_threads)

    def log(msg: str, **kw):
        progress(dict(phase="log", message=str(msg), **kw))

    t_start = time.time()
    log("读取语料：" + ", ".join(str(s) for s in sources))
    convs, errs = load_conversations(sources)
    for e in errs:
        log("提示：" + e)
    if not convs:
        raise RuntimeError("没有可用语料，请先导入训练数据")
    st = C.stats(convs)
    log("有效对话 " + str(st["conversations"]) + " 组 / " + str(st["turns"]) + " 轮 / " + str(st["chars"]) + " 字")

    d = P.model_dir(cfg.model_name)
    d.mkdir(parents=True, exist_ok=True)
    tok_path = P.tokenizer_path(cfg.model_name)
    has_ckpt = P.weights_path(cfg.model_name).exists()

    # 增量训练时必须沿用已有词表，否则 token 编号错位，旧权重就作废了
    if cfg.continue_train and has_ckpt and tok_path.exists():
        cfg.rebuild_tokenizer = False
        log("增量训练：沿用已有分词器与权重")

    texts = [C.sample_text(c) for c in convs]
    if cfg.rebuild_tokenizer or not tok_path.exists():
        log("训练分词器（词表目标 " + str(cfg.vocab_size) + "）...")
        tok = BPETokenizer(vocab_size=cfg.vocab_size)
        tok.train(texts, log=lambda m: None)
        log("分词器完成，实际词表 " + str(len(tok)) + "，开始编码语料")
        if has_ckpt and cfg.continue_train:
            log("注意：词表已重建，旧权重维度不匹配，本次将从头训练")
    else:
        tok = BPETokenizer.load(tok_path)
        log("载入已有分词器，词表 " + str(len(tok)))

    xs, ys = make_samples(convs, tok, cfg.block_size)
    if not xs:
        raise RuntimeError("语料里没有 assistant 回答，无法形成监督信号")
    total_tokens = sum(len(x) for x in xs)
    log("语料编码完成，共 " + str(len(xs)) + " 个样本 / " + str(total_tokens) + " token")

    model = init_model(cfg, tok, P.weights_path(cfg.model_name), log)
    params = model.num_params()
    log("模型就绪：" + str(cfg.n_layer) + " 层 / " + str(cfg.n_head) + " 头 / " + str(cfg.n_embd) +
        " 维 / 上下文 " + str(cfg.block_size) + " / 参数 " + f"{params:,}")

    n_batches = max(1, -(-len(xs) // cfg.batch_size))
    total_steps = n_batches * cfg.epochs
    log("计划训练 " + str(cfg.epochs) + " 轮，约 " + str(total_steps) + " 步")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.01)
    history: list[float] = []
    step = 0
    running = 0.0
    seen_batches = 0
    tok_seen = 0
    last_t = time.time()
    pad_id = P.PAD_ID

    for epoch in range(1, cfg.epochs + 1):
        g = torch.Generator().manual_seed(1000 + epoch)
        order = torch.randperm(len(xs), generator=g).tolist()
        batches = []
        for i in range(0, len(order), cfg.batch_size):
            sel = order[i : i + cfg.batch_size]
            if len(sel) < 2:
                continue
            mx = max(len(xs[j]) for j in sel)
            x = torch.full((len(sel), mx), pad_id, dtype=torch.long)
            y = torch.full((len(sel), mx), -100, dtype=torch.long)
            for r, j in enumerate(sel):
                L = len(xs[j])
                x[r, :L] = torch.tensor(xs[j], dtype=torch.long)
                y[r, :L] = torch.tensor(ys[j], dtype=torch.long)
            batches.append((x, y))
        if not batches:
            raise RuntimeError("语料太短，请增加数据或调小上下文长度")
        model.train()
        for bi, (x, y) in enumerate(batches, 1):
            flag.wait()
            if flag.stopped:
                log("已手动停止，正在保存...")
                break
            lr = lr_at(step, total_steps, cfg)
            for gp in opt.param_groups:
                gp["lr"] = lr
            logits, loss = model(x, y)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            lv = float(loss.item())
            if math.isnan(lv) or math.isinf(lv):
                raise RuntimeError("loss 出现 NaN，已中止训练，建议把学习率调低一档")
            running += lv
            seen_batches += 1
            tok_seen += int((y != -100).sum().item())
            step += 1
            now = time.time()
            if now - last_t > 1.0 or step >= total_steps:
                avg = running / max(1, seen_batches)
                history.append(avg)
                elapsed = now - t_start
                speed = tok_seen / max(0.01, now - last_t)
                eta = (total_steps - step) * (elapsed / max(1, step))
                progress(
                    dict(
                        phase="step",
                        epoch=epoch,
                        epochs=cfg.epochs,
                        batch=bi,
                        batch_total=len(batches),
                        step=step,
                        total_steps=total_steps,
                        loss=round(avg, 4),
                        lr=round(lr, 8),
                        tok_per_sec=int(speed),
                        elapsed=int(elapsed),
                        eta=int(eta),
                        perplexity=round(math.exp(min(avg, 20)), 2),
                    )
                )
                running = 0.0
                tok_seen = 0
                last_t = now
        if flag.stopped:
            break
        if epoch % max(1, cfg.autosave_every) == 0:
            save_model(model, tok, cfg, {"history": history[-400:], "steps": step})
            log("第 " + str(epoch) + " 轮结束，已保存断点")

    meta = save_model(model, tok, cfg, {"history": history[-400:], "steps": step, "corpus_stats": st})
    progress(
        dict(
            phase="done",
            message="训练完成",
            loss=round(history[-1], 4) if history else None,
            seconds=round(time.time() - t_start, 1),
            params=params,
            dir=str(meta),
        )
    )
    return {"dir": str(meta), "params": params, "steps": step, "history": history, "stats": st}
