"""推理引擎：进程内直接调用模型，逐 token 流式吐字。

全程无任何网络请求、无 HTTP 服务、无外部 API：
模型权重、分词词表、聊天历史都在本机磁盘上，由本模块直接读写。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import corpus as C
from . import paths as P
from . import trainer as T
from .model import GPTConfig, MicroGPT
from .tokenizer import BPETokenizer


@dataclass
class GenParams:
    temperature: float = 0.80
    top_k: int = 40
    top_p: float = 0.90
    min_p: float = 0.05
    max_new_tokens: int = 128
    repetition_penalty: float = 1.15
    history_turns: int = 4


class Engine:
    """线程安全的模型容器：训练线程换权重、UI 线程读取时不会崩。"""

    def __init__(self):
        self.model: MicroGPT | None = None
        self.tok: BPETokenizer | None = None
        self.name: str = ""
        self.lock = threading.RLock()
        self.loaded_at: float = 0.0
        self._brain = None  # 决策网络，首次使用时惰性创建

    @property
    def brain(self):
        if self._brain is None:
            from .brain import Brain  # 惰性导入，避免无谓的启动开销

            self._brain = Brain()
        return self._brain

    # ---------- 生命周期 ----------
    def model_exists(self, name: str) -> bool:
        return P.weights_path(name).exists() and P.tokenizer_path(name).exists()

    def load(self, name: str) -> str:
        with self.lock:
            if not self.model_exists(name):
                raise RuntimeError("模型 " + name + " 还没训练，请先在「训练」页训练一次")
            self.tok = BPETokenizer.load(P.tokenizer_path(name))
            gcfg = GPTConfig.load(P.model_dir(name) / ("cfg_" + name + ".json"))
            gcfg.vocab_size = len(self.tok)
            model = MicroGPT(gcfg)
            state = torch.load(P.weights_path(name), map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=False)
            model.eval()
            self.model = model
            self.name = name
            self.loaded_at = time.time()
            return name

    def unload(self):
        with self.lock:
            self.model = None
            self.tok = None
            self.name = ""

    @property
    def ready(self) -> bool:
        return self.model is not None and self.tok is not None

    def info(self) -> dict:
        if not self.ready:
            return {"ready": False, "name": ""}
        with self.lock:
            m = self.model
            meta = T.get_meta(self.name)
            return {
                "ready": True,
                "name": self.name,
                "params": m.num_params(),
                "vocab": len(self.tok),
                "n_layer": m.cfg.n_layer,
                "n_head": m.cfg.n_head,
                "n_embd": m.cfg.n_embd,
                "block_size": m.cfg.block_size,
                "trained_steps": meta.get("steps", 0),
                "updated_at": meta.get("updated_at", "-"),
                "corpus": (meta.get("corpus_stats") or {}).get("conversations", 0),
            }

    def refresh_after_training(self):
        if self.name:
            try:
                self.load(self.name)
            except Exception:
                pass

    # ---------- 生成 ----------
    @torch.no_grad()
    def generate_stream(self, history: list[tuple[str, str]], user_text: str, params: GenParams,
                        stop_cb=None):
        """yield 不断变长的完整回复文本（用于打字机效果）。

        v2：KV 缓存增量解码 —— 首步吃进整个 prompt，之后每步只前向 1 个 token；
        上下文超窗时滑窗重启（RoPE 相对位置，无需重算位置表）。
        解码链：温度 → 重复惩罚 → ban → top_k → top_p → min_p（相对最高概率的阈值）。
        """
        if not self.ready:
            raise RuntimeError("模型未加载")
        with self.lock:
            model = self.model
            tok = self.tok
        model.eval()
        ctx = model.cfg.block_size
        prompt = self.build_prompt_ids_custom(history, user_text, params.history_turns)
        if prompt.shape[1] >= ctx:
            prompt = prompt[:, -(ctx - 8) :]
        eos_id = P.EOS_ID

        # 屏蔽清单：回合开始标记（另起回合）、PAD。
        # role 词在 v2 字节分词下可能是独立 token 也可能不存在，交给 decode 层兜底；
        # 不屏蔽 im_end——模型要靠它学会「说完就停」。
        ban_ids = [tok.vocab.get(P.TURN_OPEN), PAD_IDX]
        ban = {b for b in ban_ids if b is not None}

        out_ids: list[int] = []
        text = ""
        logits, kvs = model(prompt, None)
        offset = prompt.shape[1]
        for _ in range(params.max_new_tokens):
            if stop_cb is not None and stop_cb():
                break
            step_logits = logits[:, -1, :] / max(params.temperature, 1e-4)

            if params.repetition_penalty and params.repetition_penalty != 1.0:
                pen = params.repetition_penalty
                for sid in set(out_ids):
                    if step_logits[0, sid] > 0:
                        step_logits[0, sid] /= pen
                    else:
                        step_logits[0, sid] *= pen
            for b in ban:
                step_logits[0, b] = float("-inf")

            probs = F.softmax(step_logits, dim=-1)
            if params.top_k:
                k = min(params.top_k, probs.size(-1))
                thr = torch.topk(probs, k).values[:, -1].unsqueeze(-1)
                probs = probs.masked_fill(probs < thr, 0.0)
                probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-9)
            if params.top_p and params.top_p < 1.0:
                sp, si = torch.sort(probs, dim=-1, descending=True)
                cum = torch.cumsum(sp, dim=-1)
                keep = (cum - sp) <= params.top_p
                sp = sp * keep
                sp = sp / sp.sum(-1, keepdim=True).clamp(min=1e-9)
                probs = torch.zeros_like(probs).scatter_(-1, si, sp)
            if params.min_p and params.min_p > 0:
                thr = params.min_p * probs.max(dim=-1, keepdim=True).values
                probs = probs.masked_fill(probs < thr, 0.0)
                probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-9)
            nxt = torch.multinomial(probs, num_samples=1)
            tid = int(nxt.item())
            if tid == eos_id:
                break
            out_ids.append(tid)
            text = tok.decode(out_ids)
            # 兜底：万一词表里没有完整的回合标记，BPE 拼回来的碎片可能漏进气泡
            if "<|" in text or "|>" in text:
                text = text.split("<|")[0].strip()
                yield text
                break
            if text.count("\n") >= 8 and len(text) > 60:
                text = text.split("\n", 8)[0]
                break
            yield text
            # 准备下一步：优先走 KV 缓存增量步；超窗则滑窗重启
            if offset >= ctx - 1:
                win = torch.cat([prompt, torch.tensor(out_ids, dtype=torch.long).view(1, -1)], dim=1)[:, -(ctx - 8) :]
                logits, kvs = model(win, None)
                offset = win.shape[1]
            else:
                logits, kvs = model(nxt.view(1, 1), None, kvs, offset)
                offset += 1

    def build_prompt_ids_custom(self, history, user_text, turns_back: int) -> torch.Tensor:
        turns = [h for h in (history or [])[-int(turns_back) * 2 :] if h and h[1].strip()]
        parts: list[str] = []
        for role, content in turns:
            clean = str(content).replace(P.TURN_OPEN, "").replace(P.TURN_CLOSE, "").strip()
            if not clean:
                continue
            parts.append(P.user_turn(clean) if role == "user" else P.assistant_turn(clean))
        clean_q = str(user_text).replace(P.TURN_OPEN, "").replace(P.TURN_CLOSE, "").strip()
        parts.append(P.user_turn(clean_q))
        parts.append(P.ASSIST_OPEN)
        ids = self.tok.encode("".join(parts))
        return torch.tensor([ids], dtype=torch.long) if ids else torch.tensor([[PAD_IDX]], dtype=torch.long)

    def chat_once(self, history, user_text, params: GenParams, stop_cb=None) -> str:
        last = ""
        for chunk in self.generate_stream(history, user_text, params, stop_cb):
            last = chunk
        return last.strip() or "（这次没想好怎么回答，可以再问我一次，或者继续训练我）"


PAD_IDX = P.PAD_ID
GEN_HIST_DEFAULT = 4
