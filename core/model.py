"""微型 GPT v2：RoPE 旋转位置编码 + KV 缓存（按《从词元到概率》§2/§3 重建）。

相对 v1 的变化：
- 去掉可学习的绝对位置嵌入，改为 RoPE：对每层的 q/k 施加与位置相关的旋转，
  旋转后内积只依赖相对位置（q_i^T R_{j-i} k_j），天然支持 KV 缓存与外推；
- 注意力支持增量缓存：流式生成时每步只前向 1 个 token，历史 K/V 直接复用，
  计算量从 O(n²/步) 降到 O(n/步)；
- 因果性：全序列前向用 is_causal=True；带缓存的单步前向可见全部历史（无需掩码）。
其余不变：RMSNorm / GELU / 权重绑定 / 纯 CPU。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4000
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 192
    block_size: int = 192
    dropout: float = 0.0
    rope_theta: float = 10000.0
    meta: dict = field(default_factory=dict)

    def save(self, path) -> None:
        import json
        from pathlib import Path

        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "GPTConfig":
        import json
        from pathlib import Path

        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d.pop("rope", None)  # 兼容旧配置文件里的遗留字段
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = 1e-5

    def forward(self, x):
        scale = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * scale * self.weight


_ROPE_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _rope_tables(d_head: int, seq_len: int, device: str, theta: float):
    """预计算 cos/sin 表：cos/sin[pos] 是 (d_head,) 向量。"""
    key = (d_head, seq_len, device)
    hit = _ROPE_CACHE.get(key)
    if hit is not None:
        return hit
    inv = 1.0 / (theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
    pos = torch.arange(seq_len, dtype=torch.float32)
    ang = pos[:, None] * inv[None, :]              # (seq_len, d_head/2)
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1)  # (seq_len, d_head)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1)
    tables = (cos, sin)
    if len(_ROPE_CACHE) > 16:
        _ROPE_CACHE.clear()
    _ROPE_CACHE[key] = tables
    return tables


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (b, h, t, d_head)，cos/sin: (t, d_head)。旋转配对：[x0..dk/2, x'dk/2..]"""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return torch.cat([x1 * c[..., :d2] - x2 * s[..., :d2],
                      x1 * s[..., :d2] + x2 * c[..., :d2]], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.d_head = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.rope_theta = cfg.rope_theta

    def forward(self, x, past_kv=None, start_pos: int = 0):
        b, t, e = x.shape
        q, k, v = self.qkv(x).split(e, dim=2)
        q = q.view(b, t, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.d_head).transpose(1, 2)

        dev = x.device
        cos, sin = _rope_tables(self.d_head, t + start_pos, str(dev), self.rope_theta)
        cos, sin = cos[start_pos:start_pos + t].to(dev), sin[start_pos:start_pos + t].to(dev)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        kv = (k, v)

        if t > 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.drop.p if self.training else 0.0)
        else:
            # 单 token 增量步：query 可见全部缓存与自身
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(b, t, e)
        return self.proj(y), kv


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = 4 * cfg.n_embd
        self.fc = nn.Linear(cfg.n_embd, hidden)
        self.proj = nn.Linear(hidden, cfg.n_embd)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, past_kv=None, start_pos: int = 0):
        a, kv = self.attn(self.ln1(x), past_kv, start_pos)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, kv


class MicroGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # 权重绑定，省一半参数，小模型效果更好
        self.head.weight = self.tok_emb.weight
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, past_kvs=None, start_pos: int = 0):
        """训练路径：forward(idx, targets) → (logits, loss)
        推理路径：forward(idx, None, past_kvs, start_pos) → (logits, kvs)"""
        b, t = idx.shape
        total = start_pos + t
        assert total <= self.cfg.block_size, \
            "上下文长度 " + str(total) + " 超过 block_size " + str(self.cfg.block_size)
        x = self.drop(self.tok_emb(idx))
        kvs: list = []
        for i, blk in enumerate(self.blocks):
            pk = past_kvs[i] if past_kvs is not None else None
            x, kv = blk(x, pk, start_pos)
            kvs.append(kv)
        x = self.ln_f(x)
        logits = self.head(x)
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
            return logits, loss
        return logits, kvs

    def num_params(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        # 去掉绑定重复计算
        return total - self.cfg.vocab_size * self.cfg.n_embd

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40, top_p=0.9,
                 min_p=0.0, eos_id=1, ban_ids=None, stop_cb=None):
        """KV 缓存版生成。"""
        self.eval()
        ban_ids = ban_ids or []
        ctx = self.cfg.block_size
        if idx.shape[1] >= ctx:
            idx = idx[:, -(ctx - 8):]
        logits, kvs = self.forward(idx, None)
        offset = idx.shape[1]
        out = idx
        for _ in range(max_new_tokens):
            logits[:, -1, :] = logits[:, -1, :] / max(temperature, 1e-4)
            for bid in ban_ids:
                logits[:, -1, bid] = float("-inf")
            nxt = self._sample(logits[:, -1, :], top_k, top_p, min_p)
            tok = int(nxt.item())
            if tok == eos_id:
                break
            out = torch.cat([out, nxt.view(1, 1)], dim=1)
            if stop_cb is not None and stop_cb():
                break
            if offset >= ctx - 1:
                win = out[:, -(ctx - 8):]
                logits, kvs = self.forward(win, None)
                offset = win.shape[1]
            else:
                logits, kvs = self.forward(nxt.view(1, 1), None, kvs, offset)
                offset += 1
        return out

    @staticmethod
    def _sample(logits, top_k, top_p, min_p) -> torch.Tensor:
        if top_k:
            k = min(top_k, logits.size(-1))
            thr = torch.topk(logits, k).values[:, -1].unsqueeze(-1)
            logits = logits.masked_fill(logits < thr, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        if top_p and top_p < 1.0:
            sp, si = torch.sort(probs, dim=-1, descending=True)
            cum = torch.cumsum(sp, dim=-1)
            keep = cum - sp <= top_p
            sp = sp * keep
            sp = sp / sp.sum(-1, keepdim=True).clamp(min=1e-9)
            probs = torch.zeros_like(probs).scatter_(-1, si, sp)
        if min_p and min_p > 0:
            thr = min_p * probs.max(dim=-1, keepdim=True).values
            probs = probs.masked_fill(probs < thr, 0.0)
            probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-9)
        return torch.multinomial(probs, num_samples=1)
