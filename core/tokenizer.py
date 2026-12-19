"""自实现分词器 v2：混合字节级 BPE（BBPE）。

按《从词元到概率》§1 的字节级思想重建：
- 预切分不变：中文（按连续段）、英文整词、数字逐位、空白成组、回合标记哨兵隔离；
- 词表基础层 = 256 个 UTF-8 字节 + 语料中的 CJK 单字（中文按字保留，保住小语料的序列效率）；
- 一切非 CJK 字符（生僻字、拉丁扩展、emoji、古怪符号）一律落到 UTF-8 字节编码，
  因此理论上不存在无法编码的文本 —— [UNK] 在 v2 中成为死符号；
- BPE 合并只在「同类」符号间发生：字节与字节合（学英文词/高频字节序列），
  汉字与汉字合（学高频双字词），绝不跨类，避免解码歧义。

token 分类（解码用，无需落盘）：字符串全部字符 < U+0100 → 字节 token（latin-1 还原
字节后按 UTF-8 解码）；否则是文本 token（CJK 合并词/单字）；命中 SPECIAL_TOKENS → 结构标记。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from . import paths as P

_TOKEN_SPLIT = "|".join(
    [
        r"<\|im_start\|>",
        r"<\|im_end\|>",
        r"\[PAD\]",
        r"\[EOS\]",
        r"\[UNK\]",
        # CJK 连续段整体成词，段内汉字之间可以学高频双字/三字合并
        r"[\u4e00-\u9fff\u3400-\u4dbf]+",
        r"[A-Za-z]+",
        r"[0-9]",
        r"[\U0001F300-\U0001FAFF\u2600-\u27BF]+",
        r"[ \t\u3000]+",
        r"\n+",
        r"[^\sA-Za-z0-9一-鿿㐀-䶿\U0001F300-\U0001FAFF\u2600-\u27BF]+",
    ]
)
_PATTERN = re.compile("(" + _TOKEN_SPLIT + ")")
_WS_SPLIT = re.compile(r"(\n+|[ \t\u3000]+)")

MAX_MERGE_LEN = 18
_LATIN = "latin-1"


def _mark_guard(text: str) -> str:
    g = "\ue000"
    t = text.replace(P.TURN_OPEN, g + P.TURN_OPEN + g)
    t = t.replace(P.TURN_CLOSE, g + P.TURN_CLOSE + g)
    return t


def pre_tokenize(text: str, guard_marks: bool = False) -> list[str]:
    if not guard_marks:
        return [s for s in _PATTERN.findall(text) if s]
    G = "\ue000"
    parts = _mark_guard(text).split(G)
    out: list[str] = []
    for i, seg in enumerate(parts):
        if i % 2 == 1:
            out.append(P.TURN_OPEN if P.TURN_OPEN in seg else P.TURN_CLOSE)
        elif seg:
            out.extend(s for s in _PATTERN.findall(seg) if s)
    return out


def word_symbols(tok: str) -> tuple[list[str], str]:
    """pretoken → 基础符号序列 与 类型（sp=结构标记 / ch=CJK 字 / bt=字节）。"""
    if tok in P.SPECIAL_TOKENS:
        return [tok], "sp"
    if all(ord(c) > 0xFF for c in tok):
        return list(tok), "ch"
    return list(tok.encode("utf-8").decode(_LATIN)), "bt"


class BPETokenizer:
    def __init__(self, vocab_size: int = 4000):
        self.vocab_size = int(vocab_size)
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}
        self.id2tok: list[str] = []
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        self.cache: dict[str, list[str]] = {}
        self.trained = False

    # ---------- 词表构建 ----------
    def train(self, texts: list[str], log=print) -> None:
        self.id2tok = list(P.SPECIAL_TOKENS)
        self.vocab = {t: i for i, t in enumerate(self.id2tok)}

        # 256 个字节无条件入表 —— 任何 UTF-8 文本都可编码，永不 UNK
        for i in range(256):
            ch = bytes([i]).decode(_LATIN)
            self.vocab[ch] = len(self.id2tok)
            self.id2tok.append(ch)

        # CJK 单字按语料频次入表（受 vocab_size 约束）
        chars: Counter = Counter()
        for t in texts:
            for tok in pre_tokenize(t, guard_marks=True):
                if tok not in P.SPECIAL_TOKENS and all(ord(c) > 0xFF for c in tok):
                    chars.update(tok)
        budget = self.vocab_size - len(self.id2tok)
        for ch, _ in chars.most_common():
            if budget <= 0:
                break
            self.vocab[ch] = len(self.id2tok)
            self.id2tok.append(ch)
            budget -= 1

        # BPE 合并：每个 pretoken 独立成词，只在同类符号内合并
        words: list[list[str]] = []
        for t in texts:
            for tok in pre_tokenize(t, guard_marks=True):
                syms, kind = word_symbols(tok)
                if kind == "sp" or len(syms) < 1:
                    continue  # 结构标记不参与合并
                if all(s in self.vocab for s in syms) and len(syms) == 1:
                    continue  # 整词已是单 token，无需合并
                words.append(syms)

        pairs = self._pair_freq(words)
        self.merges = []
        while len(self.id2tok) < self.vocab_size and pairs:
            best = max(pairs, key=lambda k: pairs[k])
            if pairs[best] < 2:
                break
            a, b = best
            new = a + b
            if len(new) > MAX_MERGE_LEN:
                del pairs[best]
                continue
            self.merges.append(best)
            self.bpe_ranks[best] = len(self.merges) - 1
            self.vocab[new] = len(self.id2tok)
            self.id2tok.append(new)
            words = self._merge_word(words, a, b)
            pairs = self._pair_freq(words)
            log("词表增长 -> " + str(len(self.id2tok)))

        self.trained = True
        self.vocab_size = len(self.id2tok)
        self.cache.clear()

    @staticmethod
    def _pair_freq(words: list[list[str]]) -> Counter:
        pairs: Counter = Counter()
        for w in words:
            for i in range(len(w) - 1):
                pairs[(w[i], w[i + 1])] += 1
        return pairs

    @staticmethod
    def _merge_word(words: list[list[str]], a: str, b: str) -> list[list[str]]:
        out = []
        new = a + b
        for w in words:
            nw: list[str] = []
            i = 0
            n = len(w)
            while i < n:
                if i < n - 1 and w[i] == a and w[i + 1] == b:
                    nw.append(new)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            out.append(nw)
        return out

    # ---------- 编码 ----------
    def _bpe(self, syms: list[str]) -> list[str]:
        word = list(syms)
        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            ranks = [(self.bpe_ranks.get(p, 1 << 30), idx) for idx, p in enumerate(pairs)]
            best_rank, _ = min(ranks, key=lambda x: (x[0], x[1]))
            if best_rank >= (1 << 30):
                break
            a, b = self.merges[best_rank]
            merged: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == a and word[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        return word

    def encode(self, text: str, allowed_special: bool = True) -> list[int]:
        ids: list[int] = []
        guard = allowed_special and (P.TURN_OPEN in text or P.TURN_CLOSE in text)
        for tok in pre_tokenize(text, guard_marks=guard):
            # 直连词表仅限三类：结构标记、纯 ASCII、CJK（> U+00FF）。
            # Latin-1 区（0x80~0xFF）的文本字符绝不直连——它们和字节 token 同形，
            # 直连会把「文本字符」错当成「单字节」编码，解码还原 UTF-8 时出错。
            if tok in self.vocab and (
                tok in P.SPECIAL_TOKENS
                or all(ord(c) > 0xFF for c in tok)
                or all(ord(c) < 0x80 for c in tok)
            ):
                if not allowed_special and tok in P.SPECIAL_TOKENS:
                    continue
                ids.append(self.vocab[tok])
                continue
            syms, kind = word_symbols(tok)
            if kind == "sp":
                continue
            # 未知 CJK 字（不在词表）→ 退化成它的 UTF-8 字节
            if kind == "ch":
                seq: list[str] = []
                for ch in syms:
                    if ch in self.vocab:
                        seq.append(ch)
                    else:
                        seq.extend(ch.encode("utf-8").decode(_LATIN))
            else:
                seq = syms
            for s in self._bpe(seq):
                ids.append(self.vocab[s])
        return ids

    # ---------- 解码 ----------
    def _to_units(self, toks: list[str]) -> list[str]:
        """把 token 串转成解码单元：字节 token 先攒缓冲，按 UTF-8 还原，
        再按空白切分，让 role 词 / 结构空白保持独立单元。"""
        units: list[str] = []
        buf = ""
        for t in toks:
            if t in P.SPECIAL_TOKENS:
                if buf:
                    units.extend(self._flush(buf))
                    buf = ""
                units.append(t)
            elif all(ord(c) < 0x100 for c in t):
                buf += t
            else:
                if buf:
                    units.extend(self._flush(buf))
                    buf = ""
                units.append(t)
        if buf:
            units.extend(self._flush(buf))
        return units

    @staticmethod
    def _flush(buf: str) -> list[str]:
        text = buf.encode(_LATIN).decode("utf-8", errors="replace")
        return [s for s in _WS_SPLIT.split(text) if s]

    @staticmethod
    def _is_ws(t: str) -> bool:
        return t != "" and not t.strip()

    def decode(self, ids: list[int], from_last_assistant: bool = True) -> str:
        """还原「最后一轮助手回答」的正文。

        流形如：im_start user \\n 问 \\n im_end assistant \\n 答 \\n …
        从最后一个 assistant 回合开始解；吞掉 role 词与结构性空白；
        遇到 im_end / EOS / 下一个 im_start / 新 role 词即截断。
        """
        toks = [self.id2tok[i] for i in ids
                if i is not None and 0 <= i < len(self.id2tok)]
        units = self._to_units(toks)

        start = 0
        if from_last_assistant:
            for idx in range(len(units) - 1, -1, -1):
                if units[idx] == P.TURN_OPEN and idx + 1 < len(units) and units[idx + 1] == "assistant":
                    start = idx
                    break

        out: list[str] = []
        pending = 0  # 2=刚见 im_start 待吞 role；1=待吞一个结构性空白
        for t in units[start:]:
            if t == P.PAD:
                continue
            if out and t in ("user", "assistant", "system"):
                break
            if t == P.TURN_CLOSE:
                break
            if t == P.EOS:
                break
            if t == P.TURN_OPEN:
                if out:
                    break
                pending = 2
                continue
            if pending:
                if pending == 2 and t in ("user", "assistant", "system"):
                    pending = 1
                    continue
                if self._is_ws(t):
                    pending -= 1
                    continue
                pending = 0
            out.append(t)
        return "".join(out).strip()

    def decode_all(self, ids: list[int]) -> str:
        return self.decode(ids, from_last_assistant=False)

    # ---------- 持久化 ----------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {
            "version": 2,
            "vocab_size": self.vocab_size,
            "id2tok": self.id2tok,
            "merges": [[a, b] for a, b in self.merges],
        }
        path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        tk = cls(vocab_size=obj.get("vocab_size", 0))
        tk.id2tok = obj["id2tok"]
        tk.vocab = {t: i for i, t in enumerate(tk.id2tok)}
        tk.merges = [tuple(m) for m in obj.get("merges", [])]
        tk.bpe_ranks = {p: i for i, p in enumerate(tk.merges)}
        tk.vocab_size = len(tk.id2tok)
        tk.trained = True
        tk.cache.clear()
        return tk

    def __len__(self) -> int:
        return len(self.id2tok)
