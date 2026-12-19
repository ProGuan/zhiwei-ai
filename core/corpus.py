"""语料读写。支持 jsonl / json / txt 三种本机文件格式，全部离线解析。

统一后的内部结构：Conversations = list[list[[role, content]]]
兼容输入格式：
  1) {"messages": [{"role": "user", "content": "..."}, ...]}
  2) {"q": "...", "a": "..."}  /  {"question": ..., "answer": ...} / {"instruction", "output"}
  3) {"text": "..."}                     —— 纯知识文本，自动包成单轮 assistant
  4) 纯文本，按 "问：/答：" 或 "Q:/A:" 交替切分
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import paths as P

Role = str
Conversation = list[tuple[Role, str]]
Conversations = list[Conversation]

_QKEYS = ("q", "question", "instruction", "input", "prompt", "用户", "human")
_AKEYS = ("a", "answer", "output", "response", "completion", "助手", "bot", "gpt")

_LINE_SPLIT = re.compile(chr(10) + "+")
_PAIR_RE = re.compile(
    r"^(?:问|用户|Q|question|user|人)\s*[:：]\s*(.+)$",
    re.IGNORECASE,
)
_ANS_RE = re.compile(
    r"^(?:答|助手|A|answer|assistant|AI|ai)\s*[:：]\s*(.+)$",
    re.IGNORECASE,
)


def normalize_turns(obj) -> Conversation | None:
    """把一条记录标准化成 [(role, content), ...]，不合法返回 None。"""
    if not isinstance(obj, dict):
        return None
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        conv: Conversation = []
        for m in msgs:
            if isinstance(m, str):
                continue
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).lower().strip()
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if role in ("user", "human", "用户"):
                conv.append(("user", content))
            elif role in ("assistant", "bot", "ai", "助手"):
                conv.append(("assistant", content))
        if any(r == "assistant" for r, _ in conv):
            return conv
        return None

    for qk in _QKEYS:
        if qk in obj:
            for ak in _AKEYS:
                if ak in obj:
                    q = str(obj[qk]).strip()
                    a = str(obj[ak]).strip()
                    if q and a:
                        return [("user", q), ("assistant", a)]
    return None


def conv_from_plain(text: str) -> Conversation | None:
    """按 问：/答： 交替解析纯文本。"""
    conv: Conversation = []
    cur_role = None
    buf: list[str] = []

    def flush():
        nonlocal buf, cur_role
        body = chr(10).join(buf).strip()
        if cur_role and body:
            conv.append((cur_role, body))
        buf = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        mq = _PAIR_RE.match(line)
        ma = _ANS_RE.match(line)
        if mq:
            flush()
            cur_role = "user"
            buf.append(mq.group(1).strip())
        elif ma:
            flush()
            cur_role = "assistant"
            buf.append(ma.group(1).strip())
        elif cur_role:
            buf.append(line)
    flush()
    if any(r == "assistant" for r, _ in conv):
        return conv
    return None


def load_corpus(path: str | Path) -> tuple[Conversations, list[str]]:
    """返回 (语料, 错误列表)。"""
    path = Path(path)
    convs: Conversations = []
    errors: list[str] = []
    if not path.exists():
        return convs, ["文件不存在: " + str(path)]

    raw = path.read_text(encoding="utf-8", errors="ignore")
    suffix = path.suffix.lower()

    if suffix in (".jsonl", ".jsonl8", ".ndjson"):
        for i, line in enumerate(_LINE_SPLIT.split(raw), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as exc:
                errors.append("第" + str(i) + "行 JSON 解析失败: " + str(exc))
                continue
            conv = normalize_turns(obj)
            if conv:
                convs.append(conv)
            else:
                errors.append("第" + str(i) + "行格式不受支持（需要 messages 或 q/a 字段）")
    elif suffix == ".json":
        try:
            data = json.loads(raw)
        except Exception as exc:
            return convs, ["JSON 解析失败: " + str(exc)]
        if isinstance(data, dict):
            data = data.get("data") or data.get("conversations") or data.get("items") or []
        if isinstance(data, list):
            for i, obj in enumerate(data, 1):
                if isinstance(obj, str):
                    conv = conv_from_plain(obj)
                else:
                    conv = normalize_turns(obj)
                if conv:
                    convs.append(conv)
                else:
                    errors.append("第" + str(i) + "条记录无法解析")
    else:
        block = ""
        for chunk in raw.split(chr(10) + chr(10)):
            block = chunk
            conv = conv_from_plain(block)
            if conv:
                convs.append(conv)
        if not convs:
            for line in _LINE_SPLIT.split(raw):
                if line.strip():
                    convs.append([("assistant", line.strip())])

    return convs, errors


def dedupe(convs: Conversations) -> tuple[Conversations, int]:
    seen = set()
    out: Conversations = []
    for c in convs:
        key = json.dumps(c, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out, len(convs) - len(out)


def merge_convs(a: Conversations, b: Conversations) -> Conversations:
    merged = list(a)
    merged.extend(b)
    return merged


def save_corpus(convs: Conversations, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in convs:
            f.write(json.dumps({"messages": [{"role": r, "content": t} for r, t in c]}, ensure_ascii=False) + chr(10))


def sample_text(conv: Conversation) -> str:
    """转成 ChatML 训练文本。"""
    parts: list[str] = []
    for role, content in conv:
        content = content.replace(P.TURN_OPEN, "").replace(P.TURN_CLOSE, "").strip()
        if not content:
            continue
        if role == "user":
            parts.append(P.user_turn(content))
        else:
            parts.append(P.assistant_turn(content))
    return "".join(parts)


def stats(convs: Conversations) -> dict:
    turns = sum(len(c) for c in convs)
    chars = sum(len(t) for c in convs for _, t in c)
    return {
        "conversations": len(convs),
        "turns": turns,
        "chars": chars,
        "avg_answer_len": round(chars / max(turns, 1), 1),
    }
