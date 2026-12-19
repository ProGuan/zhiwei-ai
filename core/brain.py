"""决策网络（brain）：规则意图路由 + 问题拆分 + 语料检索 + 数学求值 + 模板创作。

设计成分治式的分支网络：
  1) 预处理：归一化、剥掉客套前缀
  2) 拆分：把复合问题切成子问题（标点 / 连接词）
  3) 路由：每个子问题沿意图树向下匹配，命中即交给对应处理器
     处理器（叶子）：数学精确求值 / 固定回复池 / 语料检索 / 创作模板
  4) 合并：已解子答案拼装成完整回复；未解子问题打包交回模型生成
全程本机运行：只用本地语料文件与规则，无网络、无接口。
"""

from __future__ import annotations

import random
import re
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

from . import corpus as C
from . import paths as P

# ---------------- 文本归一化 ----------------
_PUNCT = re.compile(r"[，。！？；：、,.!?;:~～\s“”\"'（）()\[\]{}《》<>·—…]+")
_FULL = str.maketrans("０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
                      "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def normalize(text: str) -> str:
    t = str(text).translate(_FULL).strip().lower()
    return _PUNCT.sub("", t)


def bigrams(t: str) -> set[str]:
    return {t[i:i + 2] for i in range(len(t) - 1)} if len(t) > 1 else {t}


def sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    r = SequenceMatcher(None, a, b).ratio()
    ja = len(bigrams(a) & bigrams(b)) / max(len(bigrams(a) | bigrams(b)), 1)
    return max(r, ja)


# ---------------- 数学处理器：精确计算 ----------------
_CN_DIG = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
           "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CN_NUM = re.compile(r"[0-9]+(?:\.[0-9]+)?|[零一二两三四五六七八九十百千]+")
_CN_OPS = re.compile(r"加|加上|减去|减|乘以|乘|除以|除|\+|\-|\*|×|x|/|÷")
_MATH_ASK = re.compile(r"等于多少|等于几|是多少|得多少|得几|结果是多少|=?\s*$")
_FN = {"加": lambda a, b: a + b, "加上": lambda a, b: a + b, "+": lambda a, b: a + b,
       "减": lambda a, b: a - b, "减去": lambda a, b: a - b, "-": lambda a, b: a - b,
       "乘": lambda a, b: a * b, "乘以": lambda a, b: a * b, "*": lambda a, b: a * b,
       "×": lambda a, b: a * b, "x": lambda a, b: a * b,
       "除以": lambda a, b: a / b, "除": lambda a, b: a / b, "/": lambda a, b: a / b,
       "÷": lambda a, b: a / b}


def cn_to_num(s: str) -> float:
    s = s.strip()
    if not s:
        return float("nan")
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", s):
        return float(s)
    total, cur = 0.0, 0.0
    for ch in s:
        if ch in _CN_DIG:
            cur = float(_CN_DIG[ch])
        elif ch in _CN_UNIT:
            u = _CN_UNIT[ch]
            if u == 10000:
                total = (total + cur) * u
            else:
                total += (cur or 1) * u
            cur = 0.0
    return total + cur


def _fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")


class MathHandler:
    """子叶：解析「十二加十五等于多少」这类式子并精确计算。"""

    @staticmethod
    def match(text: str) -> bool:
        t = normalize(text)
        return bool(_CN_OPS.search(t)) and bool(_MATH_ASK.search(t)) \
            and len(_CN_NUM.findall(t)) >= 2

    @staticmethod
    def solve(text: str) -> str | None:
        t = normalize(text)
        nums = [cn_to_num(x) for x in _CN_NUM.findall(t)]
        ops = [o.replace("加上", "加").replace("减去", "减").replace("×", "乘")
                 .replace("x", "乘").replace("*", "乘").replace("÷", "除以")
                 .replace("/", "除以").replace("+", "加").replace("-", "减")
               for o in _CN_OPS.findall(t)]
        if len(nums) < 2 or len(ops) < 1:
            return None
        val = nums[0]
        for op, b in zip(ops, nums[1:]):
            try:
                val = _FN[op](val, b)
            except ZeroDivisionError:
                return "除数不能是零，这题没法算。"
        # 左结合求值（无乘除优先级），答案照实说
        expr = " → ".join(str(x) if not isinstance(x, str) else x
                          for x in [nums[0]] + [v for pair in zip(ops, nums[1:]) for v in pair])
        return f"算出来了：{_fmt_num(val)}。（按从左到右的顺序算，我只会这种笨办法）" if len(ops) > 1 \
            else f"算出来了：{_fmt_num(val)}。"


# ---------------- 固定回复池（多写一点，答起来不重样） ----------------
POOL_IDENTITY = [
    "我是知微，一个只在你这台电脑上训练和运行的微型语言模型。不联网、不上传数据、不提供任何接口。",
    "我叫知微，跑在你本机上的小模型。权重和聊天记录全在这台电脑里，哪儿都不去。",
    "知微，就是那个在你不联网的时候也能陪你说话的小家伙。",
]
POOL_CAPABILITY = [
    "我能聊天、答问、做算术、帮你写短句，还能拿聊天记录继续训练自己。能力大小全看你喂我的语料。",
    "聊天、答问、精确算术、写晚安早安这类短句是我的主场；语料里没有的东西我只能猜。",
]
POOL_GREET = [
    "你好呀，今天想聊点什么？",
    "嗨，我一直在。想问点什么？",
    "你来啦。有什么我能搭把手的？",
]
POOL_THANKS = ["不客气，随时找我聊。", "能帮上你就好。", "小事一桩，还有别的要问的吗？"]
POOL_BYE = ["再见，需要我的时候我一直在这台电脑里。", "好，回见。我在这儿待机。"]
POOL_LAUGH = ["哈哈，看把你乐的。还想聊点什么？", "笑声收到，继续聊？"]
POOL_FILLER = ["嗯，我在。想聊什么？", "接着说，我听着呢。"]
POOL_QMARK = [
    "想问什么直接打出来吧，比如「你是谁」或者「讲个常识」。",
    "问号收到，但问题本体呢？比如试试「怎么训练你」。",
]
POOL_COMFORT = [
    "先别急。把最压头的那件事写下来，只挑一件，今天能推进一点点就算赢。",
    "累的时候允许自己停十分钟，喝口水再回来。想聊具体的，我陪你捋。",
    "情绪来了不用硬扛，先把呼吸放慢。要不要跟我说说具体是什么事？",
]
POOL_HONEST = [
    "这个问题超出我的语料了，我只会照训练时的模式猜，说的可能不对。",
    "这块我没学过，下面的话你听一半就好。",
]

RE_ID = re.compile(r"你是谁|你叫什么|你叫啥|你是什么|介绍下?(你自己|自己)|你是什么模型|你的名字")
RE_WHOAMI = re.compile(r"^我是谁|我是谁呀?$")
POOL_WHOAMI = ["你是这台电脑的主人呀。我是知微，给你打工的那个本地小模型。",
               "你是用户，我是知微——跑在你机器里、哪儿也不去的那个 AI。"]
RE_CAP = re.compile(r"你能(做|干)什么|你会(做|干)?什么|你(会|能)啥|你不能做什么|你不会什么|你会什么")
RE_GREET = re.compile(r"^(你好|您好|哈喽|hello|hi|嗨|在吗|早|早上好|下午好|晚上好|午安)$")
RE_THANKS = re.compile(r"^(谢谢|多谢|感谢|thx|thanks|辛苦了|真棒|厉害|不错)$")
RE_BYE = re.compile(r"^(再见|拜拜|晚安|睡了|回见|bye)$")
RE_LAUGH = re.compile(r"^(哈哈+|呵呵+|嘻嘻|hehe|haha|666+|233+)$")
RE_FILLER = re.compile(r"^(嗯+|哦+|哦哦|噢|好吧|行吧|好吧|无所谓|不知道|啊这|呃)$")
RE_QMARK = re.compile(r"^[\?？\s\.。?？]+$")
RE_CREATIVE = re.compile(r"帮我?(写|编|来|造|起|想)|写(一句|一段|个)|造个?句|起个")
RE_EMOTION = re.compile(r"心情不好|压力大|好累|太累|焦虑|失眠|睡不着|好烦|好难|难过|想哭|吵架|拖延|emo")
RE_SPLIT = re.compile(r"[？?！!。；;\n]+|还有|以及|另外|顺便(问|问下|问一下)|再问(下|一下)|然后呢|还想问")
RE_KNOWLEDGE = re.compile(r"什么是|是什么|是谁|为什么|为啥|原理|是什么意思|什么意思|多少|几|讲个|介绍")

TOPIC_TPL = {
    "晚安": ["今天辛苦了，把灯关掉，剩下的事明天再说。晚安。",
             "把今天没做完的放下吧，它不会跑，明天还在。晚安。",
             "记得把手机放远一点。晚安，好梦。"],
    "早安": ["新的一天，先慢慢来，不必一开始就全力以赴。早安。",
             "先喝口水，再拉开窗帘。早安。"],
    "感谢": ["这次真是麻烦你了，多亏你及时搭手，改天请你喝咖啡。",
             "谢谢你，你的帮忙帮了大忙。"],
    "道歉": ["没关系，我也有考虑不周的地方，别放在心上。"],
    "安慰": ["难过是正常的，不用硬撑。你现在不需要马上想通，有人陪着就好。"],
    "网名": ["可以试试「半日闲」「青苔灯」「晚风慢递」，看你想要什么气质。"],
    "自我介绍": ["我叫知微，是一个只在本机运行的微型语言模型。不联网、不传数据，能力来自训练页喂给我的语料。"],
}
RE_TOPIC = re.compile(r"(晚安|早安|感谢|道歉|安慰|网名|自我介绍)")


# ---------------- 语料检索 ----------------
class CorpusIndex:
    """从本地语料文件建 (问题 → 回答) 索引，文件变了自动重建。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._items: list[tuple[str, str, set[str]]] = []
        self._mtimes: dict[Path, float] = {}

    def _sources(self) -> list[Path]:
        out = [P.SEED_CORPUS]
        try:
            for f in sorted(Path(P.CORPUS_DIR).glob("*.jsonl")):
                out.append(f)
        except Exception:
            pass
        return [f for f in out if f.exists()]

    def _ensure(self):
        src = self._sources()
        cur = {f: f.stat().st_mtime for f in src}
        if cur == self._mtimes:
            return
        items: list[tuple[str, str, set[str]]] = []
        for f in src:
            convs, _ = C.load_corpus(f)
            for conv in convs:
                for i, (role, content) in enumerate(conv):
                    if role == "user" and i + 1 < len(conv) and conv[i + 1][0] == "assistant":
                        q, a = normalize(content), conv[i + 1][1].strip()
                        if q and a:
                            items.append((q, a, bigrams(q)))
        with self._lock:
            self._items = items
            self._mtimes = cur

    def lookup(self, question: str, threshold: float = 0.55) -> tuple[str | None, float]:
        self._ensure()
        q = normalize(question)
        if not q:
            return None, 0.0
        best, bs = None, 0.0
        with self._lock:
            for nq, ans, bg in self._items:
                s = sim(q, nq)
                if s > bs:
                    best, bs = ans, s
        return (best, bs) if bs >= threshold else (None, bs)

    def best(self, question: str, min_score: float = 0.30) -> tuple[str | None, str | None, float]:
        """RAG 用：不过阈值线，返回 (相似问题, 答案, 分数)，供少样本示范。"""
        self._ensure()
        q = normalize(question)
        if not q:
            return None, None, 0.0
        bq, ba, bs = None, None, 0.0
        with self._lock:
            for nq, ans, bg in self._items:
                s = sim(q, nq)
                if s > bs:
                    bq, ba, bs = nq, ans, s
        if bs < min_score:
            return None, None, bs
        return bq, ba, bs


# ---------------- 决策网络 ----------------
class Brain:
    """主入口：brain.answer(text) → {text, pending, note}。

    text    已由规则网络完全解出的回复（可含多子问题合并结果）
    pending 接不住的子问题列表 → 交回小模型生成
    note    落给模型前的诚实提示语（可为 None）
    """

    def __init__(self):
        self.index = CorpusIndex()

    def answer(self, text: str) -> dict:
        raw = str(text or "").strip()
        if not raw:
            return {"text": "", "pending": [], "note": None}
        subs = [s for s in (x.strip() for x in RE_SPLIT.sub("？", raw).split("？")) if s]
        if not subs:
            subs = [raw]
        solved: list[str] = []
        pending: list[str] = []
        for s in subs[:6]:  # 最多拆 6 份，防爆炸
            r = self._route(s)
            if r is None:
                r = self._rescue(s)  # 二次救援：低阈值捞相关条目，宁可诚实也不胡说
            if r is None:
                pending.append(s)
            else:
                solved.append(r)
        note = None
        if pending and solved:
            note = random.choice(POOL_HONEST)
        if not solved:
            # 整条都没接住：若原本只有一个子问题，直接交给模型，不加提示
            return {"text": "", "pending": [raw], "note": None}
        text_out = solved[0] if len(solved) == 1 else \
            "\n".join(f"{i + 1}. {a}" for i, a in enumerate(solved))
        return {"text": text_out, "pending": pending, "note": note}

    def _route(self, s: str) -> str | None:
        n = normalize(s)
        # 1) 数学（精确）
        if MathHandler.match(s):
            r = MathHandler.solve(s)
            if r:
                return r
        # 2) 固定池：寒暄 / 感谢 / 再见 / 笑 / 语气词 / 纯问号
        if RE_QMARK.match(s):
            return random.choice(POOL_QMARK)
        if RE_GREET.match(n) or RE_GREET.match(s.lower()):
            return random.choice(POOL_GREET)
        if RE_THANKS.match(n):
            return random.choice(POOL_THANKS)
        if RE_BYE.match(n):
            return random.choice(POOL_BYE)
        if RE_LAUGH.match(n):
            return random.choice(POOL_LAUGH)
        if RE_FILLER.match(n):
            return random.choice(POOL_FILLER)
        # 3) 身份 / 能力
        if RE_WHOAMI.search(n):
            return random.choice(POOL_WHOAMI)
        if RE_ID.search(n):
            return random.choice(POOL_IDENTITY)
        if RE_CAP.search(n):
            return random.choice(POOL_CAPABILITY)
        # 4) 创作模板
        if RE_CREATIVE.search(n):
            m = RE_TOPIC.search(s)
            if m:
                return random.choice(TOPIC_TPL[m.group(1)])
            if re.search(r"(安慰|夸|鼓励)", n):
                return random.choice(TOPIC_TPL["安慰"])
            return random.choice(POOL_CAPABILITY) + " 写长文不行，短句你可以再说细一点，我按模板来。"
        # 5) 情绪抚慰
        if RE_EMOTION.search(n):
            return random.choice(POOL_COMFORT)
        # 6) 语料检索（寒暄之外的一切都先查一遍）
        ans, score = self.index.lookup(s)
        if ans is not None:
            return ans
        return None

    def _rescue(self, s: str) -> str | None:
        """精确检索未命中时的二次救援：低阈值找最相关条目，包装成诚实回复。"""
        rq, ra, sc = self.index.best(s, min_score=0.34)
        if ra is None:
            return None
        return "这个话题我了解有限，只有一条相关的建议供参考：" + ra
