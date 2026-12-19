"""后台线程：训练与生成都不阻塞界面。"""

from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal

from core import engine as E
from core import paths as P
from core import trainer as T


class TrainWorker(QThread):
    progress = Signal(dict)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, cfg: T.TrainConfig, sources, flag: T.InterruptFlag, threads: int = 0):
        super().__init__()
        self.cfg = cfg
        self.sources = sources
        self.flag = flag
        self.threads = threads

    def run(self):
        try:
            res = T.train(self.cfg, self.sources, self.progress.emit, self.flag, self.threads)
            res["stopped"] = self.flag.stopped
            self.done.emit(res)
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))


class GenWorker(QThread):
    chunk = Signal(str)
    done = Signal(str, float)
    failed = Signal(str)

    def __init__(self, engine: E.Engine, history, text: str, params: E.GenParams):
        super().__init__()
        self.engine = engine
        self.history = history
        self.text = text
        self.params = params
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        import time

        t0 = time.time()
        try:
            # 第一层：决策网络（规则/检索/算术/模板），全程本机、毫秒级
            res = None
            try:
                res = self.engine.brain.answer(self.text)
            except Exception:
                traceback.print_exc()
                res = None
            if res is not None and res.get("text") and not res.get("pending"):
                full = res["text"]
                self._typewriter(full)
                self.done.emit(full, time.time() - t0)
                return
            if res is not None and res.get("text") and res.get("pending"):
                # 第二层：规则答了一部分，剩下的交模型补齐
                prefix = res["text"] + "\n"
                if res.get("note"):
                    prefix += res["note"] + "\n"
                q = "；".join(res["pending"])
                model_part = self._generate([], t0, prefix=prefix, text_override=q)
                final = (prefix + model_part).strip()
                self.done.emit(final, time.time() - t0)
                return
            # 第三层：RAG 少样本示范 + 模型生成（带历史），空回复丢历史重试。
            # 上下文学习：把语料里最相近的一对问答塞进上下文当示范，
            # 注意力会把示例的模式路由进生成（文章 §8）。
            rag_hist = list(self.history)
            note = ""
            try:
                rag_q, rag_a, score = self.engine.brain.index.best(self.text)
                if rag_q and score < 0.55:
                    rag_hist.append(("user", rag_q))
                    rag_hist.append(("assistant", rag_a))
                if score < 0.35:
                    note = "这块我没学过，凭学到的模式猜一句，未必对："
            except Exception:
                pass
            ans = self._generate(rag_hist, t0, prefix=note)
            if not ans.strip():
                ans = self._generate([], t0)
            ans = (note + ans.strip()) if ans.strip() else \
                "（这次没组织出回答，可以换个问法，或者再训练一会儿）"
            self.done.emit(ans, time.time() - t0)
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))

    def _typewriter(self, text: str):
        """规则网络的答案是现成的，按打字机节奏吐出来。"""
        import time

        shown = ""
        for ch in text:
            if self._stop:
                break
            shown += ch
            if len(shown) % 3 == 0 or ch == "\n":
                self.chunk.emit(shown)
                time.sleep(0.012)
        self.chunk.emit(shown or text)

    def _generate(self, history: list, t0: float, prefix: str = "",
                  text_override: str | None = None) -> str:
        last = ""
        q = text_override if text_override is not None else self.text
        for i, last in enumerate(self.engine.generate_stream(history, q, self.params,
                                                             lambda: self._stop)):
            if self._stop:
                break
            if i % 2 == 0:
                self.chunk.emit((prefix + last).strip() if prefix else last)
        self.chunk.emit((prefix + last).strip() if prefix else last)
        return last
