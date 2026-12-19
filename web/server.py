"""知微 Web 版 · 本地服务器。

复用与桌面版完全相同的内核与决策网络（core.engine + core.brain 三层管线），
FastAPI 只做壳：静态聊天页 + 本机 JSON 接口。仅监听 127.0.0.1，不对局域网开放。

启动：`.venv\\Scripts\\python.exe -X utf8 web\\server.py` 或双击 启动知微网页版.bat
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from core import engine as E
from core import paths as P
from core import store as S
from core import trainer as T

app = FastAPI(title="ZhiWei AI Web", docs_url=None, redoc_url=None)

eng = E.Engine()
_lock = threading.Lock()          # 生成/训练互斥
_state = {"training": False, "log": [], "flag": None}


def _sources() -> list[str]:
    out = []
    for p in (P.SEED_CORPUS,
              P.CORPUS_DIR / "ai_basics.jsonl",
              P.CORPUS_DIR / "life_qa.jsonl",
              P.USER_CORPUS):
        if Path(p).exists():
            out.append(str(p))
    return out


@app.on_event("startup")
def _startup():
    P.ensure_dirs()
    if eng.model_exists(P.DEFAULT_MODEL):
        try:
            eng.load(P.DEFAULT_MODEL)
        except Exception:
            traceback.print_exc()


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "static" / "index.html")


@app.get("/api/status")
def status():
    convs = S.list_conversations()
    return {"model": eng.info(), "conversations": len(convs),
            "sources": len(_sources())}


@app.get("/api/conversations")
def conversations():
    return S.list_conversations()


class ChatIn(BaseModel):
    text: str
    conv_id: int | None = None


@app.post("/api/chat")
def chat(inp: ChatIn):
    text = (inp.text or "").strip()
    if not text:
        return JSONResponse({"error": "empty"}, status_code=400)
    cid = inp.conv_id or S.create_conversation(model=P.DEFAULT_MODEL)
    history = [(m["role"], m["content"]) for m in S.get_messages(cid)]
    t0 = time.time()

    with _lock:
        # 与桌面版 GenWorker.run 完全一致的三层管线
        answer = _respond(history, text)
    S.add_message(cid, "user", text)
    S.add_message(cid, "assistant", answer, model=P.DEFAULT_MODEL)
    return {"answer": answer, "conv_id": cid, "seconds": round(time.time() - t0, 2)}


def _respond(history, text: str) -> str:
    try:
        res = eng.brain.answer(text)
    except Exception:
        traceback.print_exc()
        res = None
    if res is not None and res.get("text") and not res.get("pending"):
        return res["text"]
    if res is not None and res.get("text") and res.get("pending"):
        prefix = res["text"] + "\n"
        if res.get("note"):
            prefix += res["note"] + "\n"
        q = "；".join(res["pending"])
        return (prefix + _generate([], q, prefix=prefix)).strip()
    rag_hist = list(history)
    note = ""
    try:
        rag_q, rag_a, score = eng.brain.index.best(text)
        if rag_q and score < 0.55:
            rag_hist += [("user", rag_q), ("assistant", rag_a)]
        if score < 0.35:
            note = "这块我没学过，凭学到的模式猜一句，未必对："
    except Exception:
        pass
    ans = _generate(rag_hist, text, prefix=note)
    if not ans.strip():
        ans = _generate([], text)
    return (note + ans.strip()) if ans.strip() else \
        "（这次没组织出回答，可以换个问法，或者去训练页再练一会儿）"


def _generate(history, text: str, prefix: str = "") -> str:
    params = E.GenParams()
    last = ""
    for last in eng.generate_stream(history, text, params):
        pass
    return (prefix + last).strip() if prefix else last


@app.get("/api/history/{cid}")
def history(cid: int):
    return S.get_messages(cid)


class TrainIn(BaseModel):
    size: str = "medium"
    epochs: int = 0          # 0 = 用预设默认值


@app.post("/api/train")
def train(inp: TrainIn):
    if _state["training"]:
        return {"started": False, "msg": "已有训练在进行"}
    cfg = T.TrainConfig()
    cfg.model_name = P.DEFAULT_MODEL
    cfg.size_preset = inp.size
    if inp.epochs > 0:
        cfg.epochs = inp.epochs
    src = _sources()
    if not src:
        return {"started": False, "msg": "没有可用语料"}
    flag = T.InterruptFlag()
    _state.update(training=True, log=[], flag=flag)

    def progress(info):
        if isinstance(info, dict):
            line = info.get("msg") or str(info)
            if info.get("step"):
                line = f"step {info['step']}  loss={info.get('loss', '-')}"
            _state["log"].append(line)

    def job():
        try:
            res = T.train(cfg, src, progress, flag, 0)
            _state["log"].append(
                f"[OK] 训练完成 steps={res.get('steps', '?')} loss={res.get('final_loss', '?')}")
            eng.refresh_after_training()
            _state["log"].append("[OK] 模型已热载，可以继续聊")
        except Exception as exc:
            traceback.print_exc()
            _state["log"].append(f"[ERR] {exc}")
        finally:
            _state["training"] = False

    threading.Thread(target=job, daemon=True).start()
    return {"started": True, "size": cfg.size_preset, "epochs": cfg.epochs,
            "sources": len(src)}


@app.get("/api/train/status")
def train_status():
    return {"running": _state["training"], "log": _state["log"][-40:]}


@app.post("/api/train/stop")
def train_stop():
    if _state.get("flag"):
        _state["flag"].stop()
        return {"stopped": True}
    return {"stopped": False}


def main() -> None:
    port = 8765
    url = f"http://127.0.0.1:{port}"
    print(f"知微 Web 版：{url}  (Ctrl+C 停止，关掉窗口即退出)")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
