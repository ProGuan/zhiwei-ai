"""内核冒烟测试：分词 -> 训练 -> 保存 -> 载入 -> 生成。

运行：python tools/smoke_test.py [epochs]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import engine as E  # noqa: E402
from core import paths as P  # noqa: E402
from core import trainer as T  # noqa: E402


def main() -> int:
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    P.ensure_dirs()
    cfg = T.TrainConfig(model_name="smoke", size_preset="nano", epochs=epochs, batch_size=8, lr=8e-4)
    cfg = T.apply_preset(cfg)
    flag = T.InterruptFlag()

    def prog(d: dict):
        ph = d.get("phase")
        if ph == "log":
            print("   [" + "log] " + str(d.get("message")))
        elif ph == "step":
            print("   [step] epoch=" + str(d["epoch"]) + " step=" + str(d["step"]) + "/" +
                  str(d["total_steps"]) + " loss=" + str(d["loss"]) + " ppl=" + str(d.get("perplexity")) +
                  " tok/s=" + str(d["tok_per_sec"]) + " eta=" + str(d["eta"]) + "s")

    t0 = time.time()
    res = T.train(cfg, [P.SEED_CORPUS], prog, flag)
    print("训练耗时 " + str(round(time.time() - t0, 1)) + "s, 参数 " + str(res["params"]))

    eng = E.Engine()
    eng.load("smoke")
    print("模型信息: " + str(eng.info()))
    for q in ["你是谁", "你会做什么", "今天心情不好怎么办", "一二得几"]:
        ans = eng.chat_once([], q, E.GenParams(temperature=0.7, max_new_tokens=60))
        print("Q: " + q)
        print("A: " + ans.replace(chr(10), " / "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
