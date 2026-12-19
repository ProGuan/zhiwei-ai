"""纯标准库自检：分词器 + 语料解析 + 模板拼接，不需要 torch/numpy。

运行：python tools/check_offline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import corpus as CO  # noqa: E402
from core import paths as P  # noqa: E402
from core import store as S  # noqa: E402
from core.tokenizer import BPETokenizer, pre_tokenize  # noqa: E402


def main() -> int:
    ok = True
    P.ensure_dirs()
    print("=" * 58)
    print("1) 语料解析")
    convs, errs = CO.load_corpus(P.SEED_CORPUS)
    st = CO.stats(convs)
    print("   解析组数 " + str(st["conversations"]) + " / 轮次 " + str(st["turns"]) + " / 字数 " + str(st["chars"]))
    print("   平均回答长度 " + str(st["avg_answer_len"]) + " 字，解析错误 " + str(len(errs)) + " 条")
    multi = [c for c in convs if len(c) > 2]
    print("   多轮对话组数 " + str(len(multi)))
    if st["conversations"] < 200 or errs:
        ok = False
        print("   !! 语料数量或解析错误异常")

    print("2) ChatML 模板")
    sample = convs[0]
    txt = CO.sample_text(sample)
    vis = txt.replace(chr(10), "⏎")
    print("   " + vis[:110])
    n_open = txt.count(P.TURN_OPEN)
    n_close = txt.count(P.TURN_CLOSE)
    print("   标记成对：" + str(n_open) + " / " + str(n_close) + ("  OK" if n_open == n_close else "  !!"))
    if n_open != n_close:
        ok = False

    print("3) 预切分（v2：中文按连续段，段内学双字词合并）")
    t = "你好 hello 2026！😀 "
    toks = pre_tokenize(t)
    print("   " + repr(toks))
    if toks[0] != "你好":
        ok = False
        print("   !! 中文未按连续段切分")

    print("4) BPE 训练")
    texts = [CO.sample_text(c) for c in convs]
    tk = BPETokenizer(vocab_size=3000)
    tk.train(texts, log=lambda m: None)
    print("   实际词表 " + str(len(tk)) + "，学习到的 merge " + str(len(tk.merges)) + " 条")
    if len(tk) < 1200:
        ok = False
        print("   !! 词表过小")

    print("5) 编解码一致性（关键）")
    probes = ["你是谁", "今天心情不好怎么办", "一二得几", "什么是过拟合",
              "帮我写一句晚安的话", "水的沸点是多少", "hello world 2026",
              "1+1 等于 2", "First line\nSecond line", "好 的 吗", "AI 与 人工智能",
              # v2 字节级回退专项：生僻字 / 拉丁扩展 / 数学符号 / emoji，永不 UNK
              "屮蕈龘", "€100 ≈ ¥780", "Café résumé", "𝕏 is X", "🔥🔥超棒", "√(2)≈1.414"]
    bad = 0
    for q in probes:
        ids = tk.encode(q)
        if P.UNK_ID in ids:
            bad += 1
            print("   !! 出现 UNK: " + repr(q))
            continue
        back = tk.decode(ids)
        if back != q:
            bad += 1
            print("   !! " + repr(q) + " -> " + str(ids) + " -> " + repr(back))
    print("   往返不一致 " + str(bad) + " / " + str(len(probes)))
    if bad:
        ok = False

    print("   全语料往返一致率检查...")
    total = 0
    mismatch = 0
    for c in convs:
        for role, content in c:
            total += 1
            if tk.decode(tk.encode(content)) != content:
                mismatch += 1
    print("   " + str(total) + " 条内容，不一致 " + str(mismatch) +
          "（" + f"{mismatch/max(1,total)*100:.1f}%" + "）")
    if mismatch:
        ok = False
        print("   !! 存在编解码丢字")

    print("5b) 回合截断还原（decode 应从模板里只取出回答正文）")
    tpl_bad = 0
    for c in convs[:60]:
        full = CO.sample_text(c)
        want = c[-1][1].strip()  # 最后一轮 assistant 的内容
        got = tk.decode(tk.encode(full))
        if got != want:
            tpl_bad += 1
            if tpl_bad <= 3:
                print("   !! 期望 " + repr(want[:40]) + " 实得 " + repr(got[:40]))
    print("   还原不一致 " + str(tpl_bad) + " / 60")
    if tpl_bad:
        ok = False

    print("6) 训练文本编码")
    ids = tk.encode(txt)
    print("   第一条 ChatML 文本 -> " + str(len(ids)) + " token，字符数 " + str(len(txt)))
    has_special = any(i in (P.EOS_ID,) for i in ids)
    print("   含 EOS 位置：" + str(has_special))

    print("7) 持久化")
    tmp = Path(P.CORPUS_DIR) / "_probe_tok.json"
    tk.save(tmp)
    tk2 = BPETokenizer.load(tmp)
    same = tk2.id2tok == tk.id2tok and tk2.merges == tk.merges
    print("   save/load 一致：" + str(same) + "，文件大小 " + str(round(tmp.stat().st_size / 1024, 1)) + " KB")
    tmp.unlink(missing_ok=True)
    if not same:
        ok = False

    print("8) SQLite 存储 + 语料导出")
    cid = S.create_conversation("自检会话", "probe")
    S.add_message(cid, "user", "自检问题一二得几", "probe")
    S.add_message(cid, "assistant", "一二得二。", "probe")
    pairs = S.history_pairs(cid)
    print("   会话消息数 " + str(len(pairs)) + "，角色序列 " + str([r for r, _ in pairs]))
    r = S.export_chat_to_corpus([cid], Path(P.CORPUS_DIR) / "_probe_corpus.jsonl")
    print("   导出 added=" + str(r["added"]) + " total=" + str(r["total"]) + " 去重=" + str(r["dropped"]))
    S.delete_conversation(cid)
    Path(P.CORPUS_DIR, "_probe_corpus.jsonl").unlink(missing_ok=True)

    print("=" * 58)
    print(("全部通过 ✓  可以开始训练" if ok else "存在失败项 ✗  见上方 !! 标记"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
