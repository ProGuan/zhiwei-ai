# 知微 ZhiWei AI · 本地微型大模型（桌面版 + Web 版）

一个**完全跑在自己电脑上**的 AI 聊天软件：自己在本地训练模型、自己在本地推理聊天，
**不联网、不调任何外部 API、不上传任何数据**——模型权重、分词词表、聊天记录全部是本机磁盘上的普通文件。

> 定位：把「从词元到概率」这条大模型底层链路完整实现一遍——字节级 BPE 分词、RoPE 位置编码、
> KV 缓存增量解码、Min-p 采样、ChatML 多轮模板，外加一颗毫秒级响应的规则决策网络
> （分治路由 + 语料检索 + 精确算术 + 复合问题拆分合并）。

---

## 1. 快速开始

### 全自动（推荐）

1. 把整个 `zhiwei_ai` 文件夹放到任意位置，双击 **`安装知微.bat`**
   - 没有 Python 会自动通过 winget 静默安装；依赖走清华镜像 + PyTorch 官方 CPU 源，失败自动重试
   - 装完自动自检内核、创建桌面快捷方式
2. 双击桌面 **`启动知微`**（桌面版）或项目里的 **`启动知微网页版.bat`**（Web 版，浏览器打开）
3. 首次使用去「训练」页点 **开始训练**（默认 medium 档约 5 分钟，纯 CPU）

### 手动

```bat
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install PySide6 numpy fastapi uvicorn -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv\Scripts\python -X utf8 web\server.py
```

## 2. 两个入口，同一颗内核

| | 桌面版 | Web 版 |
|---|---|---|
| 技术 | PySide6 | FastAPI 壳 + 静态页，仅监听 `127.0.0.1` |
| 聊天 | 三层决策网络 + 流式打字机 | 同款三层管线 + 同款模型 |
| 训练 | 曲线/日志/超参/增量训练 | 档位选择 + 进度日志 + 可停止 + 热载 |

## 3. 决策网络三层管线

1. **规则/检索层**（毫秒级）：意图路由树——数学精确求值（中文数字四则）、固定回复池、身份、能力、创作模板、情绪抚慰、语料检索（bigram Jaccard）
2. **复合问题**：拆子问题（≤6）→ 逐个路由 → 合并编号回复；答不完的部分交模型补齐
3. **模型层**：RAG 少样本示范（把语料里最相近的问答塞进上下文）+ Min-p 采样生成；完全陌生的话题诚实标注，二次救援给相关建议

## 4. 自己训练模型

训练全流程在 `core/trainer.py`，没有任何外部服务参与：

1. **读语料**：jsonl（`{"q":..,"a":..}` 或 messages）/ json / txt（`问：/答：` 自动切分）；训练前自动做全量问法增强（口语变体 ×4）
2. **训练 BPE 分词器**：词表从语料学出来，中文按字 + 连续段学双字词，256 字节保底永不 UNK
3. **ChatML 模板**：训练与推理格式严格一致，只对 assistant 回合算 loss
4. **AdamW + warmup + cosine**，NaN 自动中止，每轮存断点，支持增量训练
5. **产物**：`work/checkpoints/<名>/` 下权重 / 词表 / 结构 / 元数据四件套

### 模型档位

| 档位 | 层×头×维 | 参数量 | CPU 训练 |
|---|---|---|---|
| nano | 3×3×144 | ~1M | ~1 分钟 |
| small | 4×4×192 | ~1.8M | ~2 分钟 |
| **medium**（默认） | 6×8×256 | **4.7M** | ~5 分钟 |
| large | 8×8×320 | ~20M | 未实测 |

## 5. 越聊越聪明的闭环

聊天记录存本地 SQLite → 一键导出为语料（自动去重）→ 增量训练沿用词表和权重。Web 版同理（接口 `/api/chat` 自动入库）。

## 6. 目录结构

```
zhiwei_ai/
├── core/                   内核，零 GUI 依赖
│   ├── paths.py            路径与 ChatML 模板常量
│   ├── tokenizer.py        字节级 BPE（v2：双字词 + Latin-1 字节路径）
│   ├── model.py            MicroGPT（v2：RoPE + KV 缓存，删位置嵌入）
│   ├── corpus.py  trainer.py  engine.py  store.py  brain.py
├── ui/                     PySide6 桌面界面
├── web/                    Web 版：server.py + static/index.html
├── tools/                  check_offline.py 离线自检 / build_seed.py / smoke_test.py
├── data/seed_corpus.jsonl  内置语料（1195 组增强后）
├── docs/                   每轮迭代的评审记录（review-2 ~ review-N）
├── install.py  安装知微.bat  启动知微.bat  启动知微网页版.bat
└── work/                   运行产物（权重/数据库/语料），不入库，可整体备份迁移
```

## 7. 常见问题

**Q：联网吗？**
只有两个动作碰网：第一次装依赖（pip），其余全部离线。推理、训练、聊天记录都是纯本地文件读写。Web 版只是本机浏览器 ↔ 本机进程（127.0.0.1），不出网。

**Q：回答很离谱？**
它是真训练出来的 4.7M 小模型，不是套壳大模型。语料覆盖的问题（含变体）能答得很稳，语料外靠决策网络救援 + 诚实提示。想更强：往 `work/corpus/` 丢 jsonl 加语料（检索层即时生效），或换 large 档重训。

**Q：换电脑怎么迁移？**
整个目录拷走，删掉 `.venv` 双击 `安装知微.bat` 即可。

## 8. 二次开发

- 换模型结构：只改 `core/model.py::MicroGPT`，接口 `forward(idx, targets)` / `forward(idx, None, kvs, offset)`
- 加语料格式：`core/corpus.py::normalize_turns` 加分支
- 加决策分支：`core/brain.py::_route` 是一棵显式的路由树
- 迭代记录都在 `docs/review-*.md`，每轮的改动数值、验证结果和不确定项齐全

MIT License
