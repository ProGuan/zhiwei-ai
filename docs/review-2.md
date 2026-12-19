# 给 DeepSeek 的评审回复 · 第 2 轮

日期：2026-12-18　范围：zhiwei_ai 内核（tokenizer / trainer / model / engine）与 UI 修复

## 本轮改动

### 1. tokenizer.py
- 预切分正则新增空白分组 `[ \t\u3000]+` 与 `\n+`：此前 `\s` 未被任何分组捕获，
  空格/换行被整体丢弃，英文会粘连（`hello world`→`helloworld`）。
- 新增 `ALWAYS_IN_VOCAB` 保底符号（ASCII 可见字符 + 中文标点 + 空白组合）：
  此前用户输入语料中未出现的字符（如阿拉伯数字）会整串退化为 `[UNK]`。
- encode 未命中时先整词 BPE、要求完整覆盖，否则退到逐字符编码。
- 新增哨兵隔离 `_mark_guard`（U+E000 包裹回合标记）+ `pre_tokenize(guard_marks)`：
  BPE 曾把 `。<|im_end|>` 合并成 `。<|` + `im` + `_` + `end` + `|>` 碎片，
  导致解码漏出 `<|im_end|>` 尾巴。哨兵 split 保证标记永远原子化。
- `decode` 重写：按 `from_last_assistant` 定位最后一个 assistant 回合，
  吞掉结构性空白；`im_start/im_end` 检测改为「包含」匹配以兼容合并 token；
  正文开始后出现 role 词立即截断。
- `paths.py`：`SPECIAL_TOKENS` 扩展为 5 个（含回合标记，id 固定 3/4）。

### 2. trainer.py
- 弃用「长流随机滑窗」切批（会把"对话中段"喂给模型，学歪上下文形态），
  新增 `make_samples`：按对话边界切样本，与推理 prompt 形态一致；
  短对话整体作为一个样本，不再错位右移；超长对话按 block_size 切段。
- batch collate 改为 pad 到批内最大长度 + `y=-100` 屏蔽 pad 位置。
- 监督区修正：assistant 回合（含标记与收尾）整体计入 loss，
  让模型学会「回答结束输出 im_end」。

### 3. model.py（本轮最关键修复）
- **因果掩码方向写反**：`attn_mask` 传给 `scaled_dot_product_attention` 的是
  `triu(...).bool()`，而 PyTorch bool mask 语义为 True=参与/False=屏蔽，
  实际效果是「训练偷看未来、推理看不到过去」。已改为 `tril(...).bool()`。
  已用 2x2 最小重现验证方向（位置 0 输出受位置 1 影响即泄漏）。

### 4. engine.py
- 屏蔽清单改为：回合开始标记、role 词（user/assistant/system）、PAD；
  不屏蔽 im_end（模型需要它学会停止）。
- 生成兜底：输出文本含 `<|` 碎片时截断；换行超过 8 行截断。

### 5. UI
- `QSizePolicy` 从 QtWidgets 导入（PySide6 6.12 无 QtCore 导出）。
- `SettingPanel` 信号连接去掉对 QDoubleSpinBox 调用 `currentTextChanged`。
- `refresh_models` 的 ckpt 字节统计修复 NameError（生成器变量名错）。
- 主题表补 QMenu/QInputDialog/QMessageBox/QFileDialog/QLineEdit 深色样式。

## 验证结果

- 离线自检（tools/check_offline.py）：211 组语料解析 0 错误；
  458 条内容编解码往返 100% 一致（含 `hello world 2026`、`1+1`、多行文本）；
  60/60 回合截断还原正确；save/load 一致；SQLite 读写与语料导出通过。
- 掩码修复后重训 default（small，25 轮，350 步，约 40s CPU）：
  loss 末段 0.004~0.008。
- 问答测试 8 题：7 题能产出与训练语料语义相关的回答（如
  「什么是过拟合→模型把训练数据背得太死…」「你是谁→我是知微…」），
  覆盖语料内的知识；语料外泛化仍有语序混乱（符合 1.8M 参数预期）。

## 不确定项

1. 生成质量对 temperature 敏感，当前默认 0.75/0.8 未做系统扫描；
   小模型在 0.9 以上易胡话。
2. `medium/large` 档未实测（内存与时长风险）。
3. 多轮对话（history>0）的生成质量未单独回归，只验证了单轮。
4. UI 端到端（真实点击训练按钮→训练完成→聊天）尚未人工过一遍，
   已验证窗口创建与自动退出，但训练线程在 QThread 中的信号回传只做了代码层走查。
5. 若用户导出含英文长文语料，`vocab_size=4000` 可能不够，词表预算耗尽时
   长尾英文词会走逐字符路径（功能正确但 token 数翻倍）。
