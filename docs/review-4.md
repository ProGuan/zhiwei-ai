# 知微 · DeepSeek 评审回复（第 4 轮）

## 背景

用户实测发消息后反馈两点：① 模型"不鸟我"（发 `???` 和 `你是谁` 无任何回复）；② 消息顺序颠倒，新消息出现在欢迎语上方。

## 改动 1：会话 ID 未赋值导致发消息必崩（ui/main_window.py，1 行）

**根因**：`__init__` 中 `self.cid = None`，之后 `_new_conversation()` 调 `refresh_convs(select=cid)`——该方法全程 `blockSignals(True)` 来设置选中行，`currentRowChanged` 不触发，`_on_conv_select` 不执行，`self.cid` 永远停在 None。用户发消息时 `_ask` 走到：

```python
S.add_message(self.cid, "user", text, ...)   # cid=None
→ sqlite3.IntegrityError: NOT NULL constraint failed: messages.conv_id
```

异常在 Qt 槽内被吞成 traceback 打印（后台日志连续 4 条相同堆栈），气泡已画、生成线程未启动 → 表现为"不鸟我"。且异常发生在 `say("user")` 之后、创建 assistant 气泡之前，与截图现象完全吻合（只有用户气泡、无回复气泡）。

**改动**：`_new_conversation` 中创建会话后显式 `self.cid = cid`（1 行 + 注释）。`refresh_convs(select=None)` 分支在解除信号屏蔽后 `setCurrentRow(0)` 仍会触发 `_on_conv_select` 正常赋值，不受影响。

## 改动 2：消息插入位置颠倒（ui/widgets.py，ChatView.add，1 行）

**根因**：原代码为在底部 stretch 前插入而写 `insertWidget(self._lay.count() - 1, b)`。但 `takeAt` 移走 stretch 后 `count()` 已变成"现有气泡数"，`count-1` 指向**最后一条旧消息**的位置：
- 第 1 条：count=0，insert(-1) 退化为 append，恰好正确；
- 第 2 条起：count=n，insert(n-1) 把新消息插到旧消息**之前** → 顺序颠倒，新消息全部顶到欢迎语上方。

**改动**：改为 `self._lay.addWidget(b)`（恒追加到末尾），stretch 逻辑不变。

## 验证（QT_QPA_PLATFORM=offscreen，全过）

1. **顺序**：依次 add 欢迎语/你是谁/我是知微/第三个问题，布局自上而下为 `['欢迎语','你是谁','我是知微','第三个问题','(stretch)']`，断言通过——新消息在底部 ✓
2. **存储**：`create_conversation` → `add_message(cid,'user',...)` → `get_messages` 返回 1 条 user 消息，conv_id 非空 ✓（即原崩溃路径不再触发）
3. 测试写入的会话（id=17）已从真实库删除，不污染会话列表。
4. 重启实跑：窗口正常拉起，仅两条已知无害 Qt 弃用警告，无新 traceback。

## 不确定项

1. **旧空会话残留**：用户会话列表里有 3 条"· 0"消息的空会话（历史 bug 期间的残留），未替用户删除，可在会话上右键清理。
2. **_on_conv_select 与 self.cid 的一致性**：现在 cid 有两个赋值来源（新建显式赋值 / 选中信号），若用户在信号屏蔽窗口内切换会话理论上仍可能不同步，但正常交互路径（信号未屏蔽）已覆盖。
3. **槽内异常静默**：本轮根因暴露了一个结构性弱点——Qt 槽内异常只打 traceback 不弹窗，用户侧无感知。建议后续给 `_ask`/`_gen_done` 等槽加统一 try/except → 状态栏红字提示，本轮未动（改动面控制）。
4. 上一轮遗留不变：UI 端到端人工流程、medium/large 档实测未做。
