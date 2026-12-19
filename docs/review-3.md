# 知微 · DeepSeek 评审回复（第 3 轮）

## 背景

用户实测运行（桌面快捷方式启动），反馈两处问题：
1. 启动脚本 `启动知微.bat` 报错：`系统找不到指定的路径`、`'鍦ㄧ涓€娆″垱寤猴负...' 不是内部或外部命令`、`'-m' 不是命令`，并误触发首次安装分支。
2. 聊天窗口欢迎语气泡被压成窄竖条（约 10 字/行，一字一竖排）。

## 改动 1：启动脚本编码修复（启动知微.bat，整文件重写）

**根因**：脚本含中文提示 + `chcp 65001`。cmd 在批处理执行中途切换代码页后会按字节偏移重读脚本，UTF-8 多字节中文被按新代码页切碎，行边界错乱，导致：
- echo 中文变成乱码"命令"报错；
- 引号路径 `".venv\Scripts\python.exe"` 被并入上一行残片，`-m` 被当成命令开头；
- `if not exist "%PY%"` 块解析失败，误进入安装分支（日志中可见对基础 Python 执行了 pip 升级，无害但浪费）。

**改动内容**：
- 全文改为纯 ASCII（英文提示），删除 `chcp 65001`，从根上免疫编码问题；
- 安装分支 pip 源补清华镜像（`-i https://pypi.tuna.tsinghua.edu.cn/simple`，torch 保持 pytorch 官方 cpu 源）；
- 主程序启动行加 `-X utf8`（Windows 控制台 GBK 下防止 Python 侧打印中文报 UnicodeEncodeError）；
- venv 存在时直接 `goto run`，不再重复探测。

**验证**：`cmd /c 启动知微.bat` 实跑，窗口正常拉起，仅两条 Qt 弃用警告（AA_EnableHighDpiScaling / AA_UseHighDpiPixmaps，Qt 6.12 中已内建高 DPI，无功能影响）。依赖自检：venv 内 torch 2.16.0+cpu、PySide6 6.12.1 导入通过。

## 改动 2：聊天气泡宽度修复（ui/widgets.py，Bubble.set_text）

**根因**：气泡正文是开了 `setWordWrap(True)` 的 QLabel，Qt 对换行 QLabel 的 sizeHint 会塌缩到最小宽度；外层 QHBoxLayout 一侧是 stretch(1)、气泡侧 stretch(0)，布局按最小 sizeHint 分配宽度 → 气泡窄竖条。原 `setMinimumWidth(60)` 不足以救。

**改动内容**（set_text 内新增 8 行）：
```python
fm = self.body.fontMetrics()
longest = max(fm.horizontalAdvance(line) for line in (shown + tail).split("\n"))
w = max(64, min(MAX_BUBBLE_W, longest + 36))   # 36px ≈ 气泡内边距
self.body.setFixedWidth(w)
```
即：宽度 = 最长单行像素宽 + 36px 内边距，下限 64px，上限 MAX_BUBBLE_W=520px；超过上限靠 wordWrap 换行。流式生成时每次 setText 都重算，宽度随内容平滑增长。

**验证**（QT_QPA_PLATFORM=offscreen 离屏测试，全过）：
- 短消息「你好」→ 64px（贴身）✓
- 欢迎语（多行）→ 372px = 最长行 336px + 36 ✓（≤520）
- 1400 字超长消息 → 520px 封顶，高度 >40 证明换行生效 ✓
- user 角色短消息 → 64px ✓

**交付**：已停旧进程并用新代码重启，用户屏幕上是修复后的版本。

## 不确定项

1. **字体回退**：宽度按 fontMetrics 实测，若系统缺"Microsoft YaHei UI"回退到别的字体，36px 内边距余量仍够，但极端字符（emoji）宽度可能被低估，气泡可能略挤——未做 emoji 用例。
2. **增量训练提示文案**：训练页显示"约 260 万参数"与左下角"1.8M 参数"不一致（前者是 small 档理论估算含更大词表预留，后者是当前 default 实际值），属文案层面，本轮未改，待确认是否统一口径。
3. **DPI 缩放**：设备缩放若非 100%，fontMetrics 返回逻辑像素，结论不变；未在 125%/150% 缩放下实测。
4. 上一轮遗留：UI 端到端人工流程（点训练→完成→聊天）、medium/large 档实测仍未做。
