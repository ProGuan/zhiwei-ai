# 知微 · DeepSeek 评审回复（第 10 轮）

## 需求

"做一个安装系统 可以全自动安装"。目标：把知微发给别人（或自己换机重装）时，双击一个文件即完成全部部署，无任何交互。

## 交付物（3 个文件）

1. **安装知微.bat**（项目根，纯 ASCII 无中文输出——沿用第 2 轮 chcp 事故教训）：
   - Python 探测链：`py -3` → `python` → `python3`；
   - 全都没有时走 **winget 静默安装 Python 3.12**（`--silent` + 双 `--accept` 参数），装完从 `%LocalAppData%\Programs\Python` 目录扫出 python.exe 兜底（py launcher 可能没注册进 PATH）；
   - 用 `-X utf8` 启动 install.py，失败暂停显示报错。
2. **install.py**（安装器主体，5 步全幂等——重跑会自动跳过已完成步骤）：
   - ① venv：已存在且能 `import sys` 则跳过，否则重建；
   - ② 依赖：`import torch, PySide6, numpy` 探测，缺才装；pip 全部 **3 次自动重试**（清华镜像）；torch 先走 PyTorch 官方 CPU 源 `download.pytorch.org/whl/cpu`，失败自动降级清华源（PyPI 上的 torch 本身也是 CPU 版）；
   - ③ 内核自检：跑 `tools/check_offline.py` 全链（编解码往返/模板/存储）；
   - ④ 桌面集成：桌面路径用 PowerShell `GetFolderPath('Desktop')` 拿（OneDrive 重定向安全）；快捷方式用 COM `WScript.Shell` 重建（已存在直接覆盖，图标 shell32.dll,220）；首页从 `tools/homepage.html` 复制（已存在跳过）；
   - ⑤ 模型检查：`work\checkpoints\default\gpt_default.pt` 在则提示直接可用，不在则提示去训练页一键训练。
3. **tools/homepage.html**：首页 HTML 收进项目作为安装资源（此前只在桌面，发给别人就丢了）。

## 验证

- **实机全流程跑通**：`cmd /c 安装知微.bat` 退出码 0，5/5 步全绿（幂等快路径：venv 跳过、依赖跳过、自检 1195 组全过、快捷方式重建 OK、首页跳过、模型 OK）；
- **冷启动 venv**：临时目录 `py -3 -m venv` 建环境 → 子环境 python 正常运行 → 清理，证明无 Python 环境下的创建路径可用（Python 3.14.4）；
- 修了一个实测抓到的 bug：结尾 `timeout /t 3` 在输入重定向下报 `ERROR: Input redirection is not supported` 导致退出码 1——改成 `ping -n 4 127.0.0.1`（不依赖 stdin）。

## 不确定项

1. **冷启动 pip 装依赖未全真机验证**（需删 venv 重下 ~200MB torch，会破坏现役环境）：安装命令与此前手工装依赖完全一致（镜像+CPU 源都验证过），但"全新机器一键到底"尚未在真空白机复现，发给别人前建议先测一次；
2. winget 分支未实测（本机有 Python，触发不了）：winget 装完 py launcher 是否立即注册、目录兜底扫描路径是否覆盖所有安装形态（如管理员装到 Program Files）存疑——已加目录扫描兜底但 `dir /b /ad` 只扫一层；
3. 旧版 Windows（win10 LTSC 等）可能无 winget，此时只能提示手动装 Python（bat 里有提示文案+官方下载链接）；
4. 杀软可能拦 .bat/venv 写入（未遇过，机制上无签名）。
