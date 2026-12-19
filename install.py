"""知微 · 全自动安装器。

用法：由 安装知微.bat 以系统 Python 启动，或手动 `python install.py`。
流程（全自动，无交互）：
  1. 检测 / 创建虚拟环境 .venv
  2. 安装依赖：torch(CPU) / PySide6 / numpy（清华镜像 + PyTorch 官方 CPU 源，自动重试）
  3. 依赖自检（import 全链）
  4. 内核自检（tools/check_offline.py：编解码往返 / 模板 / 存储）
  5. 创建桌面快捷方式「启动知微」+ 首页「知微首页.html」
任何一步失败都会明确报错；重跑安装器会跳过已完成步骤（幂等）。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
TUNA = "https://pypi.tuna.tsinghua.edu.cn/simple"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


def step(n: int, total: int, msg: str) -> None:
    print(f"\n[{n}/{total}] {msg}", flush=True)


def run(cmd: list[str], **kw) -> int:
    print("   $ " + " ".join(os.fspath(c) for c in cmd), flush=True)
    return subprocess.call([os.fspath(c) if not isinstance(c, str) else c for c in cmd], **kw)


def pip_install(py: Path, args: list[str], tries: int = 3) -> bool:
    """pip 安装，失败自动重试（网络抖动容错）。"""
    for i in range(1, tries + 1):
        code = run([str(py), "-X", "utf8", "-m", "pip", "install", *args])
        if code == 0:
            return True
        print(f"   !! pip 第 {i} 次尝试失败", flush=True)
        if i < tries:
            time.sleep(3)
    return False


def venv_ok() -> bool:
    if not VENV_PY.exists():
        return False
    code = run([str(VENV_PY), "-c", "import sys; print(sys.version)"],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return code == 0


def deps_ok(py: Path) -> bool:
    code = run([str(py), "-c", "import torch, PySide6, numpy, fastapi, uvicorn"],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return code == 0


def desktop_dir() -> Path:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "[Environment]::GetFolderPath('Desktop')"],
        capture_output=True, text=True, check=True)
    return Path(out.stdout.strip())


def main() -> int:
    total = 5
    print("=" * 58)
    print("  知微 ZhiWei AI · 全自动安装器（本机运行，不联网装完即用）")
    print("  项目目录：" + str(ROOT))
    print("=" * 58)

    # 1. 虚拟环境
    step(1, total, "虚拟环境")
    if venv_ok():
        print("   已存在，跳过创建")
    else:
        code = run([sys.executable, "-X", "utf8", "-m", "venv", str(ROOT / ".venv")])
        if code != 0 or not venv_ok():
            print("   !! 虚拟环境创建失败，请检查 Python 是否完整")
            return 1
        print("   创建成功")

    # 2. 依赖
    step(2, total, "依赖安装（torch CPU / PySide6 / numpy，可能需要几分钟）")
    if deps_ok(VENV_PY):
        print("   依赖已齐，跳过安装")
    else:
        ok = pip_install(VENV_PY, ["--upgrade", "pip", "-i", TUNA])
        if not ok:
            return 1
        # torch 走官方 CPU 源；失败退回清华源（PyPI 上也有 CPU 版 torch）
        if not pip_install(VENV_PY, ["torch", "--index-url", TORCH_INDEX]):
            print("   官方 CPU 源失败，改用清华镜像…", flush=True)
            if not pip_install(VENV_PY, ["torch", "-i", TUNA]):
                return 1
        if not pip_install(VENV_PY, ["PySide6", "numpy", "fastapi", "uvicorn", "-i", TUNA]):
            return 1
        if not deps_ok(VENV_PY):
            print("   !! 依赖装完但 import 失败")
            return 1
        print("   依赖安装完成")

    # 3. 内核自检
    step(3, total, "内核自检（编解码 / 模板 / 存储）")
    code = run([str(VENV_PY), "-X", "utf8", str(ROOT / "tools" / "check_offline.py")])
    if code != 0:
        print("   !! 内核自检未通过，请把上方日志发出来排查")
        return 1

    # 4. 桌面快捷方式 + 首页
    step(4, total, "桌面快捷方式 + 首页")
    try:
        desk = desktop_dir()
    except Exception as exc:
        print("   !! 拿不到桌面路径：" + str(exc))
        desk = Path.home() / "Desktop"

    lnk = desk / "启动知微.lnk"
    target = str(ROOT / "启动知微.bat")
    ps = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$lnk = $ws.CreateShortcut('{lnk}'); "
        f"$lnk.TargetPath = '{target}'; "
        f"$lnk.WorkingDirectory = '{ROOT}'; "
        "$lnk.Description = 'ZhiWei AI - Local LLM'; "
        "$lnk.IconLocation = 'C:\\Windows\\System32\\shell32.dll,220'; "
        "$lnk.Save()"
    )
    code = subprocess.call(["powershell", "-NoProfile", "-Command", ps])
    if code == 0 and lnk.exists():
        print("   快捷方式 OK -> " + str(lnk))
    else:
        print("   !! 快捷方式创建失败（不影响手动启动）")

    home_src = ROOT / "tools" / "homepage.html"
    home_dst = desk / "知微首页.html"
    try:
        if home_src.exists() and not home_dst.exists():
            home_dst.write_bytes(home_src.read_bytes())
            print("   首页 OK -> " + str(home_dst))
        elif home_dst.exists():
            print("   首页已存在，跳过")
        else:
            print("   !! 缺少 tools/homepage.html，跳过首页")
    except Exception as exc:
        print("   !! 首页复制失败：" + str(exc))

    # 5. 预训练模型检查
    step(5, total, "预训练模型检查")
    ckpt = ROOT / "work" / "checkpoints" / "default" / "gpt_default.pt"
    if ckpt.exists():
        print("   模型 OK -> " + str(ckpt.parent))
        print("   （首次启动会自动载入；想重训随时去「训练」页）")
    else:
        print("   未发现预训练模型 —— 启动后到「训练」页点「开始训练」即可（约几分钟）")

    print("\n" + "=" * 58)
    print("  ✓ 安装完成！双击桌面「启动知微」即可使用。")
    print("=" * 58)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        print("\n[Error] 安装器异常退出，请把上面的报错完整复制出来。")
        sys.exit(1)
