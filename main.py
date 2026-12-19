"""知微 · 本地 AI 桌面应用入口。

启动方式：双击「启动知微.bat」，或在本目录执行 python main.py
本程序不监听端口、不发起网络请求、不对外提供接口。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def first_run() -> None:
    from core import paths as P

    P.ensure_dirs()
    if not P.SEED_CORPUS.exists():
        try:
            from tools import build_seed

            build_seed.main()
        except Exception as exc:
            print("内置语料生成失败：" + str(exc))


def main() -> int:
    first_run()
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setApplicationName("知微")
    app.setStyle("Fusion")

    pal = QPalette()
    pal.setColor(QPalette.Window, QColor("#0f1216"))
    pal.setColor(QPalette.Base, QColor("#12171d"))
    pal.setColor(QPalette.AlternateBase, QColor("#1b2129"))
    pal.setColor(QPalette.Text, QColor("#e6e9ee"))
    pal.setColor(QPalette.WindowText, QColor("#e6e9ee"))
    pal.setColor(QPalette.ButtonText, QColor("#e6e9ee"))
    pal.setColor(QPalette.Highlight, QColor("#5b8cff"))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ToolTipBase, QColor("#1b2129"))
    pal.setColor(QPalette.ToolTipText, QColor("#e6e9ee"))
    pal.setColor(QPalette.PlaceholderText, QColor("#6b7787"))
    app.setPalette(pal)

    from core import paths as P

    try:
        from PySide6.QtGui import QIcon
    except Exception:
        QIcon = None

    from ui.main_window import MainWindow

    win = MainWindow()
    win.setWindowTitle(f"{P.APP_NAME} {P.VERSION} · 本地 AI（无网络 / 无接口）")
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
