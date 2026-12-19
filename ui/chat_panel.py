"""聊天面板。"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import theme as TH
from .widgets import ChatView

SUGGEST = ["你是谁", "你能做什么", "怎么训练你", "讲个常识", "帮我写一句晚安", "什么是过拟合"]

WELCOME = (
    "我是知微，一个只在你这台电脑上训练和运行的微型语言模型。\n\n"
    "· 全流程离线：不联网、不监听端口、不提供任何接口\n"
    "· 权重、词表、聊天记录都在项目的 work 目录里\n"
    "· 想让我更会说话，就去右侧「训练」页喂我语料\n\n"
    "刚开始我词汇量很小，问内置语料里的事我会答得更好。"
)


class InputBox(QPlainTextEdit):
    """Enter 发送，Shift+Enter 换行。"""

    submit = Signal()

    def __init__(self):
        super().__init__()
        self.setPlaceholderText("和知微说点什么…（Enter 发送，Shift+Enter 换行）")
        self.setFixedHeight(74)
        self.setMaximumBlockCount(12)

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and not (ev.modifiers() & Qt.ShiftModifier):
            ev.accept()
            self.submit.emit()
            return
        super().keyPressEvent(ev)


class ChatPanel(QWidget):
    ask = Signal(str)
    stop = Signal()
    export = Signal()
    regen = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.busy = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 顶部标题栏
        head = QFrame()
        head.setFixedHeight(52)
        head.setStyleSheet("background:#12171d;border-bottom:1px solid " + TH.BORDER + ";")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(18, 0, 14, 0)
        self.title = QLabel("与 知微 对话")
        self.title.setStyleSheet("font-size:15px;font-weight:600;color:" + TH.TEXT + ";")
        self.offline = QLabel("本地进程内推理 · 无网络 · 无接口 · 无云端")
        self.offline.setObjectName("Muted")
        hl.addWidget(self.title)
        hl.addStretch(1)
        hl.addWidget(self.offline)
        root.addWidget(head)

        # 消息区
        self.view = ChatView()
        root.addWidget(self.view, 1)

        # 快捷提问
        chips = QFrame()
        cl = QHBoxLayout(chips)
        cl.setContentsMargins(16, 8, 16, 4)
        cl.setSpacing(8)
        for s in SUGGEST:
            b = QPushButton(s)
            b.setObjectName("Badge")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, t=s: self._fill(t))
            cl.addWidget(b)
        cl.addStretch(1)
        self.chips = chips
        root.addWidget(chips)

        # 输入区
        box = QFrame()
        box.setStyleSheet("background:#12171d;border-top:1px solid " + TH.BORDER + ";")
        bl = QVBoxLayout(box)
        bl.setContentsMargins(16, 10, 16, 10)
        bl.setSpacing(8)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.input = InputBox()
        self.input.submit.connect(self._on_submit)
        row.addWidget(self.input, 1)

        side = QVBoxLayout()
        side.setSpacing(6)
        self.send_btn = QPushButton("发送")
        self.send_btn.setObjectName("Primary")
        self.send_btn.setFixedWidth(86)
        self.send_btn.clicked.connect(self._on_submit)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("Danger")
        self.stop_btn.setFixedWidth(86)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop.emit)
        side.addWidget(self.send_btn)
        side.addWidget(self.stop_btn)
        row.addLayout(side)
        bl.addLayout(row)

        foot = QHBoxLayout()
        self.status = QLabel("模型未载入 — 请先去「训练」页练一次")
        self.status.setObjectName("Muted")
        foot.addWidget(self.status)
        foot.addStretch(1)
        self.export_btn = QPushButton("把本对话加入语料")
        self.export_btn.setObjectName("Ghost")
        self.export_btn.clicked.connect(self.export.emit)
        self.regen_btn = QPushButton("重新生成")
        self.regen_btn.setObjectName("Ghost")
        self.regen_btn.clicked.connect(self.regen.emit)
        self.regen_btn.setEnabled(False)
        foot.addWidget(self.regen_btn)
        foot.addWidget(self.export_btn)
        bl.addLayout(foot)
        root.addWidget(box)

    # ---------- 交互 ----------
    def _fill(self, text: str):
        self.input.setPlainText(text)
        self.input.setFocus()

    def _on_submit(self):
        if self.busy:
            return
        text = self.input.toPlainText().strip()
        if not text:
            return
        self.input.clear()
        self.ask.emit(text)

    def set_busy(self, v: bool):
        self.busy = v
        self.send_btn.setEnabled(not v)
        self.stop_btn.setEnabled(v)
        self.send_btn.setText("生成中" if v else "发送")
        self.regen_btn.setEnabled(not v and self.view.count > 0)

    def set_status(self, text: str, color: str = TH.MUTED):
        self.status.setText(text)
        self.status.setStyleSheet("color:" + color + ";font-size:11px;")

    def say(self, role: str, text: str, streaming: bool = False):
        return self.view.add(role, text, streaming)

    def clear(self):
        self.view.clear_messages()

    def welcome(self):
        self.view.clear_messages()
        self.view.add("assistant", WELCOME)
