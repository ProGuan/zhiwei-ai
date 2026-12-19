"""自定义控件：对话气泡、损失曲线、信息卡片、日志视图。"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, Qt, Signal
from PySide6.QtWidgets import QSizePolicy
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizeGrip,
    QVBoxLayout,
    QWidget,
)

from . import theme as TH

MAX_BUBBLE_W = 520


class Bubble(QFrame):
    """一条消息。流式生成时只更新文本，不重建控件。"""

    def __init__(self, role: str, text: str = "", streaming: bool = False):
        super().__init__()
        self.role = role
        self._text = text
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 3, 0, 3)

        col = QVBoxLayout()
        col.setSpacing(3)
        self.tag = QLabel("我" if role == "user" else "知微")
        self.tag.setObjectName("RoleTag")
        self.body = QLabel()
        self.body.setObjectName("BubbleUser" if role == "user" else "BubbleAI")
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.body.setMaximumWidth(MAX_BUBBLE_W)
        self.body.setMinimumWidth(60)
        col.addWidget(self.tag, 0, Qt.AlignRight if role == "user" else Qt.AlignLeft)
        col.addWidget(self.body)

        if role == "user":
            outer.addStretch(1)
            outer.addLayout(col, 0)
        else:
            outer.addLayout(col, 0)
            outer.addStretch(1)
        self.set_text(text, tail=" ▍" if streaming else "")

    def set_text(self, text: str, tail: str = ""):
        self._text = text
        shown = text if text.strip() else "…"
        self.body.setText(shown + tail)
        # 换行 QLabel 的 sizeHint 会塌缩成窄条，改为按文本实测宽度定宽：
        # 短消息气泡贴身，长消息封顶 MAX_BUBBLE_W 后自动换行。
        fm = self.body.fontMetrics()
        longest = 0
        for line in (shown + tail).split("\n"):
            longest = max(longest, fm.horizontalAdvance(line))
        w = max(64, min(MAX_BUBBLE_W, longest + 36))  # 36px ≈ 气泡内边距
        self.body.setFixedWidth(w)

    @property
    def text(self) -> str:
        return self._text


class ChatView(QScrollArea):
    """消息列表容器，支持流式更新最后一条。"""

    empty_hint = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setObjectName("ChatArea")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        host = QWidget()
        self._lay = QVBoxLayout(host)
        self._lay.setContentsMargins(18, 14, 18, 14)
        self._lay.setSpacing(2)
        self._lay.addStretch(1)
        self.setWidget(host)
        self._bubbles: list[Bubble] = []

    def clear_messages(self):
        for b in self._bubbles:
            self._lay.removeWidget(b)
            b.deleteLater()
        self._bubbles = []
        while self._lay.count() > 1:
            it = self._lay.takeAt(0)
            if it and it.widget():
                it.widget().deleteLater()

    def add(self, role: str, text: str, streaming: bool = False) -> Bubble:
        self._lay.takeAt(self._lay.count() - 1)  # 临时移走底部 stretch
        b = Bubble(role, text, streaming)
        self._lay.addWidget(b)  # 追加到末尾，保证时间顺序（新消息在下方）
        self._lay.addStretch(1)
        self._bubbles.append(b)
        self.scroll_bottom(force=True)
        return b

    def scroll_bottom(self, force: bool = False):
        bar = self.verticalScrollBar()
        near = bar.value() >= bar.maximum() - 90
        if force or near:
            bar.setValue(bar.maximum())

    @property
    def count(self) -> int:
        return len(self._bubbles)


class LossChart(QWidget):
    """自绘损失曲线，不引入 matplotlib。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data: list[float] = []
        self.setMinimumHeight(112)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        f = QFont("Microsoft YaHei UI", 8)
        self.setFont(f)

    def set_data(self, values: list[float]):
        self.data = list(values)[-400:]
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#10151b"))
        p.setPen(QPen(QColor("#232c37"), 1))
        for i in range(1, 4):
            y = int(h * i / 4)
            p.drawLine(8, y, w - 8, y)

        if len(self.data) < 2:
            p.setPen(QColor("#5a6675"))
            p.drawText(self.rect(), Qt.AlignCenter, "开始训练后这里显示 loss 曲线")
            return

        vals = self.data
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        pad_t, pad_b = 10, 18
        ih = h - pad_t - pad_b
        n = len(vals)
        pts = []
        for i, v in enumerate(vals):
            x = 8 + (w - 16) * i / (n - 1)
            y = pad_t + ih * (1 - (v - lo) / (hi - lo))
            pts.append(QPointF(x, y))

        grad = QLinearGradient(0, pad_t, 0, h - pad_b)
        grad.setColorAt(0.0, QColor(91, 140, 255, 90))
        grad.setColorAt(1.0, QColor(91, 140, 255, 6))
        poly = pts[:]
        poly.append(QPointF(pts[-1].x(), h - pad_b))
        poly.append(QPointF(pts[0].x(), h - pad_b))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        from PySide6.QtGui import QPolygonF

        p.drawPolygon(QPolygonF(poly))

        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#7fa8ff"), 1.8))
        path_pts = pts
        for i in range(len(path_pts) - 1):
            p.drawLine(path_pts[i], path_pts[i + 1])

        last = pts[-1]
        p.setBrush(QColor("#39d0b0"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(last, 3, 3)

        p.setPen(QColor("#8b98a8"))
        p.drawText(8, h - 5, "min " + f"{lo:.3f}")
        p.drawText(w - 100, h - 5, "now " + f"{vals[-1]:.3f}")
        p.drawText(w - 100, pad_t + 6, "max " + f"{hi:.3f}")


class StatLine(QLabel):
    def __init__(self, key: str = "", parent=None):
        super().__init__(parent)
        self.key = key
        self.value = "-"
        self._render()

    def set(self, value):
        self.value = str(value)
        self._render()

    def _render(self):
        self.setText(f'<span style="color:{TH.MUTED};font-size:11px;">{self.key}</span> '
                     f'<span style="color:{TH.TEXT};font-size:12px;font-weight:600;">{self.value}</span>')


class LogView(QScrollArea):
    """训练日志，自动滚到底，最多保留 800 行。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setMinimumHeight(120)
        inner = QFrame()
        inner.setStyleSheet("background:#10151b;border:1px solid " + TH.BORDER + ";border-radius:8px;")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 8, 10, 8)
        self.label = QLabel("等待训练…")
        self.label.setObjectName("Muted")
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        lay.addWidget(self.label)
        lay.addStretch(1)
        self.setWidget(inner)
        self._lines: list[str] = []

    def append(self, line: str):
        self._lines.append(line)
        if len(self._lines) > 800:
            self._lines = self._lines[-800:]
        self.label.setText(chr(10).join(self._lines))
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def reset(self):
        self._lines = []
        self.label.setText("等待训练…")
