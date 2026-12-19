"""模型管理面板：本机权重列表、模型信息、训练曲线回顾。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core import paths as P
from core import trainer as T

from . import theme as TH
from .widgets import LossChart, StatLine


def human(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


class Card(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setStyleSheet("Card{background:" + TH.PANEL_2 + ";border:1px solid " + TH.BORDER + ";border-radius:10px;}")
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(12, 10, 12, 12)
        self.v.setSpacing(8)
        lab = QLabel(title)
        lab.setObjectName("PanelTitle")
        self.v.addWidget(lab)


class ModelPanel(QScrollArea):
    load_requested = Signal(str)
    delete_requested = Signal(str)
    refresh_requested = Signal()
    open_dir = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        host = QWidget()
        root = QVBoxLayout(host)
        root.setContentsMargins(14, 12, 14, 14)
        root.setSpacing(12)

        # ---- 已训练模型 ----
        c1 = Card("本机已训练的模型")
        self.lst = QListWidget()
        self.lst.setMinimumHeight(120)
        self.lst.itemSelectionChanged.connect(self._sel)
        c1.v.addWidget(self.lst)
        row = QHBoxLayout()
        self.btn_load = QPushButton("载入模型")
        self.btn_load.setObjectName("Primary")
        self.btn_load.clicked.connect(lambda: self.load_requested.emit(self.current()))
        self.btn_del = QPushButton("删除")
        self.btn_del.setObjectName("Danger")
        self.btn_del.clicked.connect(lambda: self.delete_requested.emit(self.current()))
        self.btn_ref = QPushButton("刷新")
        self.btn_ref.setObjectName("Ghost")
        self.btn_ref.clicked.connect(self.refresh_requested.emit)
        row.addWidget(self.btn_load)
        row.addWidget(self.btn_del)
        row.addWidget(self.btn_ref)
        c1.v.addLayout(row)
        root.addWidget(c1)

        # ---- 模型信息 ----
        c2 = Card("当前载入")
        self.i_name = StatLine("名称")
        self.i_params = StatLine("参数量")
        self.i_vocab = StatLine("词表")
        self.i_layer = StatLine("结构")
        self.i_block = StatLine("上下文")
        self.i_steps = StatLine("训练步数")
        self.i_update = StatLine("更新时间")
        self.i_corpus = StatLine("训练语料")
        g = QGridLayout()
        g.setHorizontalSpacing(16)
        g.setVerticalSpacing(7)
        for i, w in enumerate([self.i_name, self.i_params, self.i_vocab, self.i_layer,
                               self.i_block, self.i_steps, self.i_update, self.i_corpus]):
            g.addWidget(w, i // 2, i % 2)
        c2.v.addLayout(g)
        root.addWidget(c2)

        # ---- 历史曲线 ----
        c3 = Card("上次训练的 loss 记录")
        self.chart = LossChart()
        c3.v.addWidget(self.chart)
        root.addWidget(c3)

        # ---- 本地文件 ----
        c4 = Card("本地文件（都在本机，无任何云端）")
        self.f_ckpt = QLabel("-")
        self.f_ckpt.setObjectName("Muted")
        self.f_ckpt.setWordWrap(True)
        self.f_db = QLabel("-")
        self.f_db.setObjectName("Muted")
        self.f_corpus = QLabel("-")
        self.f_corpus.setObjectName("Muted")
        self.f_total = QLabel("-")
        self.f_total.setStyleSheet("color:" + TH.ACCENT_2 + ";font-size:12px;")
        for w in (self.f_ckpt, self.f_db, self.f_corpus, self.f_total):
            c4.v.addWidget(w)
        b = QPushButton("打开 checkpoints 目录")
        b.setObjectName("Ghost")
        b.clicked.connect(lambda: self.open_dir.emit(str(P.CKPT_DIR)))
        c4.v.addWidget(b)
        root.addWidget(c4)
        root.addStretch(1)

        self.setWidget(host)

    def current(self) -> str:
        it = self.lst.currentItem()
        return it.data(Qt.UserRole) if it else ""

    def fill(self, names: list[str], current: str = ""):
        self.lst.clear()
        for n in names:
            meta = T.get_meta(n)
            p = meta.get("params")
            suffix = f"   {p/1e6:.1f}M 参数" if p else "   未训练"
            it = QListWidgetItem(("* " if n == current else "   ") + n + suffix)
            it.setData(Qt.UserRole, n)
            self.lst.addItem(it)
            if n == current:
                self.lst.setCurrentItem(it)
        if not names:
            self.lst.addItem(QListWidgetItem("（还没有模型，去「训练」页练一个）"))

    def show_info(self, info: dict):
        if not info.get("ready"):
            self.i_name.set("未载入")
            for w in (self.i_params, self.i_vocab, self.i_layer, self.i_block, self.i_steps,
                      self.i_update, self.i_corpus):
                w.set("-")
            self.chart.set_data([])
            return
        self.i_name.set(info.get("name"))
        self.i_params.set(f"{info.get('params', 0):,}  (~{info.get('params', 0)/1e6:.2f}M)")
        self.i_vocab.set(info.get("vocab"))
        self.i_layer.set(f"{info.get('n_layer')}层 x {info.get('n_head')}头 x {info.get('n_embd')}维")
        self.i_block.set(info.get("block_size"))
        self.i_steps.set(info.get("trained_steps"))
        self.i_update.set(info.get("updated_at"))
        self.i_corpus.set(str(info.get("corpus")) + " 组")
        meta = T.get_meta(info.get("name", ""))
        self.chart.set_data(meta.get("history") or [])

    def show_files(self, db_bytes: int, ckpt_bytes: int, model_count: int):
        self.f_ckpt.setText("权重目录：" + str(P.CKPT_DIR))
        self.f_db.setText("聊天库：" + str(P.DB_FILE) + ("　(" + human(db_bytes) + ")" if db_bytes else ""))
        self.f_corpus.setText("语料目录：" + str(P.CORPUS_DIR))
        self.f_total.setText(f"共 {model_count} 个模型 · 权重占用 {human(ckpt_bytes)} · 全程离线")

    def _sel(self):
        pass
