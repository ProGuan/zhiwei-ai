"""训练面板：选语料 → 调参 → 本机训练 → 看曲线。"""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core import paths as P
from core import trainer as T

from . import theme as TH
from .widgets import LossChart, LogView, StatLine

SIZE_HINT = {
    "nano": "约 60 万参数，几十秒到几分钟，适合先跑通",
    "small": "约 260 万参数，几分钟到十几分钟，效果/耗时平衡（推荐）",
    "medium": "约 900 万参数，纯 CPU 较久，回答更顺",
    "large": "约 2000 万参数，16GB 内存纯 CPU 很慢，谨慎",
}


class TrainPanel(QScrollArea):
    start = Signal(object, list)
    stop = Signal()
    pause = Signal(bool)
    import_file = Signal()
    use_chats = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.custom_files: list[str] = []
        self.running = False
        self._t0 = 0.0

        host = QWidget()
        root = QVBoxLayout(host)
        root.setContentsMargins(14, 12, 14, 14)
        root.setSpacing(12)

        # ---------- 语料 ----------
        g1 = QFrame()
        g1.setStyleSheet("QFrame{background:" + TH.PANEL_2 + ";border:1px solid " + TH.BORDER + ";border-radius:10px;}")
        v1 = QVBoxLayout(g1)
        v1.setContentsMargins(12, 10, 12, 12)
        v1.setSpacing(8)
        t1 = QLabel("1 · 训练语料")
        t1.setObjectName("PanelTitle")
        v1.addWidget(t1)
        self.cb_seed = QCheckBox("内置语料（seed_corpus.jsonl）")
        self.cb_seed.setChecked(True)
        self.cb_user = QCheckBox("我的语料（user_corpus.jsonl）")
        self.lbl_seed = QLabel("")
        self.lbl_seed.setObjectName("Muted")
        self.lbl_user = QLabel("")
        self.lbl_user.setObjectName("Muted")
        self.lbl_custom = QLabel("未导入额外文件")
        self.lbl_custom.setObjectName("Muted")
        v1.addWidget(self.cb_seed)
        v1.addWidget(self.lbl_seed)
        v1.addWidget(self.cb_user)
        v1.addWidget(self.lbl_user)
        v1.addWidget(self.lbl_custom)
        hr = QHBoxLayout()
        self.btn_import = QPushButton("导入语料文件")
        self.btn_import.clicked.connect(self.import_file.emit)
        self.btn_chats = QPushButton("把聊天记录转语料")
        self.btn_chats.clicked.connect(self.use_chats.emit)
        self.btn_clearf = QPushButton("清除已导入")
        self.btn_clearf.setObjectName("Ghost")
        self.btn_clearf.clicked.connect(self._clear_files)
        hr.addWidget(self.btn_import)
        hr.addWidget(self.btn_chats)
        hr.addWidget(self.btn_clearf)
        v1.addLayout(hr)
        root.addWidget(g1)

        # ---------- 参数 ----------
        g2 = QFrame()
        g2.setStyleSheet("QFrame{background:" + TH.PANEL_2 + ";border:1px solid " + TH.BORDER + ";border-radius:10px;}")
        v2 = QVBoxLayout(g2)
        v2.setContentsMargins(12, 10, 12, 12)
        v2.setSpacing(8)
        t2 = QLabel("2 · 模型与超参")
        t2.setObjectName("PanelTitle")
        v2.addWidget(t2)

        form = QFormLayout()
        form.setSpacing(9)
        form.setLabelAlignment(Qt.AlignRight)
        self.cb_model = QComboBox()
        self.cb_model.setEditable(True)
        self.cb_model.setCurrentText(P.DEFAULT_MODEL)
        form.addRow("模型名称", self.cb_model)

        self.cb_size = QComboBox()
        self.cb_size.addItems(list(T.PRESETS.keys()))
        self.cb_size.setCurrentText("small")
        self.cb_size.currentTextChanged.connect(self._size_changed)
        form.addRow("尺寸", self.cb_size)

        self.sp_epochs = QSpinBox()
        self.sp_epochs.setRange(1, 200)
        self.sp_epochs.setValue(12)
        form.addRow("训练轮数", self.sp_epochs)

        self.sp_batch = QSpinBox()
        self.sp_batch.setRange(1, 64)
        self.sp_batch.setValue(16)
        form.addRow("批量大小", self.sp_batch)

        self.dspin_lr = QDoubleSpinBox()
        self.dspin_lr.setDecimals(5)
        self.dspin_lr.setRange(0.00001, 0.005)
        self.dspin_lr.setSingleStep(0.0001)
        self.dspin_lr.setValue(0.0006)
        form.addRow("学习率", self.dspin_lr)

        self.sp_block = QSpinBox()
        self.sp_block.setRange(64, 512)
        self.sp_block.setSingleStep(32)
        self.sp_block.setValue(192)
        form.addRow("上下文长度", self.sp_block)

        self.sp_threads = QSpinBox()
        self.sp_threads.setRange(0, 16)
        self.sp_threads.setValue(0)
        self.sp_threads.setSpecialValueText("自动")
        form.addRow("CPU 线程", self.sp_threads)

        self.cb_mode = QComboBox()
        self.cb_mode.addItems(["增量训练（沿用已有模型继续学）", "重新训练（重建词表并随机初始化）"])
        form.addRow("训练方式", self.cb_mode)
        v2.addLayout(form)

        self.lbl_hint = QLabel(SIZE_HINT["small"])
        self.lbl_hint.setObjectName("Muted")
        self.lbl_hint.setWordWrap(True)
        v2.addWidget(self.lbl_hint)
        root.addWidget(g2)

        # ---------- 进度 ----------
        g3 = QFrame()
        g3.setStyleSheet("QFrame{background:" + TH.PANEL_2 + ";border:1px solid " + TH.BORDER + ";border-radius:10px;}")
        v3 = QVBoxLayout(g3)
        v3.setContentsMargins(12, 10, 12, 12)
        v3.setSpacing(9)
        t3 = QLabel("3 · 训练过程")
        t3.setObjectName("PanelTitle")
        v3.addWidget(t3)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_run = QPushButton("开始训练")
        self.btn_run.setObjectName("Primary")
        self.btn_run.clicked.connect(self._toggle_run)
        self.btn_pause = QPushButton("暂停")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_stop = QPushButton("停止并保存")
        self.btn_stop.setObjectName("Danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop.emit)
        btns.addWidget(self.btn_run, 2)
        btns.addWidget(self.btn_pause, 1)
        btns.addWidget(self.btn_stop, 1)
        v3.addLayout(btns)

        self.bar = _Bar()
        v3.addWidget(self.bar)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        self.s_loss = StatLine("loss")
        self.s_ppl = StatLine("困惑度")
        self.s_step = StatLine("步数")
        self.s_speed = StatLine("tok/s")
        self.s_time = StatLine("已用")
        self.s_eta = StatLine("预计剩余")
        for i, w in enumerate([self.s_loss, self.s_ppl, self.s_step, self.s_speed, self.s_time, self.s_eta]):
            grid.addWidget(w, i // 3, i % 3)
        v3.addLayout(grid)

        self.chart = LossChart()
        v3.addWidget(self.chart)
        self.log = LogView()
        v3.addWidget(self.log)
        root.addWidget(g3, 1)
        root.addStretch(1)

        self.setWidget(host)
        self.paused = False

    # ---------- 事件 ----------
    def _toggle_run(self):
        if self.running:
            return
        src = self.sources()
        if not src:
            self.log.append("× 没有勾选或导入任何语料，无法训练")
            return
        self.start.emit(self.config(), src)

    def _toggle_pause(self):
        self.paused = not self.paused
        self.btn_pause.setText("继续" if self.paused else "暂停")
        self.pause.emit(self.paused)

    def _clear_files(self):
        self.custom_files = []
        self.lbl_custom.setText("未导入额外文件")

    def _size_changed(self, name: str):
        self.lbl_hint.setText(SIZE_HINT.get(name, ""))
        pr = T.PRESETS.get(name, {})
        if "block_size" in pr:
            self.sp_block.setValue(pr["block_size"])
        if "vocab_size" in pr:
            pass

    def config(self) -> T.TrainConfig:
        cfg = T.TrainConfig()
        cfg.model_name = (self.cb_model.currentText() or P.DEFAULT_MODEL).strip()
        cfg.size_preset = self.cb_size.currentText()
        T.apply_preset(cfg)
        cfg.epochs = self.sp_epochs.value()
        cfg.batch_size = self.sp_batch.value()
        cfg.lr = self.dspin_lr.value()
        cfg.block_size = self.sp_block.value()
        cfg.continue_train = self.cb_mode.currentIndex() == 0
        cfg.rebuild_tokenizer = not cfg.continue_train
        return cfg

    def sources(self) -> list[str]:
        out = []
        if self.cb_seed.isChecked() and P.SEED_CORPUS.exists():
            out.append(str(P.SEED_CORPUS))
        if self.cb_user.isChecked() and P.USER_CORPUS.exists():
            out.append(str(P.USER_CORPUS))
        out.extend(self.custom_files)
        return out

    def add_file(self, path: str):
        if path not in self.custom_files:
            self.custom_files.append(path)
        names = [Path(p).name for p in self.custom_files]
        self.lbl_custom.setText("已导入：" + ", ".join(names))

    def set_corpus_info(self, seed: dict, user: dict):
        self.lbl_seed.setText(f"  {seed.get('conversations', 0)} 组 / {seed.get('turns', 0)} 轮 / {seed.get('chars', 0)} 字")
        if P.USER_CORPUS.exists():
            self.lbl_user.setText(f"  {user.get('conversations', 0)} 组 / {user.get('turns', 0)} 轮 / {user.get('chars', 0)} 字")
            self.cb_user.setEnabled(True)
        else:
            self.lbl_user.setText("  还没有，先点“把聊天记录转语料”")
            self.cb_user.setChecked(False)
            self.cb_user.setEnabled(False)

    def set_running(self, v: bool):
        self.running = v
        self.btn_run.setText("训练中…" if v else "开始训练")
        self.btn_run.setEnabled(not v)
        self.btn_pause.setEnabled(v)
        self.btn_stop.setEnabled(v)
        if v:
            self._t0 = time.time()
        for w in (self.cb_seed, self.cb_user, self.cb_model, self.cb_size, self.sp_epochs,
                  self.sp_batch, self.dspin_lr, self.sp_block, self.cb_mode):
            w.setEnabled(not v)
        if not v:
            self.btn_pause.setText("暂停")
            self.paused = False

    def on_progress(self, d: dict):
        ph = d.get("phase")
        if ph == "log":
            self.log.append("· " + str(d.get("message")))
        elif ph == "step":
            pct = d["step"] / max(1, d["total_steps"])
            self.bar.setValue(int(pct * 100))
            self.bar.setFormat(f"第 {d['epoch']}/{d['epochs']} 轮 · 步 {d['step']}/{d['total_steps']} · {pct*100:.1f}%")
            self.s_loss.set(d.get("loss"))
            self.s_ppl.set(d.get("perplexity"))
            self.s_step.set(f"{d['step']}/{d['total_steps']}")
            self.s_speed.set(d.get("tok_per_sec"))
            self.s_time.set(_fmt(d.get("elapsed", time.time() - self._t0)))
            self.s_eta.set(_fmt(d.get("eta")))
        elif ph == "done":
            self.log.append("✓ " + str(d.get("message")) + "，用时 " + str(d.get("seconds")) + "s")

    def on_done(self, res: dict):
        self.bar.setValue(100)
        self.bar.setFormat("完成")
        if res.get("stopped"):
            self.log.append("■ 已停止，当前进度已保存，可以接着增量训练")
        self.set_running(False)

    def on_failed(self, msg: str):
        self.log.append("× 训练失败：" + msg)
        self.set_running(False)

    def reset_stats(self, model_name: str = ""):
        self.log.reset()
        self.chart.set_data([])
        self.bar.setValue(0)
        self.bar.setFormat("等待训练")
        for s in (self.s_loss, self.s_ppl, self.s_step, self.s_speed, self.s_time, self.s_eta):
            s.set("-")


class _Bar(QWidget):
    """极简进度条，避免原生样式在深色主题下失真。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._v = 0
        self.format = "等待训练"
        self.setFixedHeight(20)

    def setValue(self, v: int):
        self._v = max(0, min(100, int(v)))
        self.update()

    def setFormat(self, s: str):
        self.format = s
        self.update()

    def paintEvent(self, ev):
        from PySide6.QtGui import QColor, QPainter, QPen

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(0, 3, 0, -3)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#10151b"))
        p.drawRoundedRect(r, 7, 7)
        if self._v > 0:
            chunk = r.adjusted(1, 1, -int(r.width() * (100 - self._v) / 100) - 1, -1)
            p.setBrush(QColor(TH.ACCENT))
            p.drawRoundedRect(chunk, 6, 6)
        p.setPen(QPen(QColor(TH.TEXT)))
        f = self.font()
        f.setPointSizeF(8.5)
        p.setFont(f)
        p.drawText(r, Qt.AlignCenter, self.format)


def _fmt(sec) -> str:
    try:
        sec = int(sec)
    except Exception:
        return "-"
    if sec < 60:
        return str(sec) + "s"
    return f"{sec // 60}m{sec % 60:02d}s"
