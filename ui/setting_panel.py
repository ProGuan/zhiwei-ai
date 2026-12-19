"""设置面板 + 关于。所有参数保存在本机 SQLite 的 settings 表里。"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core import paths as P
from core import store as S

from . import theme as TH
from .model_panel import Card

DEFAULTS = {
    "temperature": 0.80,
    "top_k": 40,
    "top_p": 0.90,
    "min_p": 0.05,
    "max_new_tokens": 120,
    "history_turns": 4,
    "repetition_penalty": 1.15,
    "auto_load": True,
    "auto_add_corpus": False,
}


class SettingPanel(QScrollArea):
    changed = Signal(dict)
    clear_chats = Signal()
    export_all = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._loading = False
        host = QWidget()
        root = QVBoxLayout(host)
        root.setContentsMargins(14, 12, 14, 14)
        root.setSpacing(12)

        c1 = Card("生成参数")
        f = QFormLayout()
        f.setSpacing(9)
        self.sp_temp = QDoubleSpinBox()
        self.sp_temp.setRange(0.1, 2.0)
        self.sp_temp.setSingleStep(0.05)
        self.sp_temp.setDecimals(2)
        self.sp_topk = QSpinBox()
        self.sp_topk.setRange(0, 500)
        self.sp_topp = QDoubleSpinBox()
        self.sp_topp.setRange(0.1, 1.0)
        self.sp_topp.setSingleStep(0.05)
        self.sp_topp.setDecimals(2)
        self.sp_minp = QDoubleSpinBox()
        self.sp_minp.setRange(0.0, 1.0)
        self.sp_minp.setSingleStep(0.05)
        self.sp_minp.setDecimals(2)
        self.sp_max = QSpinBox()
        self.sp_max.setRange(16, 512)
        self.sp_max.setSingleStep(8)
        self.sp_hist = QSpinBox()
        self.sp_hist.setRange(0, 20)
        self.sp_rep = QDoubleSpinBox()
        self.sp_rep.setRange(1.0, 2.0)
        self.sp_rep.setSingleStep(0.05)
        self.sp_rep.setDecimals(2)
        f.addRow("温度 temperature", self.sp_temp)
        f.addRow("top_k", self.sp_topk)
        f.addRow("top_p", self.sp_topp)
        f.addRow("min_p", self.sp_minp)
        f.addRow("最长回复 token", self.sp_max)
        f.addRow("携带历史轮数", self.sp_hist)
        f.addRow("重复惩罚", self.sp_rep)
        c1.v.addLayout(f)
        tip = QLabel("小模型建议：温度 0.6~0.85、top_k 30~60。温度越低越稳，越高越发散。")
        tip.setObjectName("Muted")
        tip.setWordWrap(True)
        c1.v.addWidget(tip)
        root.addWidget(c1)

        c2 = Card("行为")
        self.cb_auto = QCheckBox("启动时自动载入上次的模型")
        self.cb_corpus = QCheckBox("每次对话后自动把问答追加进训练语料")
        c2.v.addWidget(self.cb_auto)
        c2.v.addWidget(self.cb_corpus)
        tip2 = QLabel("勾选后，你和知微的每次问答都会写进 work/corpus/user_corpus.jsonl，"
                      "下次训练时它就真的“记住”了你说过的话。")
        tip2.setObjectName("Muted")
        tip2.setWordWrap(True)
        c2.v.addWidget(tip2)
        root.addWidget(c2)

        c3 = Card("本地数据")
        self.lbl_db = QLabel("-")
        self.lbl_db.setObjectName("Muted")
        self.lbl_db.setWordWrap(True)
        c3.v.addWidget(self.lbl_db)
        row = QHBoxLayout()
        self.btn_export = QPushButton("导出全部对话为语料")
        self.btn_export.clicked.connect(self.export_all.emit)
        self.btn_clear = QPushButton("清空全部聊天记录")
        self.btn_clear.setObjectName("Danger")
        self.btn_clear.clicked.connect(self.clear_chats.emit)
        row.addWidget(self.btn_export)
        row.addWidget(self.btn_clear)
        c3.v.addLayout(row)
        root.addWidget(c3)

        c4 = Card("关于与隐私")
        for idx, line in enumerate(
            [
                f"{P.APP_NAME} {P.VERSION}　{P.APP_EN}",
                "桌面本地 AI：自己训练、自己推理，不联网、不提供任何接口或服务端口。",
                "模型：自研微型 GPT（Transformer 解码器 / RoPE 旋转位置编码 / RMSNorm / GELU / 权重绑定 / KV 缓存）",
                "分词：自实现混合字节级 BPE（256 字节保底，永不出现未知符号）",
                "解码：温度 / top_k / top_p / min_p 组合采样",
                "训练框架：PyTorch（CPU）· 界面：PySide6 · 存储：SQLite",
                "代码位置：core/（内核） 与 ui/（界面），可直接修改",
            ]
        ):
            lab = QLabel(line)
            lab.setWordWrap(True)
            if idx:
                lab.setObjectName("Muted")
            c4.v.addWidget(lab)
        root.addWidget(c4)
        root.addStretch(1)

        self.setWidget(host)
        for w in (self.sp_temp, self.sp_topk, self.sp_topp, self.sp_minp, self.sp_max, self.sp_hist,
                  self.sp_rep, self.cb_auto, self.cb_corpus):
            if isinstance(w, QCheckBox):
                w.stateChanged.connect(self._emit)
            else:
                w.valueChanged.connect(self._emit)

    def load(self):
        self._loading = True
        cur = S.all_settings() or {}
        vals = dict(DEFAULTS)
        vals.update({k: v for k, v in cur.items() if k in DEFAULTS})
        self.sp_temp.setValue(vals["temperature"])
        self.sp_topk.setValue(int(vals["top_k"]))
        self.sp_topp.setValue(vals["top_p"])
        self.sp_minp.setValue(vals["min_p"])
        self.sp_max.setValue(int(vals["max_new_tokens"]))
        self.sp_hist.setValue(int(vals["history_turns"]))
        self.sp_rep.setValue(vals["repetition_penalty"])
        self.cb_auto.setChecked(bool(vals["auto_load"]))
        self.cb_corpus.setChecked(bool(vals["auto_add_corpus"]))
        self._loading = False

    def values(self) -> dict:
        return {
            "temperature": self.sp_temp.value(),
            "top_k": self.sp_topk.value(),
            "top_p": self.sp_topp.value(),
            "min_p": self.sp_minp.value(),
            "max_new_tokens": self.sp_max.value(),
            "history_turns": self.sp_hist.value(),
            "repetition_penalty": self.sp_rep.value(),
            "auto_load": self.cb_auto.isChecked(),
            "auto_add_corpus": self.cb_corpus.isChecked(),
        }

    def set_db_info(self, text: str):
        self.lbl_db.setText(text)

    def _emit(self, *_):
        if self._loading:
            return
        self.changed.emit(self.values())
