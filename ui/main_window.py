"""主窗口：左侧会话、中间聊天、右侧训练/模型/设置。"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QColor, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core import engine as E
from core import paths as P
from core import store as S
from core import trainer as T
from core import corpus as CO

from . import theme as TH
from .chat_panel import ChatPanel
from .model_panel import ModelPanel, human
from .setting_panel import DEFAULTS, SettingPanel
from .train_panel import TrainPanel
from .worker import GenWorker, TrainWorker


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        P.ensure_dirs()
        self.engine = E.Engine()
        self.gen: GenWorker | None = None
        self.train: TrainWorker | None = None
        self.flag: T.InterruptFlag | None = None
        self.cid: int | None = None
        self.params = E.GenParams()

        self.setWindowTitle(f"{P.APP_NAME} {P.VERSION} · 本地 AI（无网络 / 无接口）")
        self.resize(1360, 840)
        self.setMinimumSize(1080, 700)
        self.setStyleSheet(TH.QSS)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(self._sidebar())
        split.addWidget(self._center())
        split.addWidget(self._right())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([238, 720, 402])
        self.split = split
        self.setCentralWidget(split)

        self._apply_settings()
        self.refresh_corpus()
        self.refresh_models()
        self._new_conversation(silent=True)
        self.chat.welcome()
        self._load_startup_model()

    # ================= 布局 =================
    def _sidebar(self) -> QWidget:
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setMinimumWidth(200)
        v = QVBoxLayout(side)
        v.setContentsMargins(14, 14, 12, 12)
        v.setSpacing(10)

        brand = QLabel(P.APP_NAME)
        brand.setObjectName("Brand")
        sub = QLabel("本地训练 · 本地推理 · 零接口")
        sub.setObjectName("BrandSub")
        v.addWidget(brand)
        v.addWidget(sub)

        nb = QPushButton("＋ 新对话")
        nb.setObjectName("Primary")
        nb.clicked.connect(lambda: self._new_conversation())
        v.addWidget(nb)

        lab = QLabel("会话")
        lab.setObjectName("Muted")
        v.addWidget(lab)

        self.convs = QListWidget()
        self.convs.setContextMenuPolicy(Qt.CustomContextMenu)
        self.convs.customContextMenuRequested.connect(self._conv_menu)
        self.convs.currentRowChanged.connect(self._on_conv_select)
        v.addWidget(self.convs, 1)

        self.side_model = QLabel("模型：未载入")
        self.side_model.setObjectName("Muted")
        self.side_model.setWordWrap(True)
        v.addWidget(self.side_model)
        self.side_hint = QLabel("所有数据只存本机")
        self.side_hint.setObjectName("Stat")
        v.addWidget(self.side_hint)
        return side

    def _center(self) -> QWidget:
        self.chat = ChatPanel()
        self.chat.ask.connect(self._ask)
        self.chat.stop.connect(self._stop_gen)
        self.chat.export.connect(self._export_chats)
        self.chat.regen.connect(self._regen)
        return self.chat

    def _right(self) -> QWidget:
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(360)
        self.tp = TrainPanel()
        self.mp = ModelPanel()
        self.sp = SettingPanel()
        self.tabs.addTab(self.tp, "训练")
        self.tabs.addTab(self.mp, "模型")
        self.tabs.addTab(self.sp, "设置")

        self.tp.start.connect(self._start_train)
        self.tp.stop.connect(self._stop_train)
        self.tp.pause.connect(lambda v: self.flag.pause(v) if self.flag else None)
        self.tp.import_file.connect(self._import_file)
        self.tp.use_chats.connect(self._export_chats)
        self.mp.load_requested.connect(self._load_model)
        self.mp.delete_requested.connect(self._delete_model)
        self.mp.refresh_requested.connect(self.refresh_models)
        self.mp.open_dir.connect(self._open_dir)
        self.sp.changed.connect(self._save_settings)
        self.sp.clear_chats.connect(self._clear_chats)
        self.sp.export_all.connect(self._export_chats)
        self.sp.load()
        return self.tabs

    # ================= 会话 =================
    def _new_conversation(self, silent: bool = False):
        cid = S.create_conversation("新对话 " + time.strftime("%m-%d %H:%M"), self.engine.name)
        self.cid = cid  # refresh_convs 屏蔽信号不会触发 _on_conv_select，必须显式赋值
        self.refresh_convs(select=cid)
        if not silent:
            self.chat.clear()
            self.chat.welcome()

    def refresh_convs(self, select: int | None = None):
        self.convs.blockSignals(True)
        self.convs.clear()
        for c in S.list_conversations():
            it = QListWidgetItem(f"{c['title']}　·　{c['n']}")
            it.setData(Qt.UserRole, c["id"])
            self.convs.addItem(it)
            if select is not None and c["id"] == select:
                self.convs.setCurrentItem(it)
        self.convs.blockSignals(False)
        if select is None and self.convs.count():
            self.convs.setCurrentRow(0)

    def _on_conv_select(self, row: int):
        if row < 0:
            return
        it = self.convs.item(row)
        if not it:
            return
        cid = it.data(Qt.UserRole)
        self.cid = cid
        self.chat.clear()
        msgs = S.get_messages(cid)
        if not msgs:
            self.chat.welcome()
        for m in msgs:
            self.chat.view.add(m["role"], m["content"])
        QTimer.singleShot(30, lambda: self.chat.view.scroll_bottom(force=True))

    def _conv_menu(self, pos):
        it = self.convs.itemAt(pos)
        if not it:
            return
        cid = it.data(Qt.UserRole)
        menu = QMenu(self)
        act_re = menu.addAction("重命名")
        act_del = menu.addAction("删除")
        chosen = menu.exec(self.convs.mapToGlobal(pos))
        if chosen is act_del:
            if QMessageBox.question(self, "删除会话", "确定删除这个会话？（不会删除已导出的语料）") == QMessageBox.Yes:
                S.delete_conversation(cid)
                if self.cid == cid:
                    self.cid = None
                self.refresh_convs()
        elif chosen is act_re:
            from PySide6.QtWidgets import QInputDialog

            text, ok = QInputDialog.getText(self, "重命名", "会话名称", text=it.text().split("　")[0])
            if ok and text.strip():
                S.rename_conversation(cid, text.strip())
                self.refresh_convs(select=cid)

    def _clear_chats(self):
        if QMessageBox.question(self, "清空聊天记录", "将删除本机所有会话与消息，已导出的语料文件不会被删。继续？") == QMessageBox.Yes:
            S.clear_all_conversations()
            self.cid = None
            self.refresh_convs()
            self._new_conversation()

    # ================= 聊天 =================
    def _history(self) -> list[tuple[str, str]]:
        if not self.cid:
            return []
        return S.history_pairs(self.cid)

    def _ask(self, text: str):
        if not self.engine.ready:
            QMessageBox.information(self, "还没有模型", "请先在右侧「训练」页训练一次，我才能回答你。")
            self.tabs.setCurrentIndex(0)
            return
        if self.gen is not None and self.gen.isRunning():
            return
        if not self.cid:
            self._new_conversation(silent=True)
        self.chat.say("user", text)
        S.add_message(self.cid, "user", text, self.engine.name)
        hist = self._history()[:-1]
        bubble = self.chat.say("assistant", "", streaming=True)
        self.chat.set_busy(True)
        self.chat.set_status("正在思考…", TH.ACCENT)

        self.gen = GenWorker(self.engine, hist, text, self._gen_params())
        self.gen.chunk.connect(lambda t: bubble.set_text(t, tail=" ▍"))
        self.gen.chunk.connect(lambda: self.chat.view.scroll_bottom())
        self.gen.done.connect(lambda ans, sec: self._gen_done(ans, sec, text))
        self.gen.failed.connect(self._gen_failed)
        self.gen.start()

    def _gen_params(self) -> E.GenParams:
        p = self.params
        return E.GenParams(
            temperature=p.temperature,
            top_k=p.top_k,
            top_p=p.top_p,
            min_p=p.min_p,
            max_new_tokens=p.max_new_tokens,
            repetition_penalty=p.repetition_penalty,
            history_turns=p.history_turns,
        )

    def _gen_done(self, ans: str, sec: float, q: str):
        bubble = self.chat.view._bubbles[-1] if self.chat.view._bubbles else None
        if bubble is not None:
            bubble.set_text(ans)
        S.add_message(self.cid, "assistant", ans, self.engine.name)
        info = self.engine.info()
        self.chat.set_status(
            f"模型 {info.get('name')} · {info.get('params', 0)/1e6:.1f}M 参数 · 本机耗时 {sec:.1f}s · 零网络"
            if info.get("ready") else "空闲",
            TH.MUTED,
        )
        self.chat.set_busy(False)
        if S.get_setting("auto_add_corpus", False):
            try:
                S.export_chat_to_corpus([self.cid])
                self.refresh_corpus()
            except Exception:
                pass

    def _gen_failed(self, msg: str):
        bubble = self.chat.view._bubbles[-1] if self.chat.view._bubbles else None
        if bubble is not None:
            bubble.set_text("（出错了：" + msg + "）")
        self.chat.set_status("生成失败", TH.DANGER)
        self.chat.set_busy(False)

    def _stop_gen(self):
        if self.gen is not None and self.gen.isRunning():
            self.gen.stop()
            self.chat.set_status("已停止生成", TH.DANGER)

    def _regen(self):
        if not self.cid:
            return
        msgs = S.get_messages(self.cid)
        if not msgs or msgs[-1]["role"] != "assistant":
            return
        q = ""
        for m in reversed(msgs[:-1]):
            if m["role"] == "user":
                q = m["content"]
                break
        if not q:
            return
        S.delete_last_assistant(self.cid)
        self._on_conv_select(self.convs.currentRow())
        self._ask(q)

    # ================= 训练 =================
    def _start_train(self, cfg: T.TrainConfig, sources: list[str]):
        if self.train is not None and self.train.isRunning():
            return
        self.tp.reset_stats()
        self.tp.log.append("目标模型：" + cfg.model_name + "　尺寸：" + cfg.size_preset +
                           "　轮数：" + str(cfg.epochs) + "　方式：" + ("增量" if cfg.continue_train else "重训"))
        self.flag = T.InterruptFlag()
        self.tp.set_running(True)
        self.chat.set_status("训练中（会占用 CPU，回复会变慢）", TH.ACCENT_2)
        self.train = TrainWorker(cfg, sources, self.flag, 0)
        self.train.progress.connect(self.tp.on_progress)
        self.train.done.connect(self._train_done)
        self.train.failed.connect(self.tp.on_failed)
        self.train.start()

    def _train_done(self, res: dict):
        self.tp.on_done(res)
        name = self.tp.config().model_name
        try:
            self.engine.load(name)
            self.chat.set_status("模型已更新并载入：" + name, TH.ACCENT_2)
        except Exception as exc:
            self.chat.set_status("训练完成但载入失败：" + str(exc), TH.DANGER)
        self.refresh_models()
        self.refresh_corpus()
        if not self.chat.view.count:
            self.chat.welcome()

    def _stop_train(self):
        if self.flag:
            self.flag.stop()
            self.tp.log.append("已请求停止，等待当前步结束…")

    def _import_file(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择语料文件", str(P.CORPUS_DIR), "语料 (*.jsonl *.json *.txt);;所有文件 (*.*)"
        )
        for f in files:
            convs, errs = CO.load_corpus(f)
            if not convs:
                QMessageBox.warning(self, "无法使用", Path(f).name + " 里没有解析到有效对话：\n" + "\n".join(errs[:5]))
                continue
            self.tp.add_file(f)
            self.tp.log.append("导入 " + Path(f).name + " → " + str(len(convs)) + " 组对话")

    # ================= 模型 =================
    def list_models(self) -> list[str]:
        if not P.CKPT_DIR.exists():
            return []
        out = []
        for d in sorted(P.CKPT_DIR.iterdir()):
            if d.is_dir() and (d / ("gpt_" + d.name + ".pt")).exists():
                out.append(d.name)
        return out

    def refresh_models(self):
        names = self.list_models()
        self.mp.fill(names, self.engine.name)
        self.mp.show_info(self.engine.info())
        ckpt_bytes = (
            sum(p.stat().st_size for p in P.CKPT_DIR.glob("**/*") if p.is_file())
            if P.CKPT_DIR.exists() else 0
        )
        db_bytes = P.DB_FILE.stat().st_size if P.DB_FILE.exists() else 0
        self.mp.show_files(db_bytes, ckpt_bytes, len(names))
        self._update_side_model()

    def _load_model(self, name: str):
        if not name:
            return
        try:
            self.engine.load(name)
            self.chat.set_status("已载入模型：" + name, TH.ACCENT_2)
        except Exception as exc:
            QMessageBox.warning(self, "载入失败", str(exc))
        self.refresh_models()

    def _delete_model(self, name: str):
        if not name:
            return
        if QMessageBox.question(self, "删除模型", "将删除本机目录 work/checkpoints/" + name + " 下的权重与词表，不可恢复。继续？") != QMessageBox.Yes:
            return
        import shutil

        shutil.rmtree(P.model_dir(name), ignore_errors=True)
        if self.engine.name == name:
            self.engine.unload()
        self.refresh_models()

    def _load_startup_model(self):
        self.sp.load()
        last = S.get_setting("last_model", P.DEFAULT_MODEL)
        if S.get_setting("auto_load", True) and last and self.engine.model_exists(last):
            try:
                self.engine.load(last)
                info = self.engine.info()
                self.chat.set_status(f"已载入 {info.get('name')}（{info.get('params', 0)/1e6:.1f}M 参数）· 完全在本机运行", TH.ACCENT_2)
            except Exception as exc:
                self.chat.set_status("载入失败：" + str(exc), TH.DANGER)
        self.refresh_models()

    def _update_side_model(self):
        info = self.engine.info()
        if info.get("ready"):
            self.side_model.setText(
                f"模型：{info['name']}　{info['params']/1e6:.1f}M 参数\n词表 {info['vocab']} · 已训 {info['trained_steps']} 步"
            )
        else:
            self.side_model.setText("模型：未载入\n去「训练」页练一个")

    # ================= 语料 / 设置 =================
    def refresh_corpus(self):
        s = S.corpus_summary()
        self.tp.set_corpus_info(s.get("内置语料", {}), s.get("我的语料", {}))

    def _export_chats(self):
        try:
            r = S.export_chat_to_corpus()
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        if not r["added"]:
            QMessageBox.information(self, "没有可导出的内容", "当前没有包含助手回答的会话。先和我聊几句吧。")
            return
        self.refresh_corpus()
        self.tp.log.append(f"聊天记录已并入语料库：本次 {r['added']} 组，累计 {r['total']} 组（去重 {r['dropped']}）")
        QMessageBox.information(
            self, "已导出到本机", "共写入 " + str(r["total"]) + " 组对话\n" + r["path"] + "\n\n回到「训练」页勾选“我的语料”再训练，我就会记住这些。"
        )

    def _save_settings(self, vals: dict):
        for k, v in vals.items():
            S.set_setting(k, v)
        self.params = E.GenParams(
            temperature=vals["temperature"],
            top_k=int(vals["top_k"]),
            top_p=vals["top_p"],
            min_p=vals["min_p"],
            max_new_tokens=int(vals["max_new_tokens"]),
            history_turns=int(vals["history_turns"]),
            repetition_penalty=vals["repetition_penalty"],
        )

    def _apply_settings(self):
        vals = dict(DEFAULTS)
        vals.update({k: v for k, v in S.all_settings().items() if k in DEFAULTS})
        self._save_settings(vals)

    def _open_dir(self, path: str):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                subprocess.Popen(["explorer", str(p)])
            else:
                subprocess.Popen(["xdg-open", str(p)])
        except Exception as exc:
            QMessageBox.warning(self, "打不开目录", str(exc))

    # ================= 退出 =================
    def closeEvent(self, ev):
        if self.train is not None and self.train.isRunning():
            if QMessageBox.question(self, "正在训练", "训练还没结束，确定要退出吗？（会丢失未保存的进度）") != QMessageBox.Yes:
                ev.ignore()
                return
            self.flag.stop()
            self.train.wait(4000)
        if self.gen is not None and self.gen.isRunning():
            self.gen.stop()
            self.gen.wait(2000)
        if self.engine.name:
            S.set_setting("last_model", self.engine.name)
        S.close()
        ev.accept()
