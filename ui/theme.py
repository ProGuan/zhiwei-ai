"""深色主题样式表，纯 QSS，不加载任何外部资源。"""

from __future__ import annotations

BG = "#0f1216"
PANEL = "#161b21"
PANEL_2 = "#1b2129"
BORDER = "#28313c"
TEXT = "#e6e9ee"
MUTED = "#8b98a8"
ACCENT = "#5b8cff"
ACCENT_2 = "#39d0b0"
DANGER = "#ff6b6b"
USER_BG = "#22406e"
AI_BG = "#1d242d"

QSS = f"""
* {{ font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", sans-serif; }}
QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; font-size: 13px; }}

#Sidebar {{ background: {PANEL}; border-right: 1px solid {BORDER}; }}
#Brand {{ font-size: 19px; font-weight: 700; color: {TEXT}; letter-spacing: 1px; }}
#BrandSub {{ font-size: 11px; color: {MUTED}; }}
#PanelTitle {{ font-size: 14px; font-weight: 600; color: {TEXT}; padding: 2px 0; }}
#Muted {{ color: {MUTED}; font-size: 11px; }}
#Stat {{ color: {ACCENT_2}; font-size: 11px; }}
#Badge {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 8px;
          padding: 3px 9px; color: {MUTED}; font-size: 11px; }}

QListWidget {{ background: transparent; border: none; outline: 0; font-size: 13px; }}
QListWidget::item {{ padding: 9px 10px; border-radius: 8px; color: {MUTED}; }}
QListWidget::item:hover {{ background: {PANEL_2}; color: {TEXT}; }}
QListWidget::item:selected {{ background: {PANEL_2}; color: {TEXT}; border-left: 3px solid {ACCENT}; }}

#ChatArea {{ background: {BG}; border: none; }}
#BubbleUser {{ background: {USER_BG}; border-radius: 12px 4px 12px 12px;
               padding: 9px 12px; color: #eef3ff; font-size: 14px; }}
#BubbleAI {{ background: {AI_BG}; border: 1px solid {BORDER};
             border-radius: 4px 12px 12px 12px; padding: 9px 12px; color: {TEXT}; font-size: 14px; }}
#RoleTag {{ color: {MUTED}; font-size: 11px; }}

QPlainTextEdit {{ background: {PANEL_2}; color: {TEXT}; border: 1px solid {BORDER};
                  border-radius: 10px; padding: 8px 10px; font-size: 14px;
                  selection-background-color: {ACCENT}; }}
QPlainTextEdit:focus {{ border: 1px solid {ACCENT}; }}
QTextEdit {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 8px; }}

QPushButton {{ background: {PANEL_2}; color: {TEXT}; border: 1px solid {BORDER};
               border-radius: 8px; padding: 7px 14px; font-size: 13px; }}
QPushButton:hover {{ background: #232c37; border-color: #3a4756; }}
QPushButton:pressed {{ background: #1a222b; }}
QPushButton:disabled {{ color: #5a6675; border-color: #212934; }}
QPushButton#Primary {{ background: {ACCENT}; color: #ffffff; border: none; font-weight: 600; }}
QPushButton#Primary:hover {{ background: #6f9bff; }}
QPushButton#Primary:disabled {{ background: #2e3b52; color: #7d8999; }}
QPushButton#Success {{ background: {ACCENT_2}; color: #06251f; border: none; font-weight: 600; }}
QPushButton#Danger {{ color: {DANGER}; border-color: #4a2a2e; }}
QPushButton#Danger:hover {{ background: #2a1c1e; }}
QPushButton#Ghost {{ background: transparent; border: none; color: {MUTED}; padding: 5px 8px; }}
QPushButton#Ghost:hover {{ color: {TEXT}; background: {PANEL_2}; border-radius: 6px; }}

QTabWidget::pane {{ border: none; background: {PANEL}; border-left: 1px solid {BORDER}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 9px 16px;
                border: none; border-bottom: 2px solid transparent; font-size: 13px; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}

QGroupBox {{ border: 1px solid {BORDER}; border-radius: 10px; margin-top: 14px;
             padding: 10px; background: {PANEL_2}; font-size: 13px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 5px; color: {MUTED}; }}

QLabel {{ background: transparent; }}
QCheckBox {{ spacing: 8px; color: {TEXT}; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {BORDER};
                        border-radius: 4px; background: {BG}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

QComboBox, QSpinBox, QDoubleSpinBox {{ background: {BG}; border: 1px solid {BORDER};
                                       border-radius: 7px; padding: 5px 8px; color: {TEXT}; }}
QComboBox:hover, QSpinBox:hover {{ border-color: #3a4756; }}
QComboBox QAbstractItemView {{ background: {PANEL_2}; border: 1px solid {BORDER};
                               selection-background-color: {ACCENT}; color: {TEXT}; }}
QSpinBox::up-button, QSpinBox::down-button {{ background: {PANEL_2}; width: 16px; border: none; }}

QProgressBar {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 7px;
                height: 14px; text-align: center; color: {TEXT}; font-size: 11px; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 {ACCENT}, stop:1 {ACCENT_2}); border-radius: 6px; }}

QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #2c3742; border-radius: 4px; min-height: 26px; }}
QScrollBar::handle:vertical:hover {{ background: #3b4959; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #2c3742; border-radius: 4px; min-width: 26px; }}

QSplitter::handle {{ background: {BORDER}; width: 1px; }}
QToolTip {{ background: {PANEL_2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 5px; }}

QMenu {{ background: {PANEL_2}; border: 1px solid {BORDER}; padding: 5px; }}
QMenu::item {{ padding: 6px 22px; border-radius: 6px; color: {TEXT}; background: transparent; }}
QMenu::item:selected {{ background: {ACCENT}; color: #ffffff; }}
QInputDialog, QMessageBox, QFileDialog {{ background: {PANEL}; color: {TEXT}; }}
QLineEdit {{ background: {BG}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 7px; padding: 5px 8px; }}
QLineEdit:focus {{ border: 1px solid {ACCENT}; }}
"""


def loss_color(curve: list[float]) -> str:
    if len(curve) < 2:
        return ACCENT
    if curve[-1] < curve[0] * 0.5:
        return ACCENT_2
    return ACCENT
