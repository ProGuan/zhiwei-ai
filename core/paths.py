"""路径与常量。所有数据只落在本机目录，不产生任何网络流量。"""

from __future__ import annotations

from pathlib import Path

APP_NAME = "知微"
APP_EN = "ZhiWei AI"
VERSION = "1.0.0"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WORK_DIR = ROOT / "work"

CKPT_DIR = WORK_DIR / "checkpoints"
CORPUS_DIR = WORK_DIR / "corpus"
LOG_DIR = WORK_DIR / "logs"

SEED_CORPUS = DATA_DIR / "seed_corpus.jsonl"
USER_CORPUS = CORPUS_DIR / "user_corpus.jsonl"
SETTING_FILE = CORPUS_DIR / "settings.json"
DB_FILE = WORK_DIR / "zhiwei.db"

DEFAULT_MODEL = "default"


def ensure_dirs() -> None:
    for d in (WORK_DIR, CKPT_DIR, CORPUS_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---- 对话模板：训练与推理共用，保证格式严格一致 ----
TURN_OPEN = "<" + "|im_start|" + ">"
TURN_CLOSE = "<" + "|im_end|" + ">"

USER_OPEN = TURN_OPEN + "user" + chr(10)
ASSIST_OPEN = TURN_OPEN + "assistant" + chr(10)
CLOSE = TURN_CLOSE + chr(10)

PAD = "[PAD]"
EOS = "[EOS]"
UNK = "[UNK]"
# 对话标记进特殊符号表，编号固定 3/4：
# 词表构建阶段会无条件保留 SPECIAL_TOKENS，否则 BPE 可能把回合标记拆成碎片，
# 模型就学不到「回合结束」这个信号，也无法在正确位置停下。
SPECIAL_TOKENS = [PAD, EOS, UNK, TURN_OPEN, TURN_CLOSE]
PAD_ID = 0
EOS_ID = 1
UNK_ID = 2


def user_turn(text: str) -> str:
    return USER_OPEN + text + CLOSE


def assistant_turn(text: str) -> str:
    return ASSIST_OPEN + text + CLOSE


def prompt_prefix() -> str:
    return ASSIST_OPEN


def model_dir(name: str) -> Path:
    return CKPT_DIR / name


def tokenizer_path(model: str) -> Path:
    return model_dir(model) / ("tok_" + model + ".json")


def weights_path(model: str) -> Path:
    return model_dir(model) / ("gpt_" + model + ".pt")
