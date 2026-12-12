"""Launch scripts/train_100h_a100.py detached on Colab VM so WebSocket disconnects cannot stop it."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path("/content/hinglish-micro-voice")
WORK_DIR = Path("/content/hmv_100h_run")
WORK_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = WORK_DIR / "train.log"
PID_FILE = WORK_DIR / "train.pid"

if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "https://github.com/SomSamantray/hinglish-micro-voice.git", str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env.setdefault("HMV_TARGET_HOURS", "100.0")
env.setdefault("HMV_STAGE1_STEPS", "15000")
env.setdefault("HMV_STAGE2_STEPS", "2000")
env.setdefault("HMV_STAGE3_STEPS", "2000")
env.setdefault("HMV_BATCH_SIZE", "16")

with open(LOG_FILE, "ab") as fh:
    proc = subprocess.Popen(
        [sys.executable, "-u", str(REPO_DIR / "scripts" / "train_100h_a100.py")],
        cwd=str(REPO_DIR),
        env=env,
        stdout=fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

PID_FILE.write_text(str(proc.pid), encoding="utf-8")
print(f"LAUNCHED_BG pid={proc.pid} log={LOG_FILE}", flush=True)
