"""Print process status, GPU utilization, and last 40 lines of Colab background training log."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

WORK_DIR = Path("/content/hmv_100h_run")
LOG_FILE = WORK_DIR / "train.log"
PID_FILE = WORK_DIR / "train.pid"

pid = int(PID_FILE.read_text().strip()) if PID_FILE.exists() else -1
alive = False
if pid > 0:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

print(f"BG_PID={pid} ALIVE={alive}", flush=True)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"GPU: {gpu}", flush=True)
except Exception as exc:
    print(f"GPU check failed: {exc}", flush=True)

if LOG_FILE.exists():
    lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"--- LOG TAIL (total {len(lines)} lines) ---", flush=True)
    for ln in lines[-35:]:
        print(ln, flush=True)
else:
    print("No log file yet.", flush=True)
