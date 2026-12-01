"""Scheduled entry point for resuming OPUS-100 translation training on logon."""

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / "venv" / "Scripts" / "python.exe"
TRAINER = ROOT / "train_improved.py"
LOG = ROOT / "logs" / "training_improved.log"
LOCK = ROOT / ".translation_training.lock"


def main() -> int:
    if not PYTHON.exists():
        print(f"Training Python executable not found: {PYTHON}", file=sys.stderr)
        return 2

    import msvcrt

    with LOCK.open("a+b") as lock_file:
        lock_file.seek(0, os.SEEK_END)
        if lock_file.tell() == 0:
            lock_file.write(b"0")
            lock_file.flush()
        lock_file.seek(0)
        try:
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("Translation training is already active; this launch was skipped.")
            return 0

        try:
            with LOG.open("a", encoding="utf-8", buffering=1) as log_file:
                log_file.write(
                    f"\n[{datetime.now().isoformat(timespec='seconds')}] "
                    "Scheduled resume check started.\n"
                )
                log_file.flush()
                training_env = os.environ.copy()
                training_env.setdefault("HF_HUB_OFFLINE", "1")
                training_env.setdefault("HF_DATASETS_OFFLINE", "1")
                result = subprocess.run(
                    [str(PYTHON), "-u", str(TRAINER)],
                    cwd=ROOT,
                    env=training_env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                log_file.write(
                    f"[{datetime.now().isoformat(timespec='seconds')}] "
                    f"Training process exited with code {result.returncode}.\n"
                )
                return result.returncode
        finally:
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == "__main__":
    raise SystemExit(main())
