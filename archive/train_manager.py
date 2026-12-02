#!/usr/bin/env python3
"""
Training Session Manager
========================
A simple script to manage training sessions with auto-resume capability.

Usage:
    python train_manager.py start     - Start/resume training
    python train_manager.py stop      - Stop current training
    python train_manager.py status    - Check training status
    python train_manager.py restart   - Stop and restart training
"""

import os
import sys
import subprocess
import psutil
import time
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).parent
TRAIN_SCRIPT = PROJECT_DIR / "train_gpt.py"
PID_FILE = PROJECT_DIR / ".training_pid"
LOG_FILE = PROJECT_DIR / "logs" / "training.log"

def get_python_executable():
    """Get the virtual environment Python executable"""
    if os.name == 'nt':  # Windows
        venv_python = PROJECT_DIR / "venv" / "Scripts" / "python.exe"
    else:  # Unix
        venv_python = PROJECT_DIR / "venv" / "bin" / "python"
    return str(venv_python) if venv_python.exists() else sys.executable

def is_training_running():
    """Check if training process is running"""
    if not PID_FILE.exists():
        return False, None

    try:
        with open(PID_FILE, 'r') as f:
            pid = int(f.read().strip())

        if psutil.pid_exists(pid):
            process = psutil.Process(pid)
            if 'train_gpt.py' in ' '.join(process.cmdline()):
                return True, pid
            else:
                # PID exists but it's not our training process
                PID_FILE.unlink()
                return False, None
        else:
            # PID doesn't exist
            PID_FILE.unlink()
            return False, None
    except Exception as e:
        print(f"Error checking training status: {e}")
        return False, None

def start_training():
    """Start or resume training"""
    is_running, pid = is_training_running()

    if is_running:
        print(f"Training is already running (PID: {pid})")
        return

    print("Starting training...")

    python_exe = get_python_executable()
    print(f"Using Python: {python_exe}")

    # Start training in background
    with open(LOG_FILE, 'a') as log:
        process = subprocess.Popen(
            [python_exe, str(TRAIN_SCRIPT)],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=str(PROJECT_DIR),
        )

    # Save PID
    with open(PID_FILE, 'w') as f:
        f.write(str(process.pid))

    print(f"Training started (PID: {process.pid})")
    print(f"Logs: {LOG_FILE}")
    print("Use 'python train_manager.py status' to check progress")
    print("Use 'python train_manager.py stop' to stop training")

def stop_training():
    """Stop current training"""
    is_running, pid = is_training_running()

    if not is_running:
        print("No training process is running")
        return

    print(f"Stopping training (PID: {pid})...")

    try:
        process = psutil.Process(pid)
        process.terminate()

        # Wait for process to terminate
        for _ in range(10):
            if not process.is_running():
                break
            time.sleep(1)

        if process.is_running():
            print("Process didn't terminate gracefully, killing...")
            process.kill()

        PID_FILE.unlink()
        print("Training stopped successfully")
    except Exception as e:
        print(f"Error stopping training: {e}")

def show_status():
    """Show training status"""
    is_running, pid = is_training_running()

    if is_running:
        print(f"Training is running (PID: {pid})")
        try:
            process = psutil.Process(pid)
            print(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.1f} MB")
            print(f"CPU usage: {process.cpu_percent()}%")
            print(f"Running time: {time.time() - process.create_time():.0f} seconds")
        except Exception as e:
            print(f"Could not get process details: {e}")

        # Show last few lines of log
        if LOG_FILE.exists():
            print("\nRecent log output:")
            with open(LOG_FILE, 'r') as f:
                lines = f.readlines()
                for line in lines[-10:]:
                    print(line.rstrip())
    else:
        print("No training process is running")

        # Check if checkpoint exists
        checkpoint_dir = PROJECT_DIR / "checkpoints_gpt_v2"
        if checkpoint_dir.exists():
            latest = checkpoint_dir / "latest.pt"
            if latest.exists():
                print(f"Checkpoint found: {latest}")
                print("Training can be resumed from this checkpoint")

def restart_training():
    """Stop and restart training"""
    print("Restarting training...")
    stop_training()
    time.sleep(2)
    start_training()

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == "start":
        start_training()
    elif command == "stop":
        stop_training()
    elif command == "status":
        show_status()
    elif command == "restart":
        restart_training()
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)

if __name__ == "__main__":
    main()
