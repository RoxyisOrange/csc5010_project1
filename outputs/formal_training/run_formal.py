"""Detached, loss-streaming runner for the unchanged 10-epoch CBOW loop."""

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = Path(__file__).resolve().parent
SOURCE = PROJECT_ROOT / "src/cbow_mps.py"
VECTOR = WORK_DIR / "cbow.vec"
LOG = WORK_DIR / "training.log"
METRICS = WORK_DIR / "training_metrics.csv"
EPOCH_STATUS = WORK_DIR / "epoch_status.log"
RUN_STATUS = WORK_DIR / "run_status.json"
CONFIG = WORK_DIR / "training_config.json"
TOTAL_EPOCHS = 10


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def main():
    if any(path.exists() for path in (VECTOR, LOG, METRICS, EPOCH_STATUS, RUN_STATUS)):
        raise FileExistsError("Formal output already exists; refusing to overwrite")

    env = os.environ.copy()
    env.update({
        "NLTK_DATA": str(PROJECT_ROOT / "data/nltk_data"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(PROJECT_ROOT / "src"),
        "PYTORCH_ENABLE_MPS_FALLBACK": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    command = [sys.executable, "-u", str(SOURCE)]
    config = {
        "model": "CBOW",
        "corpus": "full NLTK Reuters",
        "source": str(SOURCE),
        "source_sha256": sha256(SOURCE),
        "upstream_commit": "38be3678a73e9f3966bc1b588b7f22b8e0040eec",
        "upstream_source_sha256": sha256(PROJECT_ROOT / "src/cbow.py"),
        "command": command,
        "working_directory": str(WORK_DIR),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "torch_version": importlib.metadata.version("torch"),
        "nltk_version": importlib.metadata.version("nltk"),
        "tqdm_version": importlib.metadata.version("tqdm"),
        "os": platform.platform(),
        "machine": platform.machine(),
        "hardware": "MacBook Air Mac17,3; Apple M5; 24 GB RAM",
        "device": "mps",
        "precision": "float32 (original PyTorch defaults)",
        "embedding_dimension": 64,
        "context_size_each_side": 2,
        "batch_size": 1024,
        "epochs": TOTAL_EPOCHS,
        "learning_rate": 0.001,
        "optimizer": "Adam",
        "loss": "NLLLoss after log_softmax",
        "min_frequency": 1,
        "random_seed": None,
        "random_seed_note": "Neither original nor MPS source sets a random seed",
        "expected_documents": 10788,
        "expected_sentences": 54716,
        "expected_samples": 1611527,
        "expected_vocabulary_size": 31081,
        "expected_parameters": 4009449,
        "env": {key: env[key] for key in (
            "NLTK_DATA", "PYTHONNOUSERSITE", "PYTHONPATH",
            "PYTORCH_ENABLE_MPS_FALLBACK", "PYTHONDONTWRITEBYTECODE"
        )},
        "started_at": now_iso(),
    }
    CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")

    start = time.perf_counter()
    starts = {}
    completed = 0
    progress = {}
    pending = bytearray()
    with (LOG.open("xb") as raw_log,
          METRICS.open("x", newline="") as metrics_file,
          EPOCH_STATUS.open("x") as status_file):
        raw_log.write((
            f"Working directory: {WORK_DIR}\n"
            f"Command: {' '.join(command)}\n"
            f"Start time: {config['started_at']}\n"
            f"Environment: {json.dumps(config['env'], ensure_ascii=False)}\n"
        ).encode())
        raw_log.flush()
        writer = csv.DictWriter(metrics_file, fieldnames=(
            "epoch", "cumulative_loss", "mean_batch_loss", "batches",
            "epoch_wall_seconds", "timing_method"
        ))
        writer.writeheader()
        metrics_file.flush()

        child = subprocess.Popen(command, cwd=WORK_DIR, env=env,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, bufsize=0)

        def handle_line(line):
            nonlocal completed
            line = line.strip()
            progress_match = re.search(r"Training Epoch (\d+):", line)
            if progress_match:
                epoch_index = int(progress_match.group(1))
                starts.setdefault(epoch_index, time.perf_counter())
                count_match = re.search(r"(\d+)/(\d+)", line)
                if count_match:
                    progress[epoch_index] = tuple(map(int, count_match.groups()))
            if not line.startswith("Loss: "):
                return
            epoch_index = completed
            loss_sum = float(line.split(":", 1)[1].strip())
            batches_done, batches_total = progress.get(epoch_index, (0, 0))
            epoch_start = starts.get(epoch_index)
            elapsed = (time.perf_counter() - epoch_start
                       if epoch_start is not None else None)
            mean_loss = (loss_sum / batches_done if batches_done else None)
            writer.writerow({
                "epoch": epoch_index + 1,
                "cumulative_loss": f"{loss_sum:.2f}",
                "mean_batch_loss": f"{mean_loss:.6f}" if mean_loss is not None else "",
                "batches": batches_done,
                "epoch_wall_seconds": f"{elapsed:.3f}" if elapsed is not None else "",
                "timing_method": "first tqdm output to post-synchronize Loss line",
            })
            metrics_file.flush()
            completed += 1
            mean_text = f"{mean_loss:.6f}" if mean_loss is not None else "unavailable"
            elapsed_text = f"{elapsed:.3f}s" if elapsed is not None else "unavailable"
            message = (
                f"{now_iso()} | Epoch {completed}/{TOTAL_EPOCHS} | "
                f"Loss={loss_sum:.2f} | AvgBatchLoss="
                f"{mean_text} | Batches={batches_done}/{batches_total} | "
                f"Elapsed={elapsed_text}"
            )
            status_file.write(message + "\n")
            status_file.flush()
            print(message, flush=True)

        while True:
            chunk = os.read(child.stdout.fileno(), 8192)
            if not chunk:
                break
            raw_log.write(chunk)
            raw_log.flush()
            for byte in chunk:
                if byte in (10, 13):
                    if pending:
                        handle_line(pending.decode(errors="replace"))
                        pending.clear()
                else:
                    pending.append(byte)
        if pending:
            handle_line(pending.decode(errors="replace"))
        exit_code = child.wait()
        total_elapsed = time.perf_counter() - start
        ending = (
            f"\nPython exit code: {exit_code}\n"
            f"Completed epochs: {completed}\n"
            f"End-to-end elapsed seconds: {total_elapsed:.3f}\n"
            f"End time: {now_iso()}\n"
        )
        raw_log.write(ending.encode())
        raw_log.flush()
        status_file.write(ending)
        status_file.flush()
        print(ending, end="", flush=True)

    status = {
        "python_exit_code": exit_code,
        "completed_epochs": completed,
        "end_to_end_elapsed_seconds": round(total_elapsed, 3),
        "ended_at": now_iso(),
        "vector_exists": VECTOR.is_file(),
    }
    RUN_STATUS.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    return exit_code if exit_code != 0 else (0 if completed == TOTAL_EPOCHS else 2)


if __name__ == "__main__":
    sys.exit(main())
