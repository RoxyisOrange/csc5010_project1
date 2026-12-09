"""Run the accepted unified pipeline once for each reached epoch checkpoint."""

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "outputs/epoch_experiment"
COMPARISON = EXPERIMENT / "comparison"
EPOCHS = (10, 15, 20, 25, 29)
SEED = 225040087


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def read_tokens(path):
    with path.open(encoding="utf-8") as source:
        header = source.readline().split()
        if len(header) != 2:
            raise ValueError(f"Invalid vector header: {path}")
        count, dimension = map(int, header)
        tokens = [line.split(maxsplit=1)[0] for line in source]
    if count != len(tokens) or count != len(set(tokens)):
        raise ValueError(f"Vector vocabulary count or uniqueness differs: {path}")
    return tokens, dimension


def stage_wall_seconds(path):
    starts = {}
    durations = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\[([^]]+)\] Stage (knn|simlex|analogy): ", line)
        if match:
            starts[match.group(2)] = datetime.fromisoformat(match.group(1))
        match = re.match(r"^\[([^]]+)\] Stage (knn|simlex|analogy) exit code: (\d+)", line)
        if match:
            name = match.group(2)
            if name not in starts:
                raise ValueError(f"Missing {name} start timestamp in {path}")
            durations[name] = {
                "wall_seconds": (datetime.fromisoformat(match.group(1)) - starts[name]).total_seconds(),
                "exit_code": int(match.group(3)),
            }
    if set(durations) != {"knn", "simlex", "analogy"}:
        raise ValueError(f"Missing stage timings in {path}")
    return durations


def main():
    manifest = json.loads((EXPERIMENT / "checkpoint_manifest.json").read_text())
    reached = sorted(map(int, manifest["milestones"]))
    if reached != list(EPOCHS) or (EXPERIMENT / "epoch_30").exists():
        raise ValueError(f"Expected actual reached checkpoints {EPOCHS}, got {reached}")
    with (EXPERIMENT / "training_metrics.csv").open(newline="") as source:
        losses = {int(row["epoch"]): float(row["mean_batch_loss"])
                  for row in csv.DictReader(source)}
    reference_tokens = None
    reference_dimension = None
    preflight = {"seed": SEED, "epochs": list(EPOCHS), "vectors": {},
                 "all_vocabularies_and_token_order_equal": True,
                 "all_embedding_dimensions_equal": True}
    for epoch in EPOCHS:
        directory = EXPERIMENT / f"epoch_{epoch}"
        vector = directory / "cbow.vec"
        checkpoint = directory / "checkpoint.pt"
        expected = manifest["milestones"][str(epoch)]
        if sha256(vector) != expected["vector_sha256"] or sha256(checkpoint) != expected["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint manifest hash mismatch at epoch {epoch}")
        tokens, dimension = read_tokens(vector)
        if reference_tokens is None:
            reference_tokens, reference_dimension = tokens, dimension
        elif tokens != reference_tokens or dimension != reference_dimension:
            raise ValueError(f"Vocabulary order or dimension differs at epoch {epoch}")
        if (directory / "evaluation").exists():
            raise FileExistsError(f"Refusing existing evaluation directory: {directory / 'evaluation'}")
        preflight["vectors"][str(epoch)] = {
            "path": str(vector.relative_to(ROOT)),
            "sha256": expected["vector_sha256"],
            "vocabulary_size": len(tokens), "dimension": dimension,
            "mean_batch_loss": losses[epoch],
        }
    write_json(COMPARISON / "preflight.json", preflight)

    environment = os.environ.copy()
    environment.update({"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                        "MPLBACKEND": "Agg", "MPLCONFIGDIR": "/private/tmp/ai-cbow-mplconfig",
                        "XDG_CACHE_HOME": "/private/tmp/ai-cbow-xdg-cache"})
    status = {"status": "running", "seed": SEED, "runs": []}
    write_json(COMPARISON / "batch_run_status.json", status)
    with (COMPARISON / "batch_run.log").open("w", encoding="utf-8", buffering=1) as log:
        for epoch in EPOCHS:
            directory = EXPERIMENT / f"epoch_{epoch}"
            expected = manifest["milestones"][str(epoch)]["vector_sha256"]
            command = [sys.executable, "-u", str(ROOT / "src/evaluate_all.py"),
                       "--vector-path", str(directory / "cbow.vec"),
                       "--output-dir", str(directory / "evaluation"),
                       "--model-name", f"cbow_seed42_epoch{epoch}",
                       "--seed", str(SEED), "--expected-sha256", expected]
            if epoch != 10:
                command += ["--reference-run", str(EXPERIMENT / "epoch_10/evaluation")]
            message = f"Epoch {epoch}: {' '.join(command)}"
            print(message, flush=True)
            log.write(message + "\n")
            start = time.perf_counter()
            start_timestamp = datetime.now(timezone.utc).isoformat()
            with subprocess.Popen(command, cwd=ROOT, env=environment,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                exit_code = process.wait()
            record = {"epoch": epoch, "command": command,
                      "started_at_utc": start_timestamp,
                      "ended_at_utc": datetime.now(timezone.utc).isoformat(),
                      "pipeline_wall_seconds": time.perf_counter() - start,
                      "exit_code": exit_code,
                      "output_dir": str((directory / "evaluation").relative_to(ROOT))}
            config_path = directory / "evaluation/evaluation_config.json"
            if config_path.is_file():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                record["pipeline_status"] = config["status"]
                record["stage_exit_codes"] = {name: item["exit_code"]
                                              for name, item in config["stages"].items()}
            if exit_code == 0:
                record["stage_wall_seconds"] = stage_wall_seconds(directory / "evaluation/run.log")
            status["runs"].append(record)
            if exit_code != 0:
                status["status"] = "failed"
                write_json(COMPARISON / "batch_run_status.json", status)
                raise RuntimeError(f"Epoch {epoch} evaluation failed with exit code {exit_code}")
            write_json(COMPARISON / "batch_run_status.json", status)
        status["status"] = "completed"
        write_json(COMPARISON / "batch_run_status.json", status)
        print("All five epoch evaluations completed", flush=True)
        log.write("All five epoch evaluations completed\n")


if __name__ == "__main__":
    main()
