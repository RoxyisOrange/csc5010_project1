"""Run the three accepted CBOW evaluations without changing their algorithms."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VECTOR = (ROOT / "outputs/formal_training/cbow.vec").resolve()
DEFAULT_OUTPUT = (ROOT / "outputs/pipeline_validation/baseline_10epoch").resolve()
SIMLEX_DATA = (ROOT / "materials/04_evaluation_data/simlex-999.txt").resolve()
ANALOGY_DATA = (ROOT / "materials/04_evaluation_data/analogical reasoning task.txt").resolve()
KNN_SOURCE = (ROOT / "materials/03_evaluation_code/evaluateCD.py").resolve()
FROZEN_SHA256 = "b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036"
PROTECTED_OUTPUTS = tuple((ROOT / "outputs" / name).resolve() for name in
                          ("formal_training", "knn", "simlex", "analogy",
                           "smoke_test", "mps_smoke_test"))
CSV_FIELDS = [
    "model_name", "vector_sha256", "vocabulary_size", "embedding_dimension",
    "knn_valid_queries", "knn_total_queries", "knn_coverage", "knn_mean_cosine_similarity",
    "simlex_valid_pairs", "simlex_total_pairs", "simlex_coverage", "simlex_spearman",
    "analogy_valid_questions", "analogy_total_questions", "analogy_coverage",
    "analogy_correct_predictions", "analogy_overall_accuracy",
    "semantic_valid_questions", "semantic_correct_predictions", "semantic_accuracy",
    "syntactic_valid_questions", "syntactic_correct_predictions", "syntactic_accuracy",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-path", type=Path, default=DEFAULT_VECTOR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=225040087)
    parser.add_argument("--expected-sha256", default=None)
    parser.add_argument("--model-name", default="baseline_10epoch")
    parser.add_argument("--reference-run", type=Path, default=None,
                        help="Optional completed evaluation directory for common-valid-sample comparison.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.vector_path = args.vector_path.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.reference_run is not None:
        args.reference_run = args.reference_run.expanduser().resolve()
    if args.expected_sha256 is not None:
        args.expected_sha256 = args.expected_sha256.lower()
        if not re.fullmatch(r"[0-9a-f]{64}", args.expected_sha256):
            parser.error("--expected-sha256 must be 64 hexadecimal characters")
    if not args.model_name.strip():
        parser.error("--model-name cannot be empty")
    return args


def inspect_vector(path):
    """Check text format and derive shape without assuming baseline dimensions."""
    if not path.is_file():
        raise FileNotFoundError(f"Vector file does not exist: {path}")
    with path.open(encoding="utf-8") as source:
        header = source.readline().split()
        if len(header) != 2:
            raise ValueError("Vector header must have exactly two integers")
        try:
            declared_count, dimension = (int(value) for value in header)
        except ValueError as error:
            raise ValueError("Vector header must have exactly two integers") from error
        if declared_count <= 0 or dimension <= 0:
            raise ValueError("Vector shape must be positive")
        seen = set()
        count = 0
        for line_number, line in enumerate(source, start=2):
            fields = line.split()
            if len(fields) != dimension + 1:
                raise ValueError(f"Vector line {line_number}: expected token + {dimension} values, got {len(fields)} fields")
            token = fields[0]
            if token in seen:
                raise ValueError(f"Vector line {line_number}: duplicate token {token!r}")
            seen.add(token)
            try:
                values = [float(value) for value in fields[1:]]
            except ValueError as error:
                raise ValueError(f"Vector line {line_number}: invalid float") from error
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Vector line {line_number}: nonfinite value")
            if not any(value != 0.0 for value in values):
                raise ValueError(f"Vector line {line_number}: zero vector")
            count += 1
    if count != declared_count:
        raise ValueError(f"Vector header declares {declared_count} tokens but file contains {count}")
    return {"vocabulary_size": count, "embedding_dimension": dimension,
            "vector_sha256": sha256(path), "vector_bytes": path.stat().st_size}


def check_destination(path, vector_path, reference_run):
    for protected in PROTECTED_OUTPUTS:
        if path == protected or protected in path.parents:
            raise ValueError(f"Output would change frozen artifacts: {path}")
    for source in (vector_path, SIMLEX_DATA, ANALOGY_DATA, KNN_SOURCE):
        if path == source or path in source.parents:
            raise ValueError(f"Output path encloses an input: {path}")
    if reference_run is not None and (path == reference_run or path in reference_run.parents or reference_run in path.parents):
        raise ValueError("Output path must not overwrite reference results")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Output directory already exists and is not empty: {path}")


def stage_commands(args, vector_hash):
    common = ["--vector-path", str(args.vector_path), "--seed", str(args.seed),
              "--expected-vector-sha256", vector_hash]
    return [
        ("knn", [sys.executable, "-u", str(ROOT / "src/evaluate_knn.py"),
                 *common, "--output-dir", str(args.output_dir / "knn")]),
        ("simlex", [sys.executable, "-u", str(ROOT / "src/evaluate_simlex.py"),
                    *common, "--data-path", str(SIMLEX_DATA),
                    "--output-dir", str(args.output_dir / "simlex")]),
        ("analogy", [sys.executable, "-u", str(ROOT / "src/evaluate_analogy.py"),
                     *common, "--data-path", str(ANALOGY_DATA),
                     "--output-dir", str(args.output_dir / "analogy")]),
    ]


def make_metrics(output_dir, model_name, vector_info):
    knn = read_json(output_dir / "knn/knn_metrics.json")
    simlex = read_json(output_dir / "simlex/simlex_metrics.json")
    analogy = read_json(output_dir / "analogy/analogy_metrics.json")
    semantic = analogy["semantic"]
    syntactic = analogy["syntactic"]
    metrics = {
        "model_name": model_name,
        "vector_sha256": vector_info["vector_sha256"],
        "vocabulary_size": vector_info["vocabulary_size"],
        "embedding_dimension": vector_info["embedding_dimension"],
        "knn_valid_queries": knn["valid_queries"],
        "knn_total_queries": knn["requested_queries"],
        "knn_coverage": knn["coverage_fraction"],
        "knn_mean_cosine_similarity": knn["overall_mean_top10_cosine"],
        "simlex_valid_pairs": simlex["valid_pairs"],
        "simlex_total_pairs": simlex["total_pairs"],
        "simlex_coverage": simlex["coverage_fraction"],
        "simlex_spearman": simlex["spearman_raw_cosine"],
        "analogy_valid_questions": analogy["valid_questions"],
        "analogy_total_questions": analogy["total_questions"],
        "analogy_coverage": analogy["coverage_fraction"],
        "analogy_correct_predictions": analogy["correct_predictions"],
        "analogy_overall_accuracy": analogy["top1_accuracy"],
        "semantic_valid_questions": semantic["valid_questions"],
        "semantic_correct_predictions": semantic["correct_predictions"],
        "semantic_accuracy": semantic["top1_accuracy"],
        "syntactic_valid_questions": syntactic["valid_questions"],
        "syntactic_correct_predictions": syntactic["correct_predictions"],
        "syntactic_accuracy": syntactic["top1_accuracy"],
    }
    if knn["formal_vector_sha256"] != metrics["vector_sha256"]:
        raise ValueError("KNN vector hash differs from pipeline input")
    for stage in ("simlex", "analogy"):
        config = read_json(output_dir / stage / "evaluation_config.json")
        if config["vector_sha256"] != metrics["vector_sha256"]:
            raise ValueError(f"{stage} vector hash differs from pipeline input")
    if analogy["vocabulary_size"] != metrics["vocabulary_size"] or analogy["embedding_dimension"] != metrics["embedding_dimension"]:
        raise ValueError("Analogy vector shape differs from pipeline inspection")
    if knn["candidate_vocabulary_size_before_self_exclusion"] != metrics["vocabulary_size"]:
        raise ValueError("KNN vocabulary size differs from pipeline inspection")
    simlex_config = read_json(output_dir / "simlex/evaluation_config.json")
    if simlex_config["vocabulary_size"] != metrics["vocabulary_size"] or simlex_config["embedding_dimension"] != metrics["embedding_dimension"]:
        raise ValueError("SimLex vector shape differs from pipeline inspection")
    return metrics


def write_summary(output_dir, metrics):
    write_json(output_dir / "all_metrics.json", metrics)
    with (output_dir / "evaluation_summary.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerow(metrics)
    lines = [
        f"# 统一评估结果：{metrics['model_name']}", "",
        f"词向量 SHA-256：`{metrics['vector_sha256']}`；词表 {metrics['vocabulary_size']} 词，维度 {metrics['embedding_dimension']}。", "",
        "| 实验 | 有效/总数 | 覆盖率 | 指标 |", "| --- | ---: | ---: | ---: |",
        f"| KNN | {metrics['knn_valid_queries']}/{metrics['knn_total_queries']} | {metrics['knn_coverage']:.6%} | 平均余弦 {metrics['knn_mean_cosine_similarity']:.12f} |",
        f"| SimLex-999 | {metrics['simlex_valid_pairs']}/{metrics['simlex_total_pairs']} | {metrics['simlex_coverage']:.6%} | Spearman ρ {metrics['simlex_spearman']:.12f} |",
        f"| 类比 | {metrics['analogy_valid_questions']}/{metrics['analogy_total_questions']} | {metrics['analogy_coverage']:.6%} | Top-1 {metrics['analogy_correct_predictions']}/{metrics['analogy_valid_questions']} = {metrics['analogy_overall_accuracy']:.6%} |",
        "",
        f"语义类：{metrics['semantic_correct_predictions']}/{metrics['semantic_valid_questions']}，准确率 {metrics['semantic_accuracy']:.6%}。句法类：{metrics['syntactic_correct_predictions']}/{metrics['syntactic_valid_questions']}，准确率 {metrics['syntactic_accuracy']:.6%}。", "",
        "各实验的逐项结果、抽样、图及绘图原始数据分别位于 `knn/`、`simlex/`、`analogy/`。KNN 平均余弦、SimLex 排名相关系数和类比准确率含义不同，不合成为总分。", "",
    ]
    (output_dir / "evaluation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def compare_common_valid(current, reference):
    """Compare on the intersection only; each run keeps its own formal metric."""
    from scipy.stats import spearmanr

    current_knn = read_json(current / "knn/knn_metrics.json")
    reference_knn = read_json(reference / "knn/knn_metrics.json")
    if current_knn["teacher_query_source_sha256"] != reference_knn["teacher_query_source_sha256"]:
        raise ValueError("KNN query sources differ; common-sample comparison is invalid")
    for stage in ("simlex", "analogy"):
        left = read_json(current / stage / "evaluation_config.json")
        right = read_json(reference / stage / "evaluation_config.json")
        if left["data_sha256"] != right["data_sha256"]:
            raise ValueError(f"{stage} teacher data hashes differ; common-sample comparison is invalid")

    k_left = {row["query"]: row for row in read_csv(current / "knn/knn_query_summary.csv") if row["status"] == "valid"}
    k_right = {row["query"]: row for row in read_csv(reference / "knn/knn_query_summary.csv") if row["status"] == "valid"}
    s_left = {int(row["original_line_number"]): row for row in read_csv(current / "simlex/simlex_results.csv") if row["coverage_status"] == "valid"}
    s_right = {int(row["original_line_number"]): row for row in read_csv(reference / "simlex/simlex_results.csv") if row["coverage_status"] == "valid"}
    a_left = {int(row["original_line_number"]): row for row in read_csv(current / "analogy/analogy_results.csv") if row["coverage_status"] == "valid"}
    a_right = {int(row["original_line_number"]): row for row in read_csv(reference / "analogy/analogy_results.csv") if row["coverage_status"] == "valid"}
    common = {
        "knn_queries": sorted(k_left.keys() & k_right.keys()),
        "simlex_original_line_numbers": sorted(s_left.keys() & s_right.keys()),
        "analogy_original_line_numbers": sorted(a_left.keys() & a_right.keys()),
    }
    write_json(current / "common_valid_samples.json", {
        "reference_run": str(reference),
        "current_valid_counts": {"knn": len(k_left), "simlex": len(s_left), "analogy": len(a_left)},
        "reference_valid_counts": {"knn": len(k_right), "simlex": len(s_right), "analogy": len(a_right)},
        "intersection": common,
    })

    def score(knn, simlex, analogy):
        k = [float(knn[word]["mean_top10_cosine"]) for word in common["knn_queries"]]
        s = [simlex[line] for line in common["simlex_original_line_numbers"]]
        a = [analogy[line] for line in common["analogy_original_line_numbers"]]
        if len(s) >= 2:
            rho = float(spearmanr([float(row["human_similarity"]) for row in s],
                                  [float(row["raw_cosine_similarity"]) for row in s]).statistic)
            if not math.isfinite(rho):
                rho = None
        else:
            rho = None
        correct = sum(row["correct"] == "Correct" for row in a)
        groups = {}
        for group in ("Semantic", "Syntactic"):
            subset = [row for row in a if row["group"] == group]
            group_correct = sum(row["correct"] == "Correct" for row in subset)
            groups[group.lower()] = {"valid": len(subset), "correct": group_correct,
                                     "accuracy": group_correct / len(subset) if subset else None}
        return {"knn_mean_cosine": math.fsum(k) / len(k) if k else None,
                "simlex_spearman": rho,
                "analogy_correct": correct,
                "analogy_accuracy": correct / len(a) if a else None,
                **groups}

    write_json(current / "common_sample_metrics.json", {
        "scope": "Intersection of valid teacher queries/pairs/questions; formal full-valid-set metrics remain in all_metrics.json",
        "candidate_set_note": "For different vocabularies, matching KNN queries and analogy questions does not by itself make their candidate vocabularies identical; do not attribute remaining differences solely to vector quality.",
        "same_vector_sha256": current_knn["formal_vector_sha256"] == reference_knn["formal_vector_sha256"],
        "common_counts": {key: len(value) for key, value in common.items()},
        "current": score(k_left, s_left, a_left),
        "reference": score(k_right, s_right, a_right),
        "random_display_samples_comparable": {
            "knn": read_json(current / "knn/sampled_queries.json")["selected_queries"] == read_json(reference / "knn/sampled_queries.json")["selected_queries"],
            "simlex": [row["original_line_number"] for row in read_csv(current / "simlex/sampled_pairs.csv")] == [row["original_line_number"] for row in read_csv(reference / "simlex/sampled_pairs.csv")],
            "analogy": [row["original_line_number"] for row in read_csv(current / "analogy/sampled_questions.csv")] == [row["original_line_number"] for row in read_csv(reference / "analogy/sampled_questions.csv")],
            "plot_cases": [row["original_line_number"] for row in read_csv(current / "analogy/sampled_plot_cases.csv")] == [row["original_line_number"] for row in read_csv(reference / "analogy/sampled_plot_cases.csv")],
        },
    })


def main():
    args = parse_args()
    check_destination(args.output_dir, args.vector_path, args.reference_run)
    for data in (KNN_SOURCE, SIMLEX_DATA, ANALOGY_DATA):
        if not data.is_file():
            raise FileNotFoundError(f"Teacher input is missing: {data}")
    vector_info = inspect_vector(args.vector_path)
    expected = args.expected_sha256
    if args.vector_path == DEFAULT_VECTOR:
        if expected is not None and expected != FROZEN_SHA256:
            raise ValueError("Expected hash for frozen formal vector conflicts with approved SHA-256")
        expected = FROZEN_SHA256
    if expected is not None and vector_info["vector_sha256"] != expected:
        raise ValueError(f"Vector SHA-256 mismatch: expected {expected}, got {vector_info['vector_sha256']}")
    if args.reference_run is not None and not all((args.reference_run / name).is_dir() for name in ("knn", "simlex", "analogy")):
        raise FileNotFoundError(f"Reference run must contain knn/, simlex/, analogy/: {args.reference_run}")
    commands = stage_commands(args, vector_info["vector_sha256"])
    config = {
        "status": "dry_run" if args.dry_run else "running",
        "model_name": args.model_name,
        "vector_path": str(args.vector_path),
        **vector_info,
        "expected_sha256": expected,
        "seed": args.seed,
        "output_dir": str(args.output_dir),
        "reference_run": str(args.reference_run) if args.reference_run else None,
        "teacher_inputs": {"knn_source": {"path": str(KNN_SOURCE), "sha256": sha256(KNN_SOURCE)},
                           "simlex": {"path": str(SIMLEX_DATA), "sha256": sha256(SIMLEX_DATA)},
                           "analogy": {"path": str(ANALOGY_DATA), "sha256": sha256(ANALOGY_DATA)}},
        "python_executable": sys.executable,
        "stages": {name: {"command": command, "status": "pending", "exit_code": None}
                   for name, command in commands},
        "calculation_policy": "Call the accepted stage scripts unchanged except KNN path/output/seed parameterization; each stage applies its own validated OOV, precision, tie and sampling rules.",
    }
    if args.dry_run:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "evaluation_config.json", config)
    environment = os.environ.copy()
    environment.update({"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                        "MPLBACKEND": "Agg", "MPLCONFIGDIR": "/private/tmp/ai-cbow-mplconfig",
                        "XDG_CACHE_HOME": "/private/tmp/ai-cbow-xdg-cache"})
    with (args.output_dir / "run.log").open("w", encoding="utf-8", buffering=1) as log:
        def report(message):
            line = f"[{datetime.now(timezone.utc).isoformat()}] {message}"
            print(line, flush=True)
            log.write(line + "\n")

        report(f"Starting {args.model_name}; vector SHA-256 {vector_info['vector_sha256']}")
        report(f"Vocabulary {vector_info['vocabulary_size']}, dimension {vector_info['embedding_dimension']}, seed {args.seed}")
        for name, command in commands:
            stage_dir = args.output_dir / name
            stage_dir.mkdir()
            config["stages"][name]["status"] = "running"
            write_json(args.output_dir / "evaluation_config.json", config)
            report(f"Stage {name}: {subprocess.list2cmdline(command)}")
            with (stage_dir / "run.log").open("w", encoding="utf-8", buffering=1) as stage_log:
                try:
                    process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                               stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, text=True,
                                               bufsize=1)
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        stage_log.write(line)
                    exit_code = process.wait()
                except Exception as error:
                    config["stages"][name].update(status="failed", error=str(error))
                    config["status"] = "failed"
                    write_json(args.output_dir / "evaluation_config.json", config)
                    report(f"Stage {name} failed to start or stream: {error}")
                    raise
            config["stages"][name].update(status="completed" if exit_code == 0 else "failed",
                                           exit_code=exit_code)
            write_json(args.output_dir / "evaluation_config.json", config)
            report(f"Stage {name} exit code: {exit_code}")
            if exit_code != 0:
                config["status"] = "failed"
                write_json(args.output_dir / "evaluation_config.json", config)
                raise RuntimeError(f"Stage {name} failed with exit code {exit_code}; see {stage_dir / 'run.log'}")
        try:
            metrics = make_metrics(args.output_dir, args.model_name, vector_info)
            if args.reference_run is not None:
                compare_common_valid(args.output_dir, args.reference_run)
            write_summary(args.output_dir, metrics)
        except Exception as error:
            config["status"] = "failed"
            config["aggregation_error"] = str(error)
            write_json(args.output_dir / "evaluation_config.json", config)
            report(f"Aggregation failed: {error}")
            raise
        config["status"] = "completed"
        write_json(args.output_dir / "evaluation_config.json", config)
        report("All three evaluations completed; summary files written")


if __name__ == "__main__":
    main()
