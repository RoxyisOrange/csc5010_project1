"""Evaluate word similarity on the local three-column SimLex-999 file.

The default input is the frozen CBOW vector. Other vector/data/output paths are
accepted for future reproducible comparisons without changing evaluation math.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import spearmanr
import torch

from utils import load_pretrained


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VECTOR = (ROOT / "outputs/formal_training/cbow.vec").resolve()
DEFAULT_DATA = (ROOT / "materials/04_evaluation_data/simlex-999.txt").resolve()
DEFAULT_OUTPUT = (ROOT / "outputs/simlex").resolve()
FROZEN_VECTOR_SHA256 = "b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036"
CSV_FIELDS = [
    "original_line_number", "word1", "word2", "human_similarity",
    "coverage_status", "missing_words", "raw_cosine_similarity",
    "scaled_model_similarity",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-path", type=Path, default=DEFAULT_VECTOR)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=225040087)
    parser.add_argument("--expected-vector-sha256", default=None,
                        help="Optional expected hash for a custom vector. The frozen default is checked automatically.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print resolved arguments without loading inputs or writing results.")
    args = parser.parse_args()
    args.vector_path = args.vector_path.expanduser().resolve()
    args.data_path = args.data_path.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.expected_vector_sha256 is not None:
        value = args.expected_vector_sha256.lower()
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            parser.error("--expected-vector-sha256 must be 64 hexadecimal characters")
        args.expected_vector_sha256 = value
    return args


def read_pairs(path):
    """Keep physical one-based line numbers and original word/score fields."""
    pairs = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            fields = line.strip().split()
            if len(fields) != 3:
                raise ValueError(f"SimLex line {line_number}: expected exactly 3 fields, got {len(fields)}")
            word1, word2, score_text = fields
            try:
                score = float(score_text)
            except ValueError as error:
                raise ValueError(f"SimLex line {line_number}: invalid human score {score_text!r}") from error
            if not math.isfinite(score) or not 0.0 <= score <= 10.0:
                raise ValueError(f"SimLex line {line_number}: human score outside [0,10]: {score_text!r}")
            pairs.append({
                "original_line_number": line_number,
                "word1": word1,
                "word2": word2,
                "human_similarity": score_text,
                "human_score_number": score,
                "word1_lookup": word1.lower(),
                "word2_lookup": word2.lower(),
            })
    if not pairs:
        raise ValueError("SimLex data file is empty")
    return pairs


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def load_vectors(path, output_dir):
    with path.open(encoding="utf-8") as source:
        try:
            declared_count, declared_dim = map(int, source.readline().split())
        except ValueError as error:
            raise ValueError("Vector header must contain vocabulary size and dimension") from error
    vocab, embeddings = load_pretrained(str(path))
    if embeddings.ndim != 2 or embeddings.shape != (declared_count, declared_dim):
        raise ValueError(f"Vector header {(declared_count, declared_dim)} differs from loaded {tuple(embeddings.shape)}")
    if len(vocab.idx_to_token) != declared_count or len(vocab.token_to_idx) != declared_count:
        raise ValueError("Vector vocabulary has missing or duplicate tokens")
    if embeddings.device.type != "cpu":
        raise ValueError(f"Expected CPU vectors, found {embeddings.device}")

    # The original loader creates float32 tensors. Widening to float64 prevents
    # additional rounding during cosine arithmetic; the saved text is not rounded.
    vectors = embeddings.to(torch.float64)
    finite_by_row = torch.isfinite(vectors).all(dim=1)
    norms = torch.linalg.vector_norm(vectors, dim=1)
    nonfinite = torch.where(~finite_by_row)[0].tolist()
    zero_norm = torch.where(finite_by_row & (norms == 0))[0].tolist()
    if nonfinite or zero_norm:
        write_json(output_dir / "vector_anomalies.json", {
            "nonfinite_tokens": [vocab.idx_to_token[index] for index in nonfinite],
            "zero_norm_tokens": [vocab.idx_to_token[index] for index in zero_norm],
        })
        raise ValueError(f"Invalid vectors: {len(nonfinite)} nonfinite, {len(zero_norm)} zero norm; see vector_anomalies.json")
    return vocab, vectors, norms


def evaluate(args):
    expected_sha = args.expected_vector_sha256
    if args.vector_path == DEFAULT_VECTOR:
        if expected_sha is not None and expected_sha != FROZEN_VECTOR_SHA256:
            raise ValueError("Expected hash for frozen formal vector must match its approved SHA-256")
        expected_sha = FROZEN_VECTOR_SHA256
    actual_sha = sha256(args.vector_path)
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Vector SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
    data_sha = sha256(args.data_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_pairs(args.data_path)
    vocab, vectors, norms = load_vectors(args.vector_path, args.output_dir)
    vocabulary = vocab.token_to_idx
    valid = []
    rows = []
    missing_occurrences = Counter()
    missing_pair_counts = Counter()
    for pair in pairs:
        missing = [word for word in (pair["word1_lookup"], pair["word2_lookup"])
                   if word not in vocabulary]
        missing_occurrences.update(missing)
        missing_pair_counts.update(set(missing))
        row = {field: "" for field in CSV_FIELDS}
        row.update({
            "original_line_number": pair["original_line_number"],
            "word1": pair["word1"],
            "word2": pair["word2"],
            "human_similarity": pair["human_similarity"],
            "coverage_status": "valid" if not missing else "OOV",
            "missing_words": json.dumps(missing, ensure_ascii=False, separators=(",", ":")) if missing else "",
        })
        rows.append(row)
        if not missing:
            valid.append((pair, row))
    if len(valid) < 20:
        raise ValueError(f"Only {len(valid)} valid pairs; cannot sample 20 without replacement")

    first = torch.tensor([vocabulary[pair["word1_lookup"]] for pair, _ in valid], dtype=torch.long)
    second = torch.tensor([vocabulary[pair["word2_lookup"]] for pair, _ in valid], dtype=torch.long)
    numerators = torch.sum(vectors[first] * vectors[second], dim=1)
    denominators = norms[first] * norms[second]
    similarities = (numerators / denominators).tolist()
    if any(not math.isfinite(value) or not -1.0 - 1e-12 <= value <= 1.0 + 1e-12
           for value in similarities):
        raise ValueError("Nonfinite or out-of-range cosine similarity among valid pairs")
    for (_, row), cosine in zip(valid, similarities):
        row["raw_cosine_similarity"] = repr(cosine)
        row["scaled_model_similarity"] = repr((cosine + 1.0) * 5.0)

    human = [pair["human_score_number"] for pair, _ in valid]
    scaled = [(value + 1.0) * 5.0 for value in similarities]
    raw_result = spearmanr(human, similarities)
    scaled_result = spearmanr(human, scaled)
    raw_correlation = float(raw_result.statistic)
    scaled_correlation = float(scaled_result.statistic)
    if not math.isfinite(raw_correlation) or not math.isfinite(scaled_correlation):
        raise ValueError("Spearman correlation is nonfinite; check score variation")
    difference = abs(raw_correlation - scaled_correlation)
    if difference > 1e-12:
        raise ValueError(f"Raw/scaled Spearman mismatch: {difference}")

    sampled = random.Random(args.seed).sample(valid, k=20)
    sampled_rows = [dict(sample_order=index, **row)
                    for index, (_, row) in enumerate(sampled, start=1)]

    write_csv(args.output_dir / "simlex_results.csv", CSV_FIELDS, rows)
    write_csv(args.output_dir / "sampled_pairs.csv", ["sample_order", *CSV_FIELDS], sampled_rows)
    write_json(args.output_dir / "sampling_config.json", {
        "seed": args.seed,
        "seed_policy": "Project reproducibility convention; not required by the teacher for SimLex",
        "rng": "independent Python random.Random(seed)",
        "method": "sample(valid_pairs_in_original_file_order, k=20) without replacement",
        "sampling_pool": "all pairs where both lowercase lookup words are in the vector vocabulary",
        "sampling_pool_size": len(valid),
        "sample_size": len(sampled),
        "selected_original_line_numbers_in_draw_order": [
            pair["original_line_number"] for pair, _ in sampled
        ],
    })
    metrics = {
        "total_pairs": len(pairs),
        "valid_pairs": len(valid),
        "oov_pairs": len(pairs) - len(valid),
        "coverage_fraction": len(valid) / len(pairs),
        "coverage_percent": 100.0 * len(valid) / len(pairs),
        "missing_word_occurrences": dict(sorted(missing_occurrences.items())),
        "missing_word_pair_counts": dict(sorted(missing_pair_counts.items())),
        "unique_missing_words": len(missing_occurrences),
        "spearman_raw_cosine": raw_correlation,
        "spearman_scaled_model_similarity": scaled_correlation,
        "spearman_raw_scaled_difference": difference,
        "spearman_denominator_pairs": len(valid),
        "vector_anomaly_count": 0,
    }
    write_json(args.output_dir / "simlex_metrics.json", metrics)
    write_json(args.output_dir / "evaluation_config.json", {
        "vector_path": str(args.vector_path),
        "vector_sha256": actual_sha,
        "expected_vector_sha256": expected_sha,
        "data_path": str(args.data_path),
        "data_sha256": data_sha,
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "vocabulary_size": len(vocab),
        "embedding_dimension": vectors.shape[1],
        "vector_load": "original utils.load_pretrained, float32 text parse; widened to float64 for cosine arithmetic",
        "lookup_rule": "word.lower(), matching the original Reuters training preprocessing; explicit vocabulary membership, no UNK substitution",
        "device": "cpu",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "command": [sys.executable, *sys.argv],
    })
    print(json.dumps({
        "vector_sha256": actual_sha,
        "total_pairs": metrics["total_pairs"],
        "valid_pairs": metrics["valid_pairs"],
        "oov_pairs": metrics["oov_pairs"],
        "coverage_percent": metrics["coverage_percent"],
        "spearman": raw_correlation,
        "raw_scaled_spearman_difference": difference,
        "sampled_original_line_numbers": [pair["original_line_number"] for pair, _ in sampled],
    }, ensure_ascii=False, indent=2))


def main():
    args = parse_args()
    if args.dry_run:
        print(json.dumps({
            "vector_path": str(args.vector_path),
            "data_path": str(args.data_path),
            "output_dir": str(args.output_dir),
            "seed": args.seed,
            "expected_vector_sha256": args.expected_vector_sha256 or (
                FROZEN_VECTOR_SHA256 if args.vector_path == DEFAULT_VECTOR else None
            ),
            "dry_run": True,
        }, ensure_ascii=False, indent=2))
        return
    evaluate(args)


if __name__ == "__main__":
    main()
