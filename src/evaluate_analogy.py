"""Evaluate word analogies with the frozen CBOW vectors by default."""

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from utils import load_pretrained


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VECTOR = (ROOT / "outputs/formal_training/cbow.vec").resolve()
DEFAULT_DATA = (ROOT / "materials/04_evaluation_data/analogical reasoning task.txt").resolve()
DEFAULT_OUTPUT = (ROOT / "outputs/analogy").resolve()
FROZEN_VECTOR_SHA256 = "b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036"
SEMANTIC_CATEGORIES = (
    "capital-common-countries", "capital-world", "currency",
    "city-in-state", "family",
)
RESULT_FIELDS = [
    "original_line_number", "category", "group", "original_question",
    "A_original", "B_original", "C_original", "D_original",
    "A_lookup", "B_lookup", "C_lookup", "D_lookup",
    "coverage_status", "missing_words", "predicted_word", "correct",
    "cosine_predicted_to_retrieved", "cosine_predicted_to_ground_truth",
]
PLOT_CASE_FIELDS = [
    "category", "selection_status", "original_line_number", "A", "B", "C",
    "ground_truth_D", "predicted_word", "correct", "plot_data_file",
    "search_figure", "ground_truth_figure", "ground_truth_skipped_duplicate",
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


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-path", type=Path, default=DEFAULT_VECTOR)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=225040087)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--include-combined", action="store_true",
                        help="Also produce optional three-line plots for incorrect selected cases.")
    parser.add_argument("--expected-vector-sha256", default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="Resolve arguments without reading vectors, evaluating, or writing results.")
    args = parser.parse_args()
    args.vector_path = args.vector_path.expanduser().resolve()
    args.data_path = args.data_path.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.expected_vector_sha256 is not None:
        value = args.expected_vector_sha256.lower()
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            parser.error("--expected-vector-sha256 must be 64 hexadecimal characters")
        args.expected_vector_sha256 = value
    return args


def read_questions(path):
    categories = []
    questions = []
    current_category = None
    current_group = None
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            raw = line.rstrip("\r\n")
            stripped = raw.strip()
            if stripped.startswith(":"):
                name = stripped[1:].strip()
                if not name or name in {entry["category"] for entry in categories}:
                    raise ValueError(f"Invalid or duplicate category on line {line_number}")
                current_category = name
                current_group = "Semantic" if name in SEMANTIC_CATEGORIES else "Syntactic"
                categories.append({"category": name, "group": current_group,
                                   "heading_line_number": line_number,
                                   "original_heading": raw})
                continue
            if current_category is None:
                raise ValueError(f"Question before first category on line {line_number}")
            words = stripped.split()
            if len(words) != 4:
                raise ValueError(f"Expected A B C D on line {line_number}; got {len(words)} fields")
            row = {field: "" for field in RESULT_FIELDS}
            row.update({
                "original_line_number": line_number,
                "category": current_category,
                "group": current_group,
                "original_question": raw,
            })
            for label, word in zip("ABCD", words):
                row[f"{label}_original"] = word
                row[f"{label}_lookup"] = word.lower()
            questions.append(row)
    if not questions or not categories:
        raise ValueError("Analogy input has no categories or questions")
    return categories, questions


def load_vectors(path, output_dir):
    with path.open(encoding="utf-8") as source:
        try:
            expected_rows, expected_dim = map(int, source.readline().split())
        except ValueError as error:
            raise ValueError("Vector header must contain vocabulary size and dimension") from error
    vocab, embeddings = load_pretrained(str(path))
    if embeddings.ndim != 2 or tuple(embeddings.shape) != (expected_rows, expected_dim):
        raise ValueError("Vector header does not match loaded matrix")
    if len(vocab.idx_to_token) != expected_rows or len(vocab.token_to_idx) != expected_rows:
        raise ValueError("Vector vocabulary contains duplicate or missing tokens")
    if embeddings.device.type != "cpu":
        raise ValueError("Analogy evaluation requires CPU vectors")
    vectors = embeddings.to(torch.float64)
    finite_rows = torch.isfinite(vectors).all(dim=1)
    norms = torch.linalg.vector_norm(vectors, dim=1)
    nonfinite = torch.where(~finite_rows)[0].tolist()
    zero_norm = torch.where(finite_rows & (norms == 0))[0].tolist()
    if nonfinite or zero_norm:
        write_json(output_dir / "vector_anomalies.json", {
            "nonfinite_tokens": [vocab.idx_to_token[index] for index in nonfinite],
            "zero_norm_tokens": [vocab.idx_to_token[index] for index in zero_norm],
        })
        raise ValueError("Nonfinite or zero-norm vocabulary vectors; see vector_anomalies.json")
    return vocab, vectors, vectors / norms[:, None]


def score_questions(questions, vocab, vectors, normalized_candidates, batch_size,
                    output_dir):
    token_to_idx = vocab.token_to_idx
    valid = []
    for row in questions:
        missing = [row[f"{label}_lookup"] for label in "ABCD"
                   if row[f"{label}_lookup"] not in token_to_idx]
        row["coverage_status"] = "valid" if not missing else "OOV"
        row["missing_words"] = (json.dumps(missing, ensure_ascii=False,
                                           separators=(",", ":")) if missing else "")
        if not missing:
            valid.append(row)
    anomalies = []
    total_batches = math.ceil(len(valid) / batch_size)
    print(f"Evaluable questions: {len(valid)}; CPU search batches: {total_batches}", flush=True)
    for start in range(0, len(valid), batch_size):
        batch = valid[start:start + batch_size]
        indices = {
            label: torch.tensor([token_to_idx[row[f"{label}_lookup"]] for row in batch],
                                dtype=torch.long)
            for label in "ABCD"
        }
        # Input vectors remain unnormalized for B - A + C.
        predicted = vectors[indices["B"]] - vectors[indices["A"]] + vectors[indices["C"]]
        predicted_norms = torch.linalg.vector_norm(predicted, dim=1)
        bad = torch.where(~torch.isfinite(predicted).all(dim=1)
                          | ~torch.isfinite(predicted_norms)
                          | (predicted_norms == 0))[0].tolist()
        if bad:
            anomalies.extend({"original_line_number": batch[position]["original_line_number"],
                              "reason": "nonfinite_or_zero_norm_predicted_vector"}
                             for position in bad)
            write_json(output_dir / "prediction_anomalies.json", anomalies)
            raise ValueError("Invalid predicted vector; see prediction_anomalies.json")
        normalized_predictions = predicted / predicted_norms[:, None]
        scores = normalized_predictions @ normalized_candidates.T
        row_indices = torch.arange(len(batch))
        for label in "ABC":
            scores[row_indices, indices[label]] = -math.inf
        # torch.argmax returns the first maximum, hence the lowest original
        # vocabulary index wins exact ties. D is never removed from candidates.
        retrieved_indices = torch.argmax(scores, dim=1)
        retrieved_scores = scores[row_indices, retrieved_indices]
        truth_scores = torch.sum(normalized_predictions
                                 * normalized_candidates[indices["D"]], dim=1)
        for position, row in enumerate(batch):
            prediction = vocab.idx_to_token[int(retrieved_indices[position])]
            top_similarity = float(retrieved_scores[position])
            truth_similarity = float(truth_scores[position])
            if not all(math.isfinite(value) and -1.0 - 1e-12 <= value <= 1.0 + 1e-12
                       for value in (top_similarity, truth_similarity)):
                anomalies.append({"original_line_number": row["original_line_number"],
                                  "reason": "nonfinite_or_out_of_range_cosine"})
                write_json(output_dir / "prediction_anomalies.json", anomalies)
                raise ValueError("Invalid analogy similarity; see prediction_anomalies.json")
            row["predicted_word"] = prediction
            row["correct"] = "Correct" if prediction == row["D_lookup"] else "Incorrect"
            row["cosine_predicted_to_retrieved"] = repr(top_similarity)
            row["cosine_predicted_to_ground_truth"] = repr(truth_similarity)
        batch_number = start // batch_size + 1
        if batch_number % 20 == 0 or batch_number == total_batches:
            print(f"Search batch {batch_number}/{total_batches} complete", flush=True)
    return valid


def summarize_category(rows, category, group, level):
    total = len(rows)
    valid = sum(row["coverage_status"] == "valid" for row in rows)
    correct = sum(row["correct"] == "Correct" for row in rows)
    return {
        "level": level,
        "category": category,
        "group": group,
        "total_questions": total,
        "valid_questions": valid,
        "oov_questions": total - valid,
        "coverage_fraction": valid / total if total else None,
        "correct_predictions": correct,
        "incorrect_predictions": valid - correct,
        "top1_accuracy": correct / valid if valid else None,
    }


def category_statistics(categories, questions):
    result = []
    for entry in categories:
        name = entry["category"]
        result.append(summarize_category(
            [row for row in questions if row["category"] == name],
            name, entry["group"], "category",
        ))
    for group in ("Semantic", "Syntactic"):
        result.append(summarize_category(
            [row for row in questions if row["group"] == group],
            group, group, "group",
        ))
    return result


def write_category_csv(path, statistics):
    fields = ["level", "category", "group", "total_questions", "valid_questions",
              "oov_questions", "coverage_fraction", "correct_predictions",
              "incorrect_predictions", "top1_accuracy"]
    rows = [{key: "" if value is None else value for key, value in item.items()}
            for item in statistics]
    write_csv(path, fields, rows)


def plot_case(data, mode, target):
    if mode not in {"search", "ground_truth", "combined"}:
        raise ValueError(f"Unknown comparison mode: {mode}")
    dimensionality = data["vector_dimension"]
    x = np.arange(1, dimensionality + 1)
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafb")
    ax.plot(x, data["predicted_vector"], color="#175b8c", linewidth=1.55,
            label="Predicted vector: B - A + C")
    if mode in {"search", "combined"}:
        ax.plot(x, data["retrieved_word_vector"], color="#cb6540",
                linewidth=1.3, linestyle="--",
                label=f'Retrieved word: {data["predicted_word"]}')
    if mode in {"ground_truth", "combined"}:
        ax.plot(x, data["ground_truth_vector"], color="#367d59",
                linewidth=1.3, linestyle="-.",
                label=f'Ground truth: {data["ground_truth_D"]}')
    ax.set_xlim(1, dimensionality)
    ax.set_xticks(sorted(set(int(value) for value in
                             np.linspace(1, dimensionality, min(9, dimensionality)))))
    ax.set_xlabel("Embedding dimension index")
    ax.set_ylabel("Raw vector component value")
    ax.grid(color="#dce5e9", linewidth=0.65, alpha=0.85)
    ax.set_axisbelow(True)
    ax.legend(loc="best", fontsize=8.5)
    title = (f'{data["category"]} | {data["A"]}:{data["B"]} :: '
             f'{data["C"]}:{data["ground_truth_D"]}')
    subtitle = (f'Retrieved: {data["predicted_word"]} | {data["correct"]} '
                f'| {mode.replace("_", " ").title()}')
    ax.set_title(title + "\n" + subtitle, fontsize=12, pad=14)
    fig.tight_layout()
    fig.savefig(target, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)


def create_plot_cases(categories, valid, seed, vocab, vectors, output_dir,
                      include_combined):
    by_category = {name: [] for name in SEMANTIC_CATEGORIES}
    for row in valid:
        if row["category"] in by_category:
            by_category[row["category"]].append(row)
    rng = random.Random(seed)
    plot_dir = output_dir / "figures"
    data_dir = output_dir / "plot_data"
    plot_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    selections = []
    manifest = []
    for category in SEMANTIC_CATEGORIES:
        pool = by_category[category]
        selection = {field: "" for field in PLOT_CASE_FIELDS}
        selection["category"] = category
        if not pool:
            selection["selection_status"] = "no_valid_question"
            selections.append(selection)
            continue
        row = rng.choice(pool)
        token_to_idx = vocab.token_to_idx
        a, b, c, d = (row[f"{label}_lookup"] for label in "ABCD")
        predicted_word = row["predicted_word"]
        predicted = vectors[token_to_idx[b]] - vectors[token_to_idx[a]] + vectors[token_to_idx[c]]
        data = {
            "original_line_number": row["original_line_number"],
            "category": category,
            "A": a, "B": b, "C": c, "ground_truth_D": d,
            "original_question": row["original_question"],
            "predicted_word": predicted_word,
            "correct": row["correct"],
            "vector_dimension": int(vectors.shape[1]),
            "predicted_vector": predicted.tolist(),
            "retrieved_word_vector": vectors[token_to_idx[predicted_word]].tolist(),
            "ground_truth_vector": vectors[token_to_idx[d]].tolist(),
            "cosine_predicted_to_retrieved": float(row["cosine_predicted_to_retrieved"]),
            "cosine_predicted_to_ground_truth": float(row["cosine_predicted_to_ground_truth"]),
        }
        data_path = data_dir / f"{category}.json"
        write_json(data_path, data)
        base = {"category": category, "original_line_number": row["original_line_number"],
                "plot_data_file": str(data_path.relative_to(output_dir)),
                "plot_data_sha256": sha256(data_path),
                "vector_dimension": int(vectors.shape[1])}
        search_path = plot_dir / f"{category}_search.png"
        plot_case(data, "search", search_path)
        manifest.append({**base, "mode": "search",
                         "figure": str(search_path.relative_to(output_dir)),
                         "displayed_vector_keys": ["predicted_vector", "retrieved_word_vector"]})
        ground_path = ""
        duplicate = predicted_word == d
        if not duplicate:
            target = plot_dir / f"{category}_ground_truth.png"
            plot_case(data, "ground_truth", target)
            ground_path = str(target.relative_to(output_dir))
            manifest.append({**base, "mode": "ground_truth",
                             "figure": ground_path,
                             "displayed_vector_keys": ["predicted_vector", "ground_truth_vector"]})
        if include_combined and not duplicate:
            target = plot_dir / f"{category}_combined.png"
            plot_case(data, "combined", target)
            manifest.append({**base, "mode": "combined",
                             "figure": str(target.relative_to(output_dir)),
                             "displayed_vector_keys": ["predicted_vector", "retrieved_word_vector",
                                                       "ground_truth_vector"]})
        selection.update({
            "selection_status": "selected",
            "original_line_number": row["original_line_number"],
            "A": a, "B": b, "C": c, "ground_truth_D": d,
            "predicted_word": predicted_word, "correct": row["correct"],
            "plot_data_file": str(data_path.relative_to(output_dir)),
            "search_figure": str(search_path.relative_to(output_dir)),
            "ground_truth_figure": ground_path,
            "ground_truth_skipped_duplicate": duplicate,
        })
        selections.append(selection)
    write_csv(output_dir / "sampled_plot_cases.csv", PLOT_CASE_FIELDS, selections)
    write_json(output_dir / "figure_manifest.json", manifest)
    return selections, manifest


def evaluate(args):
    expected_sha = args.expected_vector_sha256
    if args.vector_path == DEFAULT_VECTOR:
        if expected_sha is not None and expected_sha != FROZEN_VECTOR_SHA256:
            raise ValueError("Expected hash for frozen vector conflicts with approved SHA-256")
        expected_sha = FROZEN_VECTOR_SHA256
    vector_sha = sha256(args.vector_path)
    if expected_sha is not None and vector_sha != expected_sha:
        raise ValueError(f"Vector SHA-256 mismatch: expected {expected_sha}, got {vector_sha}")
    data_sha = sha256(args.data_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    categories, questions = read_questions(args.data_path)
    vocab, vectors, normalized_candidates = load_vectors(args.vector_path, args.output_dir)
    valid = score_questions(questions, vocab, vectors, normalized_candidates,
                            args.batch_size, args.output_dir)
    write_csv(args.output_dir / "analogy_results.csv", RESULT_FIELDS, questions)
    category_rows = category_statistics(categories, questions)
    write_category_csv(args.output_dir / "category_metrics.csv", category_rows)
    total = summarize_category(questions, "Overall", "Overall", "overall")
    missing_occurrences = Counter()
    for row in questions:
        if row["coverage_status"] == "OOV":
            missing_occurrences.update(json.loads(row["missing_words"]))
    special_tokens = [word for word in vocab.idx_to_token
                      if word.startswith("<") and word.endswith(">")]
    special_predictions = Counter(row["predicted_word"] for row in valid
                                  if row["predicted_word"] in special_tokens)
    metrics = {
        **total,
        "vocabulary_size": len(vocab),
        "embedding_dimension": int(vectors.shape[1]),
        "semantic": next(item for item in category_rows if item["level"] == "group"
                         and item["group"] == "Semantic"),
        "syntactic": next(item for item in category_rows if item["level"] == "group"
                          and item["group"] == "Syntactic"),
        "category_count": len(categories),
        "category_heading_line_numbers": {entry["category"]: entry["heading_line_number"]
                                          for entry in categories},
        "unique_missing_words": len(missing_occurrences),
        "missing_word_occurrences": dict(sorted(missing_occurrences.items())),
        "special_tokens_in_candidate_set": special_tokens,
        "special_token_predictions": dict(sorted(special_predictions.items())),
        "vector_anomaly_count": 0,
        "prediction_anomaly_count": 0,
    }
    write_json(args.output_dir / "analogy_metrics.json", metrics)

    sampled = random.Random(args.seed).sample(valid, k=min(10, len(valid)))
    if len(sampled) < 10:
        raise ValueError(f"Only {len(valid)} valid questions; cannot sample 10")
    write_csv(args.output_dir / "sampled_questions.csv",
              ["sample_order", *RESULT_FIELDS],
              [dict(sample_order=number, **row) for number, row in enumerate(sampled, 1)])
    selections, figures = create_plot_cases(
        categories, valid, args.seed, vocab, vectors, args.output_dir,
        args.include_combined,
    )
    write_json(args.output_dir / "sampling_config.json", {
        "seed": args.seed,
        "seed_policy": "Project reproducibility convention; teacher only requires random examples",
        "random_questions": {
            "rng": "independent Python random.Random(seed)",
            "method": "sample(all valid questions in original file order, k=10) without replacement",
            "pool_size": len(valid),
            "selected_original_line_numbers_in_draw_order": [
                row["original_line_number"] for row in sampled
            ],
        },
        "plot_cases": {
            "rng": "separate Python random.Random(seed)",
            "method": "iterate the five semantic categories in teacher order; choice(valid questions within each category in original file order)",
            "categories": list(SEMANTIC_CATEGORIES),
            "pool_sizes": {name: sum(row["category"] == name for row in valid)
                           for name in SEMANTIC_CATEGORIES},
            "selected_original_line_numbers": {
                item["category"]: item["original_line_number"] or None
                for item in selections
            },
        },
    })
    write_json(args.output_dir / "evaluation_config.json", {
        "vector_path": str(args.vector_path),
        "vector_sha256": vector_sha,
        "expected_vector_sha256": expected_sha,
        "data_path": str(args.data_path),
        "data_sha256": data_sha,
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "include_combined": args.include_combined,
        "lookup_rule": "word.lower(), explicit vocabulary membership, no UNK substitution",
        "vector_math": "original B - A + C, float32 text load widened to float64 CPU arithmetic; normalized candidates and predictions only for cosine",
        "candidate_policy": "all vocabulary entries including special tokens; explicitly exclude A, B, C; retain D",
        "tie_break": "torch.argmax gives first maximum, hence ascending original vocabulary index",
        "device": "cpu",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "command": [sys.executable, *sys.argv],
    })
    print(json.dumps({
        "vector_sha256": vector_sha,
        "total_questions": total["total_questions"],
        "valid_questions": total["valid_questions"],
        "oov_questions": total["oov_questions"],
        "coverage_fraction": total["coverage_fraction"],
        "correct_predictions": total["correct_predictions"],
        "top1_accuracy": total["top1_accuracy"],
        "sampled_line_numbers": [row["original_line_number"] for row in sampled],
        "plot_cases": {item["category"]: item["original_line_number"]
                       for item in selections},
        "figure_count": len(figures),
    }, ensure_ascii=False, indent=2))


def main():
    args = parse_args()
    if args.dry_run:
        print(json.dumps({
            "vector_path": str(args.vector_path),
            "data_path": str(args.data_path),
            "output_dir": str(args.output_dir),
            "seed": args.seed,
            "batch_size": args.batch_size,
            "expected_vector_sha256": args.expected_vector_sha256 or (
                FROZEN_VECTOR_SHA256 if args.vector_path == DEFAULT_VECTOR else None
            ),
            "include_combined": args.include_combined,
            "dry_run": True,
        }, ensure_ascii=False, indent=2))
        return
    evaluate(args)


if __name__ == "__main__":
    main()
