"""Evaluate the formal CBOW vectors on the teacher's 50 KNN queries."""

import ast
import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from utils import load_pretrained


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTOR_PATH = PROJECT_ROOT / "outputs/formal_training/cbow.vec"
TEACHER_PATH = PROJECT_ROOT / "materials/03_evaluation_code/evaluateCD.py"
OUTPUT_DIR = PROJECT_ROOT / "outputs/knn"
FROZEN_VECTOR_SHA256 = "b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036"
STUDENT_ID = 225040087
K = 10


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def teacher_word_list(path):
    """Read the list as data; importing evaluateCD.py would execute its demo."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "word_list"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"word_list not found in {path}")


def save_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-path", type=Path, default=VECTOR_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=STUDENT_ID)
    parser.add_argument("--expected-vector-sha256", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.vector_path = args.vector_path.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.expected_vector_sha256 is not None:
        value = args.expected_vector_sha256.lower()
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            parser.error("--expected-vector-sha256 must be 64 hexadecimal characters")
        args.expected_vector_sha256 = value
    return args


def display_path(path):
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def sample_queries(ordered_queries, valid_queries, seed):
    # A full permutation preserves the original 50-word index space. If an OOV
    # appears before the fourth valid word, continue along this same sequence.
    rng = random.Random(seed)
    permutation = rng.sample(list(range(len(ordered_queries))),
                             k=len(ordered_queries))
    examined = []
    selected = []
    for index in permutation:
        word = ordered_queries[index]
        is_valid = word in valid_queries
        examined.append({
            "original_index_zero_based": index,
            "query": word,
            "status": "selected" if is_valid else "OOV_skipped",
        })
        if is_valid:
            selected.append(word)
        if len(selected) == 4:
            break
    if len(selected) != 4 or len(set(selected)) != 4:
        raise RuntimeError("Could not sample four distinct valid queries")
    return {
        "student_id": str(seed),
        "seed": seed,
        "rng": "independent Python random.Random(seed)",
        "method": "sample(range(50), k=50); traverse permutation in order and skip OOV until four distinct valid queries",
        "python_random_sequence_order": "indices refer to ordered_queries, zero-based",
        "ordered_queries": ordered_queries,
        "permutation_indices_zero_based": permutation,
        "permutation_queries": [ordered_queries[index] for index in permutation],
        "examined_until_four": examined,
        "oov_skipped_before_four": [item for item in examined if item["status"] == "OOV_skipped"],
        "selected_queries": selected,
    }


def plot_sampled_queries(selected, output_dir, result_path, summary_path):
    with result_path.open(encoding="utf-8", newline="") as source:
        result_rows = list(csv.DictReader(source))
    with summary_path.open(encoding="utf-8", newline="") as source:
        summary_rows = {row["query"]: row for row in csv.DictReader(source)}

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    figure_data = {}
    figure_files = []
    for figure_number, query in enumerate(selected, start=1):
        rows = [row for row in result_rows if row["query"] == query]
        rows.sort(key=lambda row: int(row["rank"]))
        if len(rows) != K:
            raise ValueError(f"Expected {K} CSV rows for {query}")
        mean = float(summary_rows[query]["mean_top10_cosine"])
        values = [float(row["cosine_similarity"]) for row in rows]
        labels = [f'{row["rank"]}. {row["neighbor"]}' for row in rows]

        fig, ax = plt.subplots(figsize=(9.5, 6.3), dpi=300)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8fafb")
        y_positions = list(range(K))
        ax.barh(y_positions, values, height=0.66, color="#32739a")
        ax.set_yticks(y_positions, labels)
        ax.invert_yaxis()
        ax.set_xlim(-1.0, 1.0)
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.axvline(0.0, color="#384650", linewidth=0.9)
        ax.axvline(mean, color="#b54d42", linewidth=1.4,
                   linestyle="--", label=f"Top-10 mean: {mean:.4f}")
        ax.grid(axis="x", color="#d7e0e4", linewidth=0.7)
        ax.set_axisbelow(True)
        for position, value in zip(y_positions, values):
            offset = 0.025 if value >= 0 else -0.025
            ax.text(value + offset, position, f"{value:.4f}",
                    va="center", ha="left" if value >= 0 else "right",
                    fontsize=9, color="#172a35")
        ax.set_title(f'Top 10 Neighbors of "{query}"', fontsize=16, pad=16)
        ax.set_xlabel("Cosine Similarity", fontsize=11)
        ax.set_ylabel("Neighbor (Rank)", fontsize=11)
        ax.legend(loc="lower right", frameon=True, fontsize=9)
        fig.tight_layout()
        filename = f"knn_{figure_number:02d}_{query}.png"
        fig.savefig(figure_dir / filename, dpi=300,
                    facecolor=fig.get_facecolor())
        plt.close(fig)

        figure_data[query] = {
            "figure": f"figures/{filename}",
            "mean_top10_cosine": mean,
            "neighbors": [{
                "rank": int(row["rank"]),
                "neighbor": row["neighbor"],
                "cosine_similarity": float(row["cosine_similarity"]),
            } for row in rows],
            "x_axis_limits": [-1.0, 1.0],
            "dpi": 300,
        }
        figure_files.append(f"figures/{filename}")
    (output_dir / "figure_data.json").write_text(
        json.dumps(figure_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return figure_files


def main():
    args = parse_args()
    expected_hash = args.expected_vector_sha256
    if args.vector_path == VECTOR_PATH.resolve():
        if expected_hash is not None and expected_hash != FROZEN_VECTOR_SHA256:
            raise ValueError("Expected hash for frozen formal vector conflicts with approved SHA-256")
        expected_hash = FROZEN_VECTOR_SHA256
    if args.dry_run:
        print(json.dumps({
            "vector_path": str(args.vector_path),
            "output_dir": str(args.output_dir),
            "seed": args.seed,
            "expected_vector_sha256": expected_hash,
            "dry_run": True,
        }, ensure_ascii=False, indent=2))
        return
    actual_hash = file_sha256(args.vector_path)
    if expected_hash is not None and actual_hash != expected_hash:
        raise RuntimeError(
            f"Vector SHA-256 mismatch: {actual_hash}; expected {expected_hash}"
        )
    queries = teacher_word_list(TEACHER_PATH)
    if len(queries) != 50 or len(set(queries)) != 50:
        raise ValueError("Teacher query list must contain 50 unique words")

    vocab, embeddings = load_pretrained(str(args.vector_path))
    if embeddings.device.type != "cpu" or embeddings.ndim != 2 or embeddings.shape[0] != len(vocab):
        raise ValueError(f"Unexpected vectors: {embeddings.shape}")
    if len(vocab.token_to_idx) != len(vocab.idx_to_token) or len(vocab) <= K:
        raise ValueError("Duplicate tokens or insufficient vocabulary for Top-10")
    if not bool(torch.isfinite(embeddings).all()):
        raise ValueError("Non-finite formal embedding")
    if not bool((torch.linalg.vector_norm(embeddings, dim=1) > 0).all()):
        raise ValueError("Zero-norm formal embedding")

    valid_queries = [word for word in queries if word in vocab.token_to_idx]
    oov_queries = [word for word in queries if word not in vocab.token_to_idx]
    if not valid_queries:
        raise ValueError("No teacher query is in the vector vocabulary")

    # Compute only a query x vocabulary matrix, never all vocabulary pairs.
    vectors = embeddings.to(torch.float64)
    normalized = vectors / torch.linalg.vector_norm(vectors, dim=1, keepdim=True)
    query_indices = torch.tensor([vocab.token_to_idx[word]
                                  for word in valid_queries], dtype=torch.long)
    scores = normalized[query_indices] @ normalized.T
    scores[torch.arange(len(valid_queries)), query_indices] = -math.inf
    # Stable descending sort makes original vocabulary index the tie breaker.
    top_indices = torch.argsort(scores, dim=1, descending=True,
                                stable=True)[:, :K]

    results_by_query = {}
    result_rows = []
    for query_row, query in enumerate(valid_queries):
        neighbors = []
        for rank, vocab_index in enumerate(top_indices[query_row].tolist(), start=1):
            similarity = float(scores[query_row, vocab_index])
            neighbor = vocab.idx_to_token[vocab_index]
            neighbors.append(similarity)
            result_rows.append({
                "query": query,
                "rank": rank,
                "neighbor": neighbor,
                "cosine_similarity": similarity,
            })
        results_by_query[query] = math.fsum(neighbors) / K

    summary_rows = []
    for order, query in enumerate(queries, start=1):
        valid = query in results_by_query
        summary_rows.append({
            "query_order": order,
            "query": query,
            "status": "valid" if valid else "OOV",
            "neighbor_count": K if valid else 0,
            "mean_top10_cosine": results_by_query[query] if valid else "",
        })
    overall_mean = math.fsum(results_by_query.values()) / len(valid_queries)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "knn_results.csv"
    summary_path = args.output_dir / "knn_query_summary.csv"
    save_csv(result_path,
             ["query", "rank", "neighbor", "cosine_similarity"],
             result_rows)
    save_csv(summary_path,
             ["query_order", "query", "status", "neighbor_count",
              "mean_top10_cosine"], summary_rows)
    sample = sample_queries(queries, set(valid_queries), args.seed)
    (args.output_dir / "sampled_queries.json").write_text(
        json.dumps(sample, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    figure_files = plot_sampled_queries(sample["selected_queries"], args.output_dir,
                                        result_path, summary_path)

    special_tokens = [token for token in vocab.idx_to_token
                      if token.startswith("<") and token.endswith(">")]
    metrics = {
        "formal_vector": display_path(args.vector_path),
        "formal_vector_sha256": actual_hash,
        "teacher_query_source": str(TEACHER_PATH.relative_to(PROJECT_ROOT)),
        "teacher_query_source_sha256": file_sha256(TEACHER_PATH),
        "requested_queries": len(queries),
        "valid_queries": len(valid_queries),
        "oov_queries": len(oov_queries),
        "oov_words": oov_queries,
        "coverage_fraction": len(valid_queries) / len(queries),
        "coverage_percent": 100 * len(valid_queries) / len(queries),
        "neighbors_per_valid_query": K,
        "neighbor_records": len(result_rows),
        "overall_mean_top10_cosine": overall_mean,
        "overall_mean_denominator": len(valid_queries),
        "candidate_policy": f"All {len(vocab)} vocabulary entries, including special tokens; explicitly exclude only the query itself, matching the teacher's whole-embedding search.",
        "candidate_vocabulary_size_before_self_exclusion": len(vocab),
        "special_tokens_retained": special_tokens,
        "similarity_method": f"L2-normalized float64 CPU matrix product for {len(valid_queries)} queries against all vocabulary vectors loaded with original utils.load_pretrained",
        "tie_break": "descending cosine; for exact ties, ascending original vocabulary index (stable argsort)",
        "sample_seed": args.seed,
        "sampled_queries": sample["selected_queries"],
        "figures": figure_files,
    }
    (args.output_dir / "knn_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "formal_vector_sha256": actual_hash,
        "valid_queries": len(valid_queries),
        "oov_queries": oov_queries,
        "neighbor_records": len(result_rows),
        "overall_mean_top10_cosine": overall_mean,
        "sampled_queries": sample["selected_queries"],
        "figures": figure_files,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
