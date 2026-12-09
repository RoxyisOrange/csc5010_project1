"""Create data tables and plots from the five accepted pipeline runs."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "outputs/epoch_experiment"
OUT = EXPERIMENT / "comparison"
EPOCHS = (10, 15, 20, 25, 29)
KNN_CASES = ("police", "happy", "politics", "war")
SIMLEX_CASES = (("plead", "beg"), ("shelter", "hut"), ("horse", "colt"),
                ("sharp", "dull"), ("borrow", "sell"), ("meat", "bacon"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stage_dir(epoch, stage):
    return EXPERIMENT / f"epoch_{epoch}/evaluation/{stage}"


def plot_line(filename, title, ylabel, xs, series, *, percent=False, ymin=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, ys in series.items():
        ax.plot(xs, ys, marker="o", linewidth=2, markersize=6, label=label)
    ax.set(title=title, xlabel="Training epochs", ylabel=ylabel)
    ax.set_xticks(xs if len(xs) <= 10 else [1, 5, 10, 15, 20, 25, 29])
    if ymin is not None:
        ax.set_ylim(bottom=ymin)
    if percent:
        from matplotlib.ticker import PercentFormatter
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(alpha=0.25)
    if len(series) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / filename, dpi=300)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    (OUT / "plot_data").mkdir(exist_ok=True)
    training = read_csv(EXPERIMENT / "training_metrics.csv")
    loss = {int(row["epoch"]): float(row["mean_batch_loss"]) for row in training}
    assert set(EPOCHS) <= set(loss)
    historic = read_json(ROOT / "outputs/pipeline_validation/baseline_10epoch/all_metrics.json")
    historic_loss = float(read_csv(ROOT / "outputs/formal_training/training_metrics.csv")[-1]["mean_batch_loss"])
    metrics = {epoch: read_json(EXPERIMENT / f"epoch_{epoch}/evaluation/all_metrics.json") for epoch in EPOCHS}
    rows = []
    for label, epoch, m, mean_loss in [("Historical Baseline", 10, historic, historic_loss)] + [
        (f"E{e}", e, metrics[e], loss[e]) for e in EPOCHS]:
        rows.append({**m, "model_name": label, "epochs": epoch, "mean_batch_loss": mean_loss})
    baseline = metrics[10]
    for row in rows:
        if row["model_name"] == "Historical Baseline":
            row.update({"comparison_reference": "historical only", "delta_knn_mean_cosine_vs_e10": "",
                        "delta_simlex_spearman_vs_e10": "", "delta_analogy_correct_vs_e10": "",
                        "delta_analogy_accuracy_pp_vs_e10": "", "relative_analogy_accuracy_change_vs_e10": ""})
            continue
        row.update({"comparison_reference": "E10 (same seed42 trajectory)",
                    "delta_knn_mean_cosine_vs_e10": row["knn_mean_cosine_similarity"] - baseline["knn_mean_cosine_similarity"],
                    "delta_simlex_spearman_vs_e10": row["simlex_spearman"] - baseline["simlex_spearman"],
                    "delta_analogy_correct_vs_e10": row["analogy_correct_predictions"] - baseline["analogy_correct_predictions"],
                    "delta_analogy_accuracy_pp_vs_e10": 100 * (row["analogy_overall_accuracy"] - baseline["analogy_overall_accuracy"]),
                    "relative_analogy_accuracy_change_vs_e10": row["analogy_overall_accuracy"] / baseline["analogy_overall_accuracy"] - 1 if baseline["analogy_overall_accuracy"] else ""})
    fields = list(rows[0]); save_csv(OUT / "epoch_comparison.csv", rows, fields)
    save_json(OUT / "epoch_comparison.json", {"comparison_reference": "E10, same continuous seed42 training trajectory",
                                                  "historical_baseline_is_not_strict_control": True, "rows": rows})

    categories = []
    for epoch in EPOCHS:
        for row in read_csv(stage_dir(epoch, "analogy") / "category_metrics.csv"):
            if row["level"] == "category":
                categories.append({"model_name": f"E{epoch}", "epochs": epoch, **row})
    save_csv(OUT / "category_comparison.csv", categories, list(categories[0]))

    query_means = []
    knn_cases = []
    for epoch in EPOCHS:
        kdir = stage_dir(epoch, "knn")
        query_means.extend({"model_name": f"E{epoch}", "epochs": epoch, **row}
                           for row in read_csv(kdir / "knn_query_summary.csv"))
        knn_cases.extend({"model_name": f"E{epoch}", "epochs": epoch, **row}
                         for row in read_csv(kdir / "knn_results.csv") if row["query"] in KNN_CASES)
    save_csv(OUT / "knn_query_mean_comparison.csv", query_means, list(query_means[0]))
    save_csv(OUT / "knn_case_comparison.csv", knn_cases, list(knn_cases[0]))

    sampled_simlex = {int(r["original_line_number"]) for r in read_csv(stage_dir(10, "simlex") / "sampled_pairs.csv")}
    simlex_cases = []
    for epoch in EPOCHS:
        for row in read_csv(stage_dir(epoch, "simlex") / "simlex_results.csv"):
            pair = (row["word1"].lower(), row["word2"].lower())
            sample = int(row["original_line_number"]) in sampled_simlex
            typical = pair in SIMLEX_CASES
            if sample or typical:
                simlex_cases.append({"model_name": f"E{epoch}", "epochs": epoch,
                                     "fixed_random_sample": sample, "named_case": typical, **row})
    save_csv(OUT / "simlex_case_comparison.csv", simlex_cases, list(simlex_cases[0]))

    sampled_analogy = {int(r["original_line_number"]) for r in read_csv(stage_dir(10, "analogy") / "sampled_questions.csv")}
    analogy_cases = []
    analogy_by_epoch = {}
    for epoch in EPOCHS:
        arows = read_csv(stage_dir(epoch, "analogy") / "analogy_results.csv")
        analogy_by_epoch[epoch] = {int(r["original_line_number"]): r for r in arows}
        analogy_cases.extend({"model_name": f"E{epoch}", "epochs": epoch, **row}
                             for row in arows if int(row["original_line_number"]) in sampled_analogy)
    save_csv(OUT / "analogy_case_comparison.csv", analogy_cases, list(analogy_cases[0]))

    transitions = []
    transition_counts = {}
    first = analogy_by_epoch[10]
    for epoch in EPOCHS[1:]:
        counts = Counter()
        for line, before in first.items():
            if before["coverage_status"] != "valid":
                continue
            after = analogy_by_epoch[epoch][line]
            assert after["coverage_status"] == "valid"
            previous_correct = before["correct"] == "Correct"
            current_correct = after["correct"] == "Correct"
            transition = ("stayed_correct" if previous_correct else "stayed_incorrect") if previous_correct == current_correct else ("gained_correct" if current_correct else "lost_correct")
            counts[transition] += 1
            transitions.append({"comparison": f"E10_to_E{epoch}", "epochs": epoch,
                                "original_line_number": line, "category": before["category"], "group": before["group"],
                                "original_question": before["original_question"], "ground_truth_D": before["D_lookup"],
                                "e10_predicted_word": before["predicted_word"], "current_predicted_word": after["predicted_word"],
                                "e10_correct": before["correct"], "current_correct": after["correct"], "transition": transition})
        transition_counts[str(epoch)] = dict(counts)
    save_csv(OUT / "analogy_prediction_transitions.csv", transitions, list(transitions[0]))
    save_json(OUT / "analogy_transition_counts.json", transition_counts)

    plot_line("mean_batch_loss.png", "Mean Batch Loss vs. Training Epochs", "Mean batch loss",
              [int(row["epoch"]) for row in training],
              {"Loss": [float(row["mean_batch_loss"]) for row in training]})
    plot_line("knn_mean_cosine.png", "KNN Mean Cosine vs. Training Epochs", "Mean top-10 cosine similarity",
              list(EPOCHS), {"KNN mean": [metrics[e]["knn_mean_cosine_similarity"] for e in EPOCHS]}, ymin=0)
    plot_line("simlex_spearman.png", "SimLex Spearman vs. Training Epochs", "Spearman rho",
              list(EPOCHS), {"SimLex rho": [metrics[e]["simlex_spearman"] for e in EPOCHS]}, ymin=0)
    plot_line("analogy_overall_accuracy.png", "Overall Analogy Accuracy vs. Training Epochs", "Top-1 accuracy",
              list(EPOCHS), {"Overall": [metrics[e]["analogy_overall_accuracy"] for e in EPOCHS]}, percent=True, ymin=0)
    plot_line("analogy_semantic_syntactic_accuracy.png", "Semantic and Syntactic Analogy Accuracy", "Top-1 accuracy",
              list(EPOCHS), {"Semantic": [metrics[e]["semantic_accuracy"] for e in EPOCHS],
                             "Syntactic": [metrics[e]["syntactic_accuracy"] for e in EPOCHS]}, percent=True, ymin=0)
    category_names = [r["category"] for r in categories if r["epochs"] == 10]
    category_lookup = {(r["epochs"], r["category"]): float(r["top1_accuracy"]) for r in categories}
    matrix = np.array([[category_lookup[(e, c)] for e in EPOCHS] for c in category_names], dtype=float)
    fig, ax = plt.subplots(figsize=(10, 8))
    epoch_edges = [EPOCHS[0] - (EPOCHS[1] - EPOCHS[0]) / 2]
    epoch_edges += [(a + b) / 2 for a, b in zip(EPOCHS, EPOCHS[1:])]
    epoch_edges += [EPOCHS[-1] + (EPOCHS[-1] - EPOCHS[-2]) / 2]
    image = ax.pcolormesh(epoch_edges, np.arange(len(category_names) + 1), matrix * 100,
                          cmap="viridis", vmin=0, shading="flat")
    ax.set_xticks(EPOCHS)
    ax.set_yticks(np.arange(len(category_names)) + 0.5, category_names)
    ax.invert_yaxis()
    ax.set(xlabel="Training epochs", ylabel="Analogy category", title="Analogy Category Top-1 Accuracy by Epoch")
    fig.colorbar(image, ax=ax, label="Accuracy (%)")
    fig.tight_layout()
    fig.savefig(OUT / "figures/analogy_category_heatmap.png", dpi=300)
    plt.close(fig)
    save_json(OUT / "plot_data/core_plots.json", {
        "loss": [{"epoch": int(r["epoch"]), "mean_batch_loss": float(r["mean_batch_loss"])} for r in training],
        "evaluation": [{"epoch": e, **metrics[e]} for e in EPOCHS],
        "heatmap": {"categories": category_names, "epochs": list(EPOCHS), "accuracy_fraction": matrix.tolist()},
        "plot_policy": "Raw observed data only; accuracy stored as fractions and displayed as percentages; evaluation at 10,15,20,25,29 only."})
    print(f"Wrote {len(rows)} comparison rows, {len(categories)} category rows, {len(transitions)} analogy transitions, six figures")


if __name__ == "__main__":
    main()
