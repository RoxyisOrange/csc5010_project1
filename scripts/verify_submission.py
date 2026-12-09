"""Static integrity audit for the extracted CSC5010 Project 1 submission."""

import csv
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EPOCHS = (10, 15, 20, 25, 29)
BASELINE_SHA256 = "b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_vector(path, expected_sha):
    assert sha256(path) == expected_sha, path
    with path.open(encoding="utf-8") as handle:
        size, dimension = map(int, handle.readline().split())
        seen = set()
        for line_number, line in enumerate(handle, 2):
            fields = line.split()
            assert len(fields) == dimension + 1, (path, line_number)
            assert fields[0] not in seen, (path, fields[0])
            seen.add(fields[0])
            values = (float(x) for x in fields[1:])
            assert all(math.isfinite(x) for x in values), (path, line_number)
    assert len(seen) == size, path
    return size, dimension


def main():
    manifest = read_json(ROOT / "submission_manifest.json")
    expected_files = manifest["files"]
    actual_files = {str(path.relative_to(ROOT)) for path in ROOT.rglob("*") if path.is_file()}
    allowed_unlisted = {"submission_manifest.json", "submission_validation.json"}
    assert set(expected_files) <= actual_files and actual_files <= set(expected_files) | allowed_unlisted, (
        sorted(actual_files - set(expected_files) - allowed_unlisted), sorted(set(expected_files) - actual_files))
    for name, info in expected_files.items():
        path = ROOT / name
        assert path.stat().st_size == info["bytes"], name
        assert sha256(path) == info["sha256"], name
    assert not any(name.endswith(".pyc") or "/__pycache__/" in name or name.endswith(".DS_Store")
                   or "smoke_test" in name or "epoch_30" in name for name in actual_files)

    upstream = {"cbow.py": "1ae0432ac8092b2c3a5ae7f2ce4f4edfd30e40d7218facdc264ff72aeb24a02f",
                "utils.py": "302f9166d021ebfe622977841f9d8aad6090635c338b541a3d5488b97c145d53",
                "vocab.py": "b5b7459aa89bb5e1cb2b4a8f9e8b0fa47042106651ba8b24c52f6ba159e531d8",
                "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"}
    assert all(sha256(ROOT / "src" / name) == value for name, value in upstream.items())
    assert (ROOT / "materials/03_evaluation_code/evaluateCD.py").is_file()
    assert (ROOT / "materials/04_evaluation_data/simlex-999.txt").is_file()
    assert (ROOT / "materials/04_evaluation_data/analogical reasoning task.txt").is_file()
    assert zipfile.is_zipfile(ROOT / "data/nltk_data/corpora/reuters.zip")
    assert (ROOT / "data/nltk_data/tokenizers/punkt_tab/english/collocations.tab").is_file()

    formal_shape = check_vector(ROOT / "outputs/formal_training/cbow.vec", BASELINE_SHA256)
    assert formal_shape == (31081, 64)
    formal_training = read_csv(ROOT / "outputs/formal_training/training_metrics.csv")
    assert [int(row["epoch"]) for row in formal_training] == list(range(1, 11))
    assert all(math.isfinite(float(row["mean_batch_loss"])) for row in formal_training)
    formal_expected = {"knn": ("knn_results.csv", 490), "simlex": ("simlex_results.csv", 999),
                       "analogy": ("analogy_results.csv", 19544)}
    for stage, (filename, count) in formal_expected.items():
        assert len(read_csv(ROOT / "outputs" / stage / filename)) == count
    assert read_json(ROOT / "outputs/knn/sampled_queries.json")["seed"] == 225040087
    assert read_json(ROOT / "outputs/simlex/sampling_config.json")["seed"] == 225040087
    assert read_json(ROOT / "outputs/analogy/sampling_config.json")["seed"] == 225040087
    assert len(list((ROOT / "outputs/knn/figures").glob("*.png"))) == 4
    assert len(list((ROOT / "outputs/analogy/figures").glob("*.png"))) == 10

    experiment = ROOT / "outputs/epoch_experiment"
    checkpoints = read_json(experiment / "checkpoint_manifest.json")["milestones"]
    assert sorted(map(int, checkpoints)) == list(EPOCHS)
    assert not (experiment / "epoch_30").exists()
    training = read_csv(experiment / "training_metrics.csv")
    assert [int(row["epoch"]) for row in training] == list(range(1, 30))
    assert training[-1]["stop_reason"] == "training-loss plateau criterion reached"
    assert all(math.isfinite(float(row["mean_batch_loss"])) for row in training)
    per_epoch = {}
    for epoch in EPOCHS:
        directory = experiment / f"epoch_{epoch}"
        item = checkpoints[str(epoch)]
        shape = check_vector(directory / "cbow.vec", item["vector_sha256"])
        assert shape == formal_shape
        assert sha256(directory / "checkpoint.pt") == item["checkpoint_sha256"]
        assert zipfile.is_zipfile(directory / "checkpoint.pt")
        assert (directory / "checkpoint_metadata.json").is_file()
        ev = directory / "evaluation"
        config = read_json(ev / "evaluation_config.json")
        assert config["status"] == "completed" and config["seed"] == 225040087
        assert all(config["stages"][stage]["exit_code"] == 0 for stage in formal_expected)
        metrics = read_json(ev / "all_metrics.json")
        assert metrics["vector_sha256"] == item["vector_sha256"]
        for stage, (filename, count) in formal_expected.items():
            assert len(read_csv(ev / stage / filename)) == count
        per_epoch[str(epoch)] = {"vector_sha256": item["vector_sha256"],
                                 "checkpoint_sha256": item["checkpoint_sha256"],
                                 "analogy_correct_predictions": metrics["analogy_correct_predictions"]}
    assert sha256(experiment / "latest_checkpoint.pt") == checkpoints["29"]["checkpoint_sha256"]
    comparison = ROOT / "outputs/epoch_experiment/comparison"
    summary = read_csv(comparison / "epoch_comparison.csv")
    assert {row["model_name"] for row in summary} == {"Historical Baseline"} | {f"E{e}" for e in EPOCHS}
    assert len(read_csv(comparison / "category_comparison.csv")) == 70
    assert len(list((comparison / "figures").glob("*.png"))) == 6
    assert read_json(comparison / "validation.json")["status"] == "passed"

    suspicious = []
    credential = re.compile(r"(?i)(?:password|api[_-]?key|client[_-]?secret|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_./+=-]{16,}")
    for name in actual_files:
        path = ROOT / name
        if path.suffix.lower() in {".py", ".sh", ".md", ".txt", ".json", ".log", ".csv"} and path.stat().st_size < 2_000_000:
            if credential.search(path.read_text(encoding="utf-8", errors="replace")):
                suspicious.append(name)
    assert not suspicious, suspicious
    report = {"status": "passed", "manifest_file_count": len(expected_files),
              "package_file_count_including_manifest_and_validation": len(actual_files),
              "formal_vector_sha256": BASELINE_SHA256, "formal_vector_shape": formal_shape,
              "epoch_checkpoints": per_epoch, "epoch_30_absent": True,
              "formal_and_epoch_evaluation_files_complete": True,
              "upstream_source_hashes_match": True, "credential_pattern_matches": suspicious}
    (ROOT / "submission_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Submission validation passed: {len(expected_files)} manifest files, {len(EPOCHS)} epoch checkpoints")


if __name__ == "__main__":
    main()
