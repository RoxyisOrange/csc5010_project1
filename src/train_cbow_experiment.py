"""Continuous MPS CBOW epoch experiment with recoverable full checkpoints.

The model and data classes below are copied from cbow_mps.py. Importing that
module would start its top-level 10-epoch training, so it must not be imported.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import nltk
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from utils import BOS_TOKEN, EOS_TOKEN, load_reuters, save_pretrained, get_loader, init_weights
from vocab import Vocab


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/epoch_experiment"
REUTERS_ZIP = ROOT / "data/nltk_data/corpora/reuters.zip"
METRIC_FIELDS = [
    "epoch", "cumulative_loss", "mean_batch_loss", "batches",
    "relative_improvement", "plateau_count", "stopping_condition_met",
    "stop_reason", "epoch_wall_seconds", "checkpoint_saved",
]


# Copied verbatim from src/cbow_mps.py, with imports resolved above.
class CbowDataset(Dataset):
    def __init__(self, corpus, vocab, context_size=2):
        self.data = []
        self.bos = vocab[BOS_TOKEN]
        self.eos = vocab[EOS_TOKEN]
        for sentence in tqdm(corpus, desc="Dataset Construction"):
            sentence = [self.bos] + sentence+ [self.eos]
            if len(sentence) < context_size * 2 + 1:
                continue
            for i in range(context_size, len(sentence) - context_size):
                # 模型输入：左右分别取context_size长度的上下文
                context = sentence[i-context_size:i] + sentence[i+1:i+context_size+1]
                # 模型输出：当前词
                target = sentence[i]
                self.data.append((context, target))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]

    def collate_fn(self, examples):
        inputs = torch.tensor([ex[0] for ex in examples])
        targets = torch.tensor([ex[1] for ex in examples])
        return (inputs, targets)

class CbowModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(CbowModel, self).__init__()
        # 词嵌入层
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        # 线性变换：隐含层->输出层
        self.output = nn.Linear(embedding_dim, vocab_size)
        init_weights(self)

    def forward(self, inputs):
        embeds = self.embeddings(inputs)
        # 计算隐含层：对上下文词向量求平均
        hidden = embeds.mean(dim=1)
        output = self.output(hidden)
        log_probs = F.log_softmax(output, dim=1)
        return log_probs


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def vocab_sha256(tokens):
    encoded = json.dumps(tokens, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                        allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_torch_save(value, path):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_copy(source, destination):
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_metrics(path, history):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=METRIC_FIELDS)
            writer.writeheader()
            for row in history:
                writer.writerow({key: row[key] if row[key] is not None else ""
                                 for key in METRIC_FIELDS})
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_epochs(text):
    try:
        epochs = [int(item.strip()) for item in text.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated positive epochs") from error
    if not epochs or any(epoch <= 0 for epoch in epochs) or len(set(epochs)) != len(epochs):
        raise argparse.ArgumentTypeError("Checkpoint epochs must be unique positive integers")
    return sorted(epochs)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--relative-min-delta", type=float, default=0.005)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--checkpoint-epochs", type=parse_epochs,
                        default=parse_epochs("10,15,20,25,30"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", type=Path, default=None,
                        help="Full checkpoint path; --max-epochs is the cumulative target.")
    parser.add_argument("--reset-stopping-state", action="store_true",
                        help="Required to continue from an early-stopped checkpoint; resets its plateau count and records this choice.")
    parser.add_argument("--self-test", action="store_true",
                        help="Only test MPS save/load/resume on tiny synthetic data; do not load Reuters.")
    args = parser.parse_args()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.resume is not None:
        args.resume = args.resume.expanduser().resolve()
    if args.max_epochs < 1 or args.min_epochs < 1 or args.min_epochs > args.max_epochs:
        parser.error("Require 1 <= --min-epochs <= --max-epochs")
    if args.patience < 1 or not math.isfinite(args.relative_min_delta) or args.relative_min_delta < 0:
        parser.error("Require positive patience and finite nonnegative relative minimum delta")
    if args.reset_stopping_state and args.resume is None:
        parser.error("--reset-stopping-state requires --resume")
    return args


def require_mps():
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Set PYTORCH_ENABLE_MPS_FALLBACK=0; CPU fallback is not allowed")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable in this execution context; refusing CPU fallback")
    probe = torch.tensor([1.0, 2.0], device="mps")
    if (probe + 1).cpu().tolist() != [2.0, 3.0]:
        raise RuntimeError("MPS tensor probe failed")
    if not hasattr(torch.mps, "get_rng_state") or not hasattr(torch.mps, "set_rng_state"):
        raise RuntimeError("This environment lacks MPS RNG get/set API")
    return torch.device("mps")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)


def to_cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: to_cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_cpu_tree(item) for item in value)
    return value


def optimizer_to_device(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                # Adam's non-capturable scalar step remains on CPU; moment
                # tensors must share the parameter device.
                state[key] = value.cpu() if key == "step" else value.to(device)


def rng_snapshot():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_mps": torch.mps.get_rng_state().cpu().clone(),
        "dataloader_generator": None,
        "dataloader_note": "Original get_loader uses shuffle=True, num_workers=0 and no independent generator; sampler draws from global torch CPU RNG.",
    }


def restore_rng(states):
    for name in ("python", "numpy", "torch_cpu", "torch_mps"):
        if states.get(name) is None:
            raise ValueError(f"Cannot accurately resume: {name} RNG state is missing")
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch_cpu"])
    torch.mps.set_rng_state(states["torch_mps"])


def build_config(args, device, stats, vocab_hash):
    return {
        "model": "CBOW", "corpus": "full NLTK Reuters",
        "reuters_zip_sha256": sha256(REUTERS_ZIP),
        "embedding_dimension": 64, "context_size_each_side": 2,
        "batch_size": 1024, "learning_rate": 0.001,
        "optimizer": "Adam", "loss": "NLLLoss after log_softmax",
        "minimum_frequency": 1, "device": str(device), "precision": "float32",
        "data_loader_shuffle": True, "data_loader_independent_generator": False,
        "seed": args.seed, "max_epochs": args.max_epochs, "min_epochs": args.min_epochs,
        "relative_min_delta": args.relative_min_delta, "patience": args.patience,
        "checkpoint_epochs": args.checkpoint_epochs,
        "vocabulary_sha256": vocab_hash, "training_data": stats,
        "python_executable": sys.executable, "python_version": platform.python_version(),
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "nltk_version": nltk.__version__, "os": platform.platform(),
        "hardware": "MacBook Air Mac17,3; Apple M5; 24 GB RAM (previously verified)",
        "source_path": str(Path(__file__).resolve()),
        "source_sha256": sha256(Path(__file__).resolve()),
        "based_on": "src/cbow_mps.py, upstream HIT-SCIR/plm-nlp-code commit 38be3678a73e9f3966bc1b588b7f22b8e0040eec",
        "mps_determinism_note": "All available RNG states are saved and restored, but MPS kernels and backend scheduling are not promised to be bitwise deterministic; deterministic algorithms were not forced.",
        "env": {name: os.environ.get(name) for name in
                ("NLTK_DATA", "PYTHONNOUSERSITE", "PYTHONPATH", "PYTORCH_ENABLE_MPS_FALLBACK", "PYTHONDONTWRITEBYTECODE")},
        "command": [sys.executable, *sys.argv],
        "working_directory": os.getcwd(),
    }


def make_checkpoint(epoch, model, optimizer, config, history, plateau_count,
                    stop_reason, vocab, stats, resume_events):
    torch.mps.synchronize()
    return {
        "format_version": 1,
        "epoch": epoch,
        "model_state_dict": to_cpu_tree(model.state_dict()),
        "optimizer_state_dict": to_cpu_tree(optimizer.state_dict()),
        "training_config": config,
        "loss_history": list(history),
        "early_stopping_state": {
            "consecutive_below_delta": plateau_count,
            "last_mean_batch_loss": history[-1]["mean_batch_loss"],
            "criterion_met": history[-1]["stopping_condition_met"],
            "stop_reason": stop_reason,
        },
        "rng_states": rng_snapshot(),
        "vocabulary_tokens": list(vocab.idx_to_token),
        "vocabulary_sha256": vocab_sha256(vocab.idx_to_token),
        "training_data": stats,
        "resume_events": list(resume_events),
        "saved_at": now_iso(),
    }


def load_checkpoint(path, model, optimizer, vocab, config, stats, args, output_dir):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    old = checkpoint["training_config"]
    frozen = ("model", "corpus", "reuters_zip_sha256", "embedding_dimension",
              "context_size_each_side", "batch_size", "learning_rate", "optimizer",
              "loss", "minimum_frequency", "device", "precision",
              "data_loader_shuffle", "data_loader_independent_generator",
              "seed", "min_epochs", "relative_min_delta", "patience",
              "checkpoint_epochs", "vocabulary_sha256", "training_data")
    changed = [key for key in frozen if old.get(key) != config.get(key)]
    if changed:
        raise ValueError(f"Resume configuration differs from checkpoint: {changed}")
    if checkpoint["vocabulary_tokens"] != vocab.idx_to_token or checkpoint["vocabulary_sha256"] != vocab_sha256(vocab.idx_to_token):
        raise ValueError("Rebuilt Reuters vocabulary or token order differs from checkpoint")
    if checkpoint["training_data"] != stats:
        raise ValueError("Rebuilt training data statistics differ from checkpoint")
    completed = checkpoint["epoch"]
    if args.max_epochs <= completed:
        raise ValueError(f"Cumulative max_epochs={args.max_epochs} must exceed completed epoch {completed}")
    history = checkpoint["loss_history"]
    if len(history) != completed or history[-1]["epoch"] != completed:
        raise ValueError("Checkpoint epoch and loss history disagree")
    early = checkpoint["early_stopping_state"]
    plateau_count = early["consecutive_below_delta"]
    stop_reason = early["stop_reason"]
    if stop_reason == "training-loss plateau criterion reached" and not args.reset_stopping_state:
        raise ValueError("Checkpoint ended by early stopping; pass --reset-stopping-state explicitly and use a new output directory for a branch")
    if args.reset_stopping_state and stop_reason != "training-loss plateau criterion reached":
        raise ValueError("--reset-stopping-state is only valid after an early-stopped checkpoint")
    latest = output_dir / "latest_checkpoint.pt"
    if latest.is_file():
        if path != latest:
            raise ValueError("This output directory already has a latest checkpoint; use a new directory to branch from an older checkpoint")
        if args.reset_stopping_state:
            raise ValueError("Resetting early stopping creates a new branch; use a new output directory")
    elif any(output_dir.glob("epoch_*")):
        raise ValueError("Output directory contains checkpoints but no latest; use a new directory")
    if args.reset_stopping_state:
        plateau_count = 0
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    optimizer_to_device(optimizer, torch.device("mps"))
    if any(parameter.device.type != "mps" for parameter in model.parameters()):
        raise RuntimeError("Model parameters did not restore to MPS")
    if any((value.device.type != ("cpu" if key == "step" else "mps"))
           for state in optimizer.state.values() for key, value in state.items()
           if isinstance(value, torch.Tensor)):
        raise RuntimeError("Adam step or moment state restored to the wrong device")
    restore_rng(checkpoint["rng_states"])
    event = {"at": now_iso(), "source_checkpoint": str(path),
             "source_sha256": sha256(path), "completed_epoch": completed,
             "previous_max_epochs": old["max_epochs"],
             "new_cumulative_max_epochs": args.max_epochs,
             "stopping_count_reset": args.reset_stopping_state,
             "old_plateau_count": early["consecutive_below_delta"],
             "restored_plateau_count": plateau_count}
    return checkpoint, history, plateau_count, [*checkpoint.get("resume_events", []), event]


def save_vector_atomic(vocab, model, target):
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        torch.mps.synchronize()
        weights_cpu = model.embeddings.weight.detach().cpu()
        save_pretrained(vocab, weights_cpu, str(temporary))
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def finalize_milestone(epoch, output_dir, latest, vocab, model, history,
                       manifest, stop_reason):
    target_dir = output_dir / f"epoch_{epoch}"
    target_dir.mkdir(exist_ok=True)
    checkpoint_path = target_dir / "checkpoint.pt"
    vector_path = target_dir / "cbow.vec"
    if not checkpoint_path.exists():
        atomic_copy(latest, checkpoint_path)
    if not vector_path.exists():
        save_vector_atomic(vocab, model, vector_path)
    entry = {
        "epoch": epoch,
        "checkpoint": str(checkpoint_path.relative_to(output_dir)),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "vector": str(vector_path.relative_to(output_dir)),
        "vector_sha256": sha256(vector_path),
        "vector_bytes": vector_path.stat().st_size,
        "saved_at": now_iso(),
        "mean_batch_loss": history[-1]["mean_batch_loss"],
        "stop_reason": stop_reason,
        "vocabulary_sha256": vocab_sha256(vocab.idx_to_token),
    }
    atomic_json(target_dir / "checkpoint_metadata.json", entry)
    manifest["milestones"][str(epoch)] = entry
    return entry


def draw_curves(output_dir, history, min_delta, stop_epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    losses = [row["mean_batch_loss"] for row in history]
    improvements = [row["relative_improvement"] for row in history]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.plot(epochs, losses, marker="o", markersize=3, linewidth=1.4)
    ax.axvline(stop_epoch, linestyle="--", color="#b54d42", label=f"Stopped: {stop_epoch}")
    ax.set(xlabel="Epoch", ylabel="Mean Batch Loss", title="CBOW Training Loss by Epoch")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curve.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.plot(epochs[1:], improvements[1:], marker="o", markersize=3, linewidth=1.4)
    ax.axhline(min_delta, linestyle="--", color="#b54d42", label=f"Min delta: {min_delta:.1%}")
    ax.axvline(stop_epoch, linestyle="--", color="#5e6f78", label=f"Stopped: {stop_epoch}")
    ax.set(xlabel="Epoch", ylabel="Relative Loss Improvement", title="CBOW Relative Loss Improvement")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "relative_improvement_curve.png", dpi=300)
    plt.close(fig)


def write_summary(output_dir, history, config, manifest, end_to_end_seconds,
                  stop_reason, resume_events):
    lines = ["# CBOW Epochs 连续训练实验", "",
             f"实际完成 **{len(history)}** 轮；停止原因：**{stop_reason}**。",
             f"设备 MPS，完整 Reuters；词表 {config['training_data']['vocabulary_size']}，训练样本 {config['training_data']['samples']}，每轮 {config['training_data']['batches_per_epoch']} 个 batch。",
             f"训练循环计时合计 **{sum(row['epoch_wall_seconds'] for row in history):.3f} 秒**；本次进程端到端 **{end_to_end_seconds:.3f} 秒**（包括数据加载、Checkpoint 与绘图）。", "",
             "| Epoch | 累计 Loss | 平均 Batch Loss | 相对改善 | 平台期计数 | 训练耗时（秒） |", "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in history:
        relative = "—" if row["relative_improvement"] is None else f"{row['relative_improvement']:.6%}"
        lines.append(f"| {row['epoch']} | {row['cumulative_loss']:.6f} | {row['mean_batch_loss']:.9f} | {relative} | {row['plateau_count']} | {row['epoch_wall_seconds']:.3f} |")
    lines += ["", "保存的完整 Checkpoint 与词向量：" ]
    for epoch, entry in sorted(manifest["milestones"].items(), key=lambda item: int(item[0])):
        lines.append(f"- Epoch {epoch}：`{entry['checkpoint']}`、`{entry['vector']}`；SHA-256 与大小见 `checkpoint_manifest.json`。")
    lines += ["", f"第 10 轮模型属于本次从头初始化的严格轮数对照；旧正式 10 轮模型没有设置随机种子，也没有完整优化器状态，不能视为同一训练轨迹。", "",
              "Early Stopping 只使用训练集平均 Batch Loss；平台期条件触发不代表语义表现最优或模型完全收敛。MPS 计算未强制逐位确定性，保存全部可用 RNG 状态也不能保证跨环境位级一致。", "",
              f"Resume 事件：{len(resume_events)} 次；详细配置见 `training_config.json`。", "",
              "本阶段未对任何 Checkpoint 运行 KNN、SimLex 或 Analogical Reasoning。", ""]
    (output_dir / "training_summary.md").write_text("\n".join(lines), encoding="utf-8")


def self_test(device):
    seed_all(42)
    vocab = Vocab(["<unk>", "<pad>", "<bos>", "<eos>", "a", "b", "c", "d", "e"])
    corpus = [[vocab[word] for word in sentence] for sentence in
              (["a", "b", "c", "d", "e"], ["b", "c", "d", "e", "a"])]
    dataset = CbowDataset(corpus, vocab, context_size=2)
    loader = get_loader(dataset, batch_size=2)
    model = CbowModel(len(vocab), 64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.NLLLoss()
    inputs, targets = next(iter(loader))
    optimizer.zero_grad()
    loss = loss_fn(model(inputs.to(device)), targets.to(device))
    loss.backward()
    optimizer.step()
    torch.mps.synchronize()
    history = [{"epoch": 1, "cumulative_loss": loss.item(),
                "mean_batch_loss": loss.item(), "batches": 1,
                "relative_improvement": None, "plateau_count": 0,
                "stopping_condition_met": False, "stop_reason": "",
                "epoch_wall_seconds": 0.0, "checkpoint_saved": True}]
    args = argparse.Namespace(seed=42, max_epochs=2, min_epochs=1,
                              relative_min_delta=0.005, patience=3,
                              checkpoint_epochs=[1], reset_stopping_state=False)
    stats = {"documents": 0, "sentences": 2, "tokens_read_by_source": 10,
             "vocabulary_size": len(vocab), "samples": len(dataset),
             "batches_per_epoch": len(loader), "parameters": sum(p.numel() for p in model.parameters())}
    config = {"model": "CBOW", "corpus": "synthetic preflight", "reuters_zip_sha256": "preflight",
              "embedding_dimension": 64, "context_size_each_side": 2, "batch_size": 2,
              "learning_rate": 0.001, "optimizer": "Adam", "loss": "NLLLoss after log_softmax",
              "minimum_frequency": 1, "device": "mps", "precision": "float32",
              "data_loader_shuffle": True, "data_loader_independent_generator": False,
              "seed": 42, "max_epochs": 2, "min_epochs": 1,
              "relative_min_delta": 0.005, "patience": 3, "checkpoint_epochs": [1],
              "vocabulary_sha256": vocab_sha256(vocab.idx_to_token), "training_data": stats}
    checkpoint = make_checkpoint(1, model, optimizer, config, history, 0, "",
                                 vocab, stats, [])
    with tempfile.TemporaryDirectory(prefix="cbow-resume-preflight-", dir="/private/tmp") as temp:
        directory = Path(temp)
        latest = directory / "latest_checkpoint.pt"
        atomic_torch_save(checkpoint, latest)
        manifest = {"milestones": {}}
        finalize_milestone(1, directory, latest, vocab, model, history, manifest, "")
        expected_batch = next(iter(loader))
        new_model = CbowModel(len(vocab), 64).to(device)
        new_optimizer = optim.Adam(new_model.parameters(), lr=0.001)
        restored, old_history, count, events = load_checkpoint(
            latest, new_model, new_optimizer, vocab, config, stats, args, directory)
        actual_batch = next(iter(loader))
        if not all(torch.equal(a, b) for a, b in zip(expected_batch, actual_batch)):
            raise AssertionError("DataLoader shuffle order differed after RNG restoration")
        for name, weights in restored["model_state_dict"].items():
            if not torch.equal(weights, new_model.state_dict()[name].cpu()):
                raise AssertionError(f"Restored model weight mismatch: {name}")
        inputs, targets = actual_batch
        new_optimizer.zero_grad()
        new_loss = loss_fn(new_model(inputs.to(device)), targets.to(device))
        new_loss.backward()
        new_optimizer.step()
        torch.mps.synchronize()
        from utils import load_pretrained
        loaded_vocab, vectors = load_pretrained(str(directory / "epoch_1/cbow.vec"))
        if loaded_vocab.idx_to_token != vocab.idx_to_token or vectors.shape != (len(vocab), 64):
            raise AssertionError("Exported vector did not load correctly")
        max_error = (vectors - restored["model_state_dict"]["embeddings.weight"]).abs().max().item()
        if max_error > 5.1e-5:
            raise AssertionError(f"Text vector export disagrees with checkpoint: {max_error}")
        result = {"passed": True, "device": str(device), "synthetic_samples": len(dataset),
                  "checkpoint_epoch": restored["epoch"], "restored_history_rows": len(old_history),
                  "restored_plateau_count": count, "resume_events": len(events),
                  "dataloader_shuffle_reproduced": True,
                  "model_and_optimizer_step_after_restore": math.isfinite(new_loss.item()),
                  "mps_rng_state_saved": restored["rng_states"]["torch_mps"] is not None,
                  "vector_checkpoint_max_abs_error": max_error}
        if not result["model_and_optimizer_step_after_restore"]:
            raise AssertionError("Nonfinite post-resume loss")
        print(json.dumps(result, indent=2), flush=True)


def main():
    args = parse_args()
    device = require_mps()
    if args.self_test:
        self_test(device)
        return
    if os.environ.get("PYTHONNOUSERSITE") != "1":
        raise RuntimeError("Set PYTHONNOUSERSITE=1")
    if os.environ.get("NLTK_DATA") != str(ROOT / "data/nltk_data"):
        raise RuntimeError(f"Set NLTK_DATA={ROOT / 'data/nltk_data'}")
    if not REUTERS_ZIP.is_file():
        raise FileNotFoundError(REUTERS_ZIP)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume is None and (output_dir / "latest_checkpoint.pt").exists():
        raise FileExistsError("This output directory already contains a training trajectory; pass --resume or use a new directory")
    if args.resume is None and (output_dir / "training_metrics.csv").exists():
        raise FileExistsError("Existing training metrics would be overwritten")
    if args.resume is None and any(output_dir.glob("epoch_*")):
        raise FileExistsError("Existing epoch artifacts would be overwritten")

    start = time.perf_counter()
    seed_all(args.seed)
    corpus, vocab = load_reuters()
    dataset = CbowDataset(corpus, vocab, context_size=2)
    loader = get_loader(dataset, 1024)
    from nltk.corpus import reuters
    stats = {
        "documents": len(reuters.fileids()),
        "sentences": len(corpus),
        "tokens_read_by_source": sum(map(len, corpus)),
        "vocabulary_size": len(vocab),
        "samples": len(dataset),
        "batches_per_epoch": len(loader),
    }
    model = CbowModel(len(vocab), 64).to(device)
    stats["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.NLLLoss()
    vhash = vocab_sha256(vocab.idx_to_token)
    config = build_config(args, device, stats, vhash)
    config["started_at"] = now_iso()
    config["status"] = "running"
    config["resume_events"] = []
    history = []
    plateau_count = 0
    resume_events = []
    start_epoch = 1
    manifest_path = output_dir / "checkpoint_manifest.json"
    manifest = {"checkpoint_epochs_requested": args.checkpoint_epochs,
                "milestones": {}, "latest": None}
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(args.resume)
        checkpoint, history, plateau_count, resume_events = load_checkpoint(
            args.resume, model, optimizer, vocab, config, stats, args, output_dir)
        start_epoch = checkpoint["epoch"] + 1
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config["resume_events"] = resume_events
        config["resumed_from"] = str(args.resume)
        write_metrics(output_dir / "training_metrics.csv", history)
        if checkpoint["epoch"] in args.checkpoint_epochs or checkpoint["early_stopping_state"]["stop_reason"] == "training-loss plateau criterion reached":
            if args.resume == output_dir / "latest_checkpoint.pt":
                finalize_milestone(checkpoint["epoch"], output_dir, args.resume,
                                   vocab, model, history, manifest,
                                   checkpoint["early_stopping_state"]["stop_reason"])
    atomic_json(output_dir / "training_config.json", config)
    print(json.dumps({"event": "training_start", "device": str(device),
                      "start_epoch": start_epoch, "max_epochs": args.max_epochs,
                      "vocabulary_size": len(vocab), "samples": len(dataset),
                      "batches_per_epoch": len(loader), "parameters": stats["parameters"],
                      "vocabulary_sha256": vhash}, indent=2), flush=True)
    for epoch in range(start_epoch, args.max_epochs + 1):
        epoch_start = time.perf_counter()
        cumulative = 0.0
        batches = 0
        model.train()
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            log_probs = model(inputs)
            loss = loss_fn(log_probs, targets)
            loss.backward()
            optimizer.step()
            cumulative += loss.item()
            batches += 1
        torch.mps.synchronize()
        epoch_seconds = time.perf_counter() - epoch_start
        if batches != len(loader):
            raise RuntimeError(f"Epoch {epoch}: observed {batches} batches, expected {len(loader)}")
        mean = cumulative / batches
        if not math.isfinite(cumulative) or not math.isfinite(mean):
            raise RuntimeError(f"Epoch {epoch}: nonfinite loss")
        previous = history[-1]["mean_batch_loss"] if history else None
        relative = ((previous - mean) / previous) if previous is not None else None
        if relative is not None and relative < args.relative_min_delta:
            plateau_count += 1
        else:
            plateau_count = 0
        plateau_reached = epoch >= args.min_epochs and plateau_count >= args.patience
        stop_reason = ("training-loss plateau criterion reached" if plateau_reached else
                       "maximum epoch limit reached" if epoch == args.max_epochs else "")
        milestone = epoch in args.checkpoint_epochs or bool(stop_reason)
        row = {"epoch": epoch, "cumulative_loss": cumulative,
               "mean_batch_loss": mean, "batches": batches,
               "relative_improvement": relative, "plateau_count": plateau_count,
               "stopping_condition_met": plateau_reached,
               "stop_reason": stop_reason, "epoch_wall_seconds": epoch_seconds,
               "checkpoint_saved": milestone}
        history.append(row)
        checkpoint = make_checkpoint(epoch, model, optimizer, config, history,
                                     plateau_count, stop_reason, vocab, stats,
                                     resume_events)
        latest = output_dir / "latest_checkpoint.pt"
        atomic_torch_save(checkpoint, latest)
        if milestone:
            entry = finalize_milestone(epoch, output_dir, latest, vocab, model,
                                       history, manifest, stop_reason)
            print(f"Checkpoint epoch {epoch}: {entry['checkpoint_sha256']} ; vector {entry['vector_sha256']}", flush=True)
        manifest["latest"] = {"epoch": epoch, "path": "latest_checkpoint.pt",
                              "sha256": sha256(latest), "bytes": latest.stat().st_size,
                              "saved_at": now_iso()}
        atomic_json(manifest_path, manifest)
        write_metrics(output_dir / "training_metrics.csv", history)
        text = (f"Epoch {epoch:02d}/{args.max_epochs}: cumulative_loss={cumulative:.6f} "
                f"mean_batch_loss={mean:.9f} relative_improvement="
                f"{relative:.6%}" if relative is not None else
                f"Epoch {epoch:02d}/{args.max_epochs}: cumulative_loss={cumulative:.6f} "
                f"mean_batch_loss={mean:.9f} relative_improvement=NA")
        text += (f" plateau_count={plateau_count} stop_condition={plateau_reached} "
                 f"train_seconds={epoch_seconds:.3f} stop_reason={stop_reason or 'continue'}")
        print(text, flush=True)
        with (output_dir / "epoch_status.log").open("a", encoding="utf-8") as status_log:
            status_log.write(text + "\n")
        if stop_reason:
            break

    completed = history[-1]["epoch"]
    final_reason = history[-1]["stop_reason"]
    draw_curves(output_dir, history, args.relative_min_delta, completed)
    end_to_end_seconds = time.perf_counter() - start
    config["status"] = "training_completed"
    config["completed_epochs"] = completed
    config["stop_reason"] = final_reason
    config["completed_at"] = now_iso()
    config["this_process_end_to_end_seconds"] = end_to_end_seconds
    config["training_loop_seconds_sum"] = sum(row["epoch_wall_seconds"] for row in history)
    atomic_json(output_dir / "training_config.json", config)
    write_summary(output_dir, history, config, manifest, end_to_end_seconds,
                  final_reason, resume_events)
    print(json.dumps({"event": "training_complete", "completed_epochs": completed,
                      "stop_reason": final_reason,
                      "this_process_end_to_end_seconds": end_to_end_seconds},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
