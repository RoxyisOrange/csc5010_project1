# Epochs 扩展入口与已验收训练源码的差异

| 文件 | SHA-256 | 性质 |
| --- | --- | --- |
| [src/cbow.py](../../src/cbow.py) | `1ae0432ac8092b2c3a5ae7f2ce4f4edfd30e40d7218facdc264ff72aeb24a02f` | HIT-SCIR/plm-nlp-code commit `38be3678a73e9f3966bc1b588b7f22b8e0040eec` 的原样源码 |
| [src/cbow_mps.py](../../src/cbow_mps.py) | `2473c4e033e7674177a02a6a1204f1032dfde02d1e1a97b5b8a86607f9951260` | Step 6 已验收的 MPS 适配版 |
| [src/train_cbow_experiment.py](../../src/train_cbow_experiment.py) | `4965339bfc53340b7d20d9d58f2067506cd25a9b75a22e65ebbe0fd55d5d3e76` | 本次独立扩展入口；原文件未改 |

`CbowDataset` 和 `CbowModel` 两个类从 `cbow_mps.py` 复制，其 Python AST 比较完全一致。仍调用原样 `utils.load_reuters()`、`get_loader()`、`init_weights()` 与 `save_pretrained()`。Reuters 的小写、词表插入顺序、左右各 2 词构样本、DataLoader `shuffle=True` 且无独立 generator、FP32 模型、每 batch 的 forward、NLLLoss、backward、Adam 更新和 `loss.item()` 累计均保留。设备仍为 MPS，保存词向量前仍一次性复制 embedding 至 CPU。词向量文本仍是原保存函数的四位小数格式。

为研究 Epochs 而增加的逻辑：

1. 从头初始化前设置并记录 Python、NumPy、PyTorch CPU/MPS 的 seed 42；原始 Baseline 未设种子，不能与本次第 10 轮构成同一随机训练轨迹。
2. 一次连续训练最多 30 轮，用平均 Batch Loss、相邻轮次相对改善、`min_epochs=15`、`relative_min_delta=0.005`、`patience=3` 判定平台期。仅训练 Loss 控制停止；不读取评估指标。
3. 每轮同步 MPS 后记录 Loss、轮次耗时、Early Stopping 状态，并原子更新含完整模型、Adam、RNG、词表顺序和历史的 `latest_checkpoint.pt`。
4. 对已达到的指定轮次及实际停止轮次，另存完整 Checkpoint、`.vec` 与元数据；增加明确的 Resume 校验与防覆盖规则。
5. 增加 CSV、日志、曲线、摘要及独立验收文件。没有修改模型结构、语料、学习率、维度、窗口、batch size、Loss 或优化器。

MPS 后端虽可保存与恢复当前版本提供的 RNG 状态，仍不保证跨设备或环境的逐位相同；本实验没有为了追求逐位确定性而改变算法。没有启用 CPU fallback。
