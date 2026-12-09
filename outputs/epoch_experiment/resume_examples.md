# 续训命令示例（未执行）

下列命令以项目根目录为工作目录，先激活 `ai-cbow` 并设置与正式运行相同的环境变量。`--max-epochs` 是**累计目标轮数**。从已完成第 20 轮的 Checkpoint 恢复到 30 轮时，下一轮是第 21 轮；不会再从第 1 轮开始。

```sh
cd /Users/Developer/Project1or2
conda activate ai-cbow
export NLTK_DATA="$PWD/data/nltk_data"
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src" PYTORCH_ENABLE_MPS_FALLBACK=0
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/ai-cbow-mplconfig XDG_CACHE_HOME=/private/tmp/ai-cbow-xdg-cache
python -u src/train_cbow_experiment.py --max-epochs 30 --min-epochs 15 --seed 42 \
  --relative-min-delta 0.005 --patience 3 --checkpoint-epochs 10,15,20,25,30 \
  --output-dir outputs/epoch_experiment/branch_from_20 \
  --resume outputs/epoch_experiment/epoch_20/checkpoint.pt
```

若只是恢复**当前轨迹**中断后最近完成的一轮，且它尚未因 Early Stopping 结束，可将 `--output-dir` 设为原轨迹目录、`--resume` 指向该目录的 `latest_checkpoint.pt`。入口拒绝在原目录从较旧的里程碑回退，以免覆盖后续轮次。

若 Checkpoint 已因平台期条件停止，入口默认拒绝续训。确需延长时，必须使用**新的输出目录**并显式加 `--reset-stopping-state`；此选择和停止计数重置会记录在 `training_config.json` 的 `resume_events`，不能作为本次预先定义的单次连续训练结果。

原始 10 轮 Baseline 未存优化器和 RNG 状态，不能用于本入口的精确续训；本实验从头初始化。
