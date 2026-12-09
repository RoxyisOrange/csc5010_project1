# 冻结 Baseline：CBOW，10 epochs

此文件汇总 Step 6–9 已验收的原始产物，并记录 Step 10 的独立复测。原始目录未覆盖；其 77 个文件在 Step 10 开始前的 SHA-256 清单见 [baseline_artifact_hashes.json](baseline_artifact_hashes.json)，复测后的核查见 [baseline_comparison.json](baseline_10epoch/baseline_comparison.json)。

| 项目 | 冻结值或路径 |
| --- | --- |
| 模型 | CBOW；完整 NLTK Reuters；10 epochs；64 维；min_freq=1；MPS；原始 FP32 |
| 正式向量 | [outputs/formal_training/cbow.vec](../formal_training/cbow.vec) |
| 向量 SHA-256 | `b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036` |
| 训练指标 | [outputs/formal_training/training_metrics.csv](../formal_training/training_metrics.csv)；第 10 轮 Mean Batch Loss **4.104708**（来自该文件，非评估脚本推测） |
| 原始 KNN | [outputs/knn](../knn/)；49/50，有效查询覆盖率 **0.98**；平均余弦 **0.4900726362325884** |
| 原始 SimLex | [outputs/simlex](../simlex/)；680/999，覆盖率 **0.6806806806806807**；Spearman ρ **0.05671188869196123** |
| 原始类比 | [outputs/analogy](../analogy/)；8,591/19,544，覆盖率 **0.43957224723700367**；Top-1 **36/8,591 = 0.004190431847282039** |
| 类比语义类 | **4/3,091 = 0.0012940795858945326** |
| 类比句法类 | **32/5,500 = 0.005818181818181818** |
| 独立复测 | [baseline_10epoch](baseline_10epoch/)；三个阶段退出码均为 0；[统一指标](baseline_10epoch/all_metrics.json) |

复测对原始 KNN 的 490 条近邻及 50 条覆盖统计、SimLex 的全部 999 行、类比的全部 19,544 行及 16 条分类统计逐行核对；抽样、5 份类比绘图向量数据、4 张 KNN 图和 10 张类比图的名称与尺寸均一致。本机本次生成的 PNG 字节也一致。Step 9 预存的源码、老师材料和其他输入文件哈希清单中 71 个文件也保持一致。数值允许 `1e-12` 的绝对或相对误差；所有核心指标实际一致。比较脚本为 [validate_baseline.py](validate_baseline.py)。

这份记录只是项目内部复现与后续比较基准，不是老师新增评分项，也不把训练 Loss 与三项评估指标加权合成总分。
