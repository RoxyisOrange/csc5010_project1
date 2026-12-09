# Step 6：CBOW MPS 正式训练结果

## 结论与运行边界

**正式训练成功。** 使用完整 NLTK Reuters、原始 CBOW 架构与默认训练超参数，在 Apple M5 的 MPS 上从随机初始化开始完成 **10/10 epochs**，Python 训练进程真实退出码为 **0**。没有从 CPU 或 MPS 冒烟测试的词向量继续训练；未进行超参数搜索、混合精度、Skip-gram 或正式评估。

正式产物为本目录的 [cbow.vec](cbow.vec)，与 [CPU 冒烟](../smoke_test/cbow.vec)及 [MPS 加速测试](../mps_smoke_test/cbow.vec)分开保存，三者 SHA-256 不同。完整原始 stdout/stderr 与 tqdm 进度见 [training.log](training.log)；机器可读的配置、每轮指标、退出状态和向量检查分别见 [training_config.json](training_config.json)、[training_metrics.csv](training_metrics.csv)、[run_status.json](run_status.json)、[artifact_check.json](artifact_check.json)。[epoch_status.log](epoch_status.log) 是后台运行期间实时输出的逐轮简表。

## 环境、设备与源码

| 项目 | 实际配置 |
| --- | --- |
| 运行方式 | 从项目根目录执行 `screen -dmS ai-cbow-formal /bin/zsh /Users/Developer/Project1or2/outputs/formal_training/run_formal.sh`，独立后台会话运行；会话随训练完成退出 |
| 工作目录 | `/Users/Developer/Project1or2/outputs/formal_training` |
| 训练命令 | `/opt/anaconda3/envs/ai-cbow/bin/python -u /Users/Developer/Project1or2/src/cbow_mps.py`，由 [run_formal.py](run_formal.py) 启动、捕获完整日志与真实退出码 |
| 环境变量 | `NLTK_DATA=/Users/Developer/Project1or2/data/nltk_data`；`PYTHONNOUSERSITE=1`；`PYTHONPATH=/Users/Developer/Project1or2/src`；`PYTORCH_ENABLE_MPS_FALLBACK=0`；`PYTHONDONTWRITEBYTECODE=1` |
| 软件 | Python 3.11.18、PyTorch 2.15.0、NLTK 3.10.4、tqdm 4.70.1 |
| 硬件与设备 | MacBook Air Mac17,3、Apple M5、24 GB RAM；训练设备显式为 `mps`，GPU 不可用时会报错而不会转用 CPU |
| 数值精度与随机性 | PyTorch 原始 FP32；上游与适配版均未设随机种子，保留原始随机初始化和 batch shuffle 策略 |

正式 [MPS 适配源码](../../src/cbow_mps.py)相对 [上游原样源码](../../src/cbow.py)仅改三处：显式选择 MPS、每轮 Loss 打印前同步 MPS、调用原样 `save_pretrained` 前将 embedding 权重一次性转到 CPU。完整 diff 与原因见 [source_changes.md](source_changes.md)。MPS 训练算子验证来自 [加速测试](../mps_smoke_test/mps_smoke_summary.md)；正式运行前的 CPU 转换与原始保存/加载函数验证见 [preflight.log](preflight.log)。模型参数、输入和目标都按源码转到 MPS，且禁用 PyTorch 的 MPS CPU fallback。

## 训练数据与参数

| 项目 | 实际值 |
| --- | ---: |
| Reuters 文档 / 句子 | 10,788 / 54,716 |
| 原始 `reuters.words()` token / 源码读取的 `reuters.sents()` token | 1,720,901 / 1,720,917 |
| 词表大小 / CBOW 样本数 | 31,081 / 1,611,527 |
| 每轮 batch / batch size | 1,574 / 1,024 |
| embedding dimension / 上下文窗口 | 64 / 左右各 2 词 |
| epochs / 学习率 / 最小词频 | 10 / 0.001 / 1 |
| 优化器 / 损失 | Adam / log_softmax 后的 NLLLoss |
| 模型参数量 | **4,009,449**：embedding 1,989,184；输出层权重 1,989,184；偏置 31,081 |

以上数据与参数量由未修改的 Reuters 加载函数和 [产物检查脚本](inspect_artifact.py)复核，和 CPU、MPS 1 epoch 测试一致。样本数按原始 `CbowDataset` 的 BOS/EOS 与左右各 2 词窗口规则计算。

## 完整 10 轮指标

| Epoch | Batch 数 | 原始累计 Loss | 平均 Batch Loss | 该轮训练循环墙钟时间（秒） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,574 | 10,195.44 | 6.477408 | 57.519 |
| 2 | 1,574 | 8,269.75 | 5.253971 | 59.902 |
| 3 | 1,574 | 7,717.16 | 4.902897 | 63.042 |
| 4 | 1,574 | 7,380.37 | 4.688926 | 59.465 |
| 5 | 1,574 | 7,139.75 | 4.536055 | 57.457 |
| 6 | 1,574 | 6,952.52 | 4.417103 | 58.551 |
| 7 | 1,574 | 6,799.53 | 4.319905 | 58.580 |
| 8 | 1,574 | 6,670.21 | 4.237745 | 58.760 |
| 9 | 1,574 | 6,558.70 | 4.166900 | 58.727 |
| 10 | 1,574 | 6,460.81 | 4.104708 | 59.161 |

10 轮 Loss 均为有限数值，且逐轮下降：从 **10,195.44** 到 **6,460.81**，下降 **3,734.63**（约 **36.63%**）。源码的原始 `Loss: {total_loss:.2f}` 是每轮 1,574 个 batch 平均 NLL 的累计值；平均 Batch Loss 由该两位小数累计值除以 1,574 得出，因此保留了原始日志精度。未因 Loss 波动调整参数或重训。

每轮耗时由外部 [run_formal.py](run_formal.py)在该轮第一次 tqdm 输出与**源码执行 `torch.mps.synchronize()` 后打印 Loss**之间测量，覆盖训练循环中的数据加载、CPU→MPS 输入复制、前反传和参数更新；不是单独的 GPU kernel 时间。10 轮测得的训练循环时间合计 **591.164 秒**。从启动 Python 子进程到其退出的端到端时间为 **608.384 秒（10 分 8.384 秒）**，差额 **17.220 秒**包含初始语料/词表/样本构建、模型初始化、最终向量保存及测量边界外的开销。GPU kernel-only 时间和峰值内存未测量，不能据此宣称精确值。

CPU 冒烟测试的 1 epoch 训练进度条约 232 秒；MPS 1 epoch 加速测试约 59 秒，**同一训练循环口径**约快 3.9 倍。此前 MPS 临时版直接逐元素读取 GPU 向量，使 1 epoch 的端到端耗时达到 501.73 秒；正式版一次性转 CPU 后，10 epochs 端到端为 608.384 秒。不同 epoch 数或保存方式的端到端数字不直接用于加速比。

## 正式向量完整性与 KNN 词表覆盖

| 检查 | 实际结果 |
| --- | --- |
| 文件大小 / SHA-256 | **15,181,000 字节** / `b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036` |
| 文件头 / 实际向量 | `31081 64` / 31,081 个词条，每条 64 维；词条顺序与训练词表一致 |
| 数值与格式 | 0 个格式或维度错误、0 个 NaN/Inf、0 个重复词条、0 个全零向量 |
| 原始加载函数 | `utils.load_pretrained()` 成功，得到 `(31081, 64)` FP32 张量，所有分量有限 |
| 老师 50 个 KNN 查询词 | **49 个在词表中，`realm` 缺失**；未替换、未进行近邻或相似度计算 |

`realm` 为本训练语料与词表规则下的 OOV。进入 Step 7 时应明确列出，并在 KNN 结果中说明实际可计算查询数和均值分母，不能静默替换或把 `<unk>` 向量当作 `realm`。

## 异常与完整性边界

正式训练日志无 Python traceback、MPS OOM、NaN/Inf Loss 或其他训练警告；进程退出码 0。先前 `/usr/bin/time -l` 权限错误没有用于本次计时。后台 `screen` 会话在训练结束后正常退出，原始完整日志与逐轮状态均留在本目录。

`src/cbow.py`、`src/utils.py`、`src/vocab.py` 和 `src/LICENSE` 的 SHA-256 与 [SOURCE_PROVENANCE.md](../../src/SOURCE_PROVENANCE.md)中的上游记录一致；老师原始材料的校验全部通过。正式产物只在 `outputs/formal_training/`，没有覆盖任何冒烟测试或 MPS 加速测试文件。

**Step 7 前置条件：** 正式 CBOW 向量已可读取，词表与维度已核验，KNN 指定查询词覆盖情况已知。可以进入 KNN Evaluation，同时必须按需求文档处理 `realm` OOV 与 49 个可计算查询词的统计口径。
