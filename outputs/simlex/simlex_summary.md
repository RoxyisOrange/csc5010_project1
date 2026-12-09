# Step 8：Gold Standard Evaluation / SimLex-999

本阶段使用已冻结的正式 CBOW 词向量，仅进行 SimLex-999 词语相似度评估。依据为 [PROJECT_REQUIREMENTS.md](../../PROJECT_REQUIREMENTS.md) 第 3.2 节、老师的 [Project 1 and 2 Evaluations.pdf](../../materials/01_task_guidance/Project%201%20and%202%20%20Evaluations.pdf) 第 1–2 页、[基础模板](../../materials/03_evaluation_code/simlex-999%20golden%20standard%20template.py) 与 [templateLLY.py](../../materials/03_evaluation_code/simlex-999%20golden%20standard%20templateLLY.py)。`templateLLY.py` 提供了 `.vec` 读取、余弦、线性换算和 `scipy.stats.spearmanr` 的参考；其默认 `skipgram.vec`、对表头的猜测以及缺失的 OOV 明细与随机展示逻辑不适用于本项目，原模板未修改。

## 实际输入、方法与复现

- 正式向量：[cbow.vec](../formal_training/cbow.vec)，SHA-256 `b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036`。运行前强制核对该冻结哈希；原始 `utils.load_pretrained()` 读得 31,081 个 64 维向量，计算在 CPU 上进行。
- 数据：[simlex-999.txt](../../materials/04_evaluation_data/simlex-999.txt)，实际是 **999 行、每行三列、无表头**。保留每一行的原始词、评分文本及 1 起始物理行号；第 1 行 `old new 1.58` 已参与评估。人工评分均在 `[0,10]` 内。
- 查词时将两个单词各自转小写，与 Reuters 训练源码的 `word.lower()` 一致；显式检查两个词都在词表，避免 `Vocab.__getitem__` 的 `<unk>` 替代。对 OOV 词对列出缺失词，余弦和换算分数均留空。
- 有效词对的原始余弦为 `dot(v1,v2)/(norm(v1)×norm(v2))`，展示分数按老师要求为 `(cosine+1)×5`。原始加载器把文本解析为 float32；随后升为 float64 运算。CSV/JSON 保留计算值的完整精度，本文的四位小数只用于展示。向量非有限或零范数会单独写 `vector_anomalies.json` 并终止；本次没有此类异常。
- 在**全部有效词对**上用 `scipy.stats.spearmanr` 计算人工评分与模型原始余弦的排序相关系数；线性换算后的相关系数也核算一致。Spearman 是**排序相关性，不是准确率**，不能将单个词对的分数差异直接当作整体相关系数的原因，也没有设置成绩阈值。

项目根目录的实际复现命令是 `zsh outputs/simlex/reproduce.sh`，独立验收命令是 `zsh outputs/simlex/validate.sh`。脚本使用 `ai-cbow` 的 Python 3.11.18、PyTorch 2.15.0、NumPy 2.4.6、SciPy 1.17.1，并设置 `PYTHONNOUSERSITE=1`。原始命令、退出码和时间见 [run.log](run.log)、[validation.log](validation.log)，输入哈希与版本见 [evaluation_config.json](evaluation_config.json)。

## 实际结果与覆盖范围

| 指标 | 结果 |
| --- | ---: |
| 原始词对 | 999 |
| 可评估词对 | 680 |
| OOV 词对 | 319 |
| 覆盖率 | **680/999 = 68.0680680681%** |
| 缺失的不同单词 | 224 |
| 仅一个词缺失的词对 | 273 |
| 两词均缺失的词对 | 46 |
| 全部 680 对的 Spearman ρ（原始余弦） | **0.05671188869196123** |
| 全部 680 对的 Spearman ρ（换算分数） | **0.05671188869196123** |

完整 999 行在 [simlex_results.csv](simlex_results.csv)；[simlex_metrics.json](simlex_metrics.json) 保存覆盖率、相关系数以及各缺失词的出现次数和所影响词对数。两种评分的 Spearman 差为 **0**。`happy–cheerful`（原始第 4 行）因 `cheerful` OOV 而未参与相关系数，不作零分处理。

## 学号随机抽取的 20 对

老师要求随机展示 20 对，未指定种子。本项目沿用真实学号 **225040087** 作为可复现性约定：对原始顺序的 680 个有效词对调用独立 `random.Random(seed).sample(..., k=20)`，无放回且不按结果筛选。原始行号和抽样次序见 [sampling_config.json](sampling_config.json)；[sampled_pairs.csv](sampled_pairs.csv) 保留完整精度及全部字段。只要另一模型的有效词对集合和原顺序不变，相同种子会得到相同 20 对。

| 抽样序号 | 原始行 | Word 1 | Word 2 | Human Similarity | Raw Cosine Similarity | Scaled Model Similarity |
| ---: | ---: | --- | --- | ---: | ---: | ---: |
| 1 | 772 | dollar | people | 0.4 | 0.1119 | 5.5595 |
| 2 | 324 | meat | bacon | 5.8 | 0.3497 | 6.7485 |
| 3 | 594 | activity | movement | 7.15 | 0.0824 | 5.4121 |
| 4 | 565 | shelter | hut | 6.47 | -0.3001 | 3.4995 |
| 5 | 730 | cent | size | 0.4 | 0.1213 | 5.6065 |
| 6 | 850 | take | deliver | 4.37 | 0.2719 | 6.3594 |
| 7 | 22 | sharp | dull | 0.6 | 0.1963 | 5.9814 |
| 8 | 645 | milk | juice | 4.05 | 0.0538 | 5.2691 |
| 9 | 127 | horse | colt | 7.07 | -0.1422 | 4.2890 |
| 10 | 932 | keep | borrow | 2.25 | 0.1354 | 5.6771 |
| 11 | 320 | mouth | tooth | 6.3 | -0.0161 | 4.9197 |
| 12 | 748 | hole | wife | 0.68 | 0.1158 | 5.5789 |
| 13 | 670 | bed | chair | 3.5 | -0.0037 | 4.9816 |
| 14 | 785 | plead | beg | 9.08 | 0.0535 | 5.2673 |
| 15 | 312 | disc | computer | 3.2 | -0.0031 | 4.9843 |
| 16 | 441 | god | prey | 1.23 | -0.1018 | 4.4909 |
| 17 | 907 | borrow | sell | 1.73 | 0.2382 | 6.1911 |
| 18 | 781 | think | rationalize | 8.25 | 0.2245 | 6.1226 |
| 19 | 364 | oak | maple | 6.03 | 0.1560 | 5.7800 |
| 20 | 497 | shoulder | head | 3.42 | 0.1596 | 5.7982 |

## 初步分析素材

**直接观察：** ρ≈0.0567，方向为正但很接近 0，表明在这 **680 个可评估词对**中，模型对相似程度的排序与人工排序仅有很弱的一致性。例如随机样本中，`meat–bacon` 的人工分数 5.8、模型换算分数 6.7485，高于 `dollar–people` 的 0.4、5.5595；这组相对次序一致。`think–rationalize`（8.25、6.1226）高于 `keep–borrow`（2.25、5.6771），`oak–maple`（6.03、5.7800）高于 `hole–wife`（0.68、5.5789），也是一致的局部例子。这些例子不能代表全部词对。

**明显的排序冲突：** `sharp–dull` 人工仅 0.6，模型却给 5.9814，高于 `plead–beg` 的 9.08、5.2673；`shelter–hut` 人工 6.47，模型只给 3.4995，低于 `hole–wife` 的 0.68、5.5789。`horse–colt` 人工 7.07，但模型原始余弦为 -0.1422。这些是真实的词对与分数，不是按好坏挑选的展示样本。`sharp–dull` 是反义关系，在相似上下文中可能出现，因此它的高模型分数可能反映“相关”而非“相似”；本实验没有直接测量上下文，不能将此解释写成已证实的原因。

**语料频率证据及限制：** 按训练源码对完整 Reuters 的句子 token 转小写后计数，`shelter=1`、`hut=2`、`plead=1`、`beg=1`、`horse=6`、`colt=4`，而 `dollar=1646`、`people=216`。抽样词的实际频次记录在 [sampled_term_frequencies.json](sampled_term_frequencies.json)。低频词的训练上下文较少，**可能**造成不稳定的词向量；Reuters 的新闻与财经领域也**可能**使主题相关性突出。这些是假设性的解释，不能由词频和本次相关系数单独证明因果关系。319 个 OOV 词对被排除，故 ρ 的结论限于可覆盖的 680 对，不能直接代表全部 999 对。

**与 KNN 的关联：** [Step 7 的 KNN](../knn/knn_summary.md) 中 `politics → iringa`、`happy → hdpe` 等近邻难以按通常语义解释；本次随机 SimLex 样本也有多处与人工排序相反的例子，两项观察在定性上相符。KNN 的 Top-10 平均余弦约 0.4901 和本次 Spearman ρ≈0.0567 衡量不同问题，不能直接比较数值或把前者视作后者的预测。`happy–cheerful` 的 OOV 也提醒我们，词表覆盖限制了可观察范围。

## 独立验收

[validation.json](validation.json) 所有检查均通过：冻结向量 SHA；999 行及首行；有效/OOV 判断、224 个缺失词与覆盖率；OOV 分数字段留空；全部有效余弦的有限性、范围和线性换算；16 对从 `.vec` 原始文本用 NumPy 独立复算的余弦（最大绝对差 `7.96×10^-9`）。另以**手写平均名次**处理人工分数并列值，再计算名次的 Pearson 相关系数，得到同一个 `0.05671188869196123`；相关系数确实使用 680 对，原始与换算分数的名次相同。学号抽样重放相同、20 行与完整 CSV 一致。评估入口的另一组向量路径和输出路径仅作 `--dry-run` 参数解析检查，未评估其他模型。评估开始前记录的 57 个正式向量、上游源码、KNN 文件及老师原始材料的哈希均未改变，详见 [input_baseline_sha256.json](input_baseline_sha256.json)。

本阶段没有绘图、重新训练或调整参数。Step 8 已完成，可进入 Step 9 Analogical Reasoning。
