# Step 7：CBOW K-nearest Neighbors Evaluation

本阶段只评估正式训练的 CBOW 词向量，未重新训练模型，也未执行 SimLex 或类比实验。依据为项目根目录的 [PROJECT_REQUIREMENTS.md](../../PROJECT_REQUIREMENTS.md) 第 3.1 节、老师的 [评估说明](../../materials/01_task_guidance/Project%201%20and%202%20%20Evaluations.pdf) 第 1 页、[Read Me.txt](../../originals/Read%20Me.txt)（无页码），以及 [evaluateCD.py](../../materials/03_evaluation_code/evaluateCD.py) 第 18–25 行和 [KNN 模板](../../materials/03_evaluation_code/K-Nearest%20Neighbour%20template.py) 第 9–12 行。后两份模板中的查询清单一致，均为原始顺序的 50 词。

## 方法与复现

- 输入为 [正式 cbow.vec](../formal_training/cbow.vec)，运行前校验 SHA-256：`b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036`。调用上游原始 `utils.load_pretrained()` 读取 31,081 个 64 维向量。仅在 CPU 上计算。
- 对每个有效查询词，使用余弦相似度在**完整词表**中检索，并显式排除查询词自身。老师参考代码搜索整个嵌入矩阵，因此保留 `<unk>`、`<pad>`、`<bos>`、`<eos>` 作为候选；最终 490 条近邻中没有特殊 token。不对候选词作额外词频过滤。
- 将载入的向量转为 float64，按行作 L2 归一化，再一次计算 49×31,081 的查询词与候选词点积矩阵；不建立全词表两两相似度矩阵。各行按余弦降序取 10 词。若余弦值完全相同，则按 `.vec` 原词表索引升序决定名次。
- 每个有效词的指标为其 10 个近邻余弦值的算术平均；总体指标为 49 个有效查询词均值的算术平均。CSV 和 JSON 保留计算所得的完整数值，本文与图中仅为展示而四舍五入。**余弦相似度不是准确率。**
- 随机抽样使用真实学号 `225040087` 作为独立 `random.Random` 的种子，在老师原始 50 词顺序上执行 `sample(range(50), k=50)` 形成不重复随机序列，再依序选出前 4 个有效词。如果遇到 OOV，会记录并沿同一序列继续；本次前 4 个均有效，无替补。完整顺序和所检查的索引见 [sampled_queries.json](sampled_queries.json)。

实际工作目录为项目根目录，运行 `zsh outputs/knn/reproduce.sh`；独立核查运行 `zsh outputs/knn/validate.sh`。脚本使用 `/opt/anaconda3/envs/ai-cbow/bin/python` 并设置 `PYTHONNOUSERSITE=1`、`PYTHONDONTWRITEBYTECODE=1` 和绘图后端。实际命令、起止时间、退出状态见 [run.log](run.log) 和 [validation.log](validation.log)。绘图新增的 Matplotlib 及其依赖已记录在根目录 [requirements.txt](../../requirements.txt)。

## 总体结果

| 指标 | 实际结果 |
| --- | ---: |
| 老师指定查询词 | 50 |
| 可评估查询词 | 49 |
| OOV | 1：`realm` |
| 查询词覆盖率 | 49/50 = 98% |
| 每个有效词的近邻数 | 10 |
| 有效近邻记录 | 490 |
| 总体 Top-10 平均余弦相似度 | **0.4900726362325884** |
| 总体均值分母 | **49** |

`realm` 未被替换，也未被赋予零相似度；它在 [knn_query_summary.csv](knn_query_summary.csv) 中标为 OOV、均值留空。全部 490 条真实排名和原始精度相似度见 [knn_results.csv](knn_results.csv)。

### 50 个查询词的逐词统计

下表按老师原始顺序排列。数值为该词 Top-10 近邻平均余弦相似度；四位小数仅用于展示，完整精度见 [knn_query_summary.csv](knn_query_summary.csv)。

| 查询词 | 均值 | 查询词 | 均值 |
| --- | ---: | --- | ---: |
| 1. july | 0.6141 | 2. reliable | 0.4745 |
| 3. play | 0.4803 | 4. willing | 0.5251 |
| 5. good | 0.4652 | 6. very | 0.4745 |
| 7. patient | 0.4634 | 8. concerned | 0.5039 |
| 9. important | 0.5162 | 10. powerful | 0.4718 |
| 11. quickly | 0.4604 | 12. generally | 0.4548 |
| 13. gradually | 0.4583 | 14. happy | 0.5121 |
| 15. able | 0.5480 | 16. close | 0.4930 |
| 17. near | 0.4633 | 18. saturday | 0.4954 |
| 19. friend | 0.4744 | 20. company | 0.4666 |
| 21. road | 0.5034 | 22. plane | 0.4753 |
| 23. war | 0.4876 | 24. politics | 0.5049 |
| 25. building | 0.4613 | 26. student | 0.4416 |
| 27. university | 0.4440 | 28. realm | OOV |
| 29. china | 0.4811 | 30. experience | 0.4453 |
| 31. police | 0.4649 | 32. give | 0.5160 |
| 33. create | 0.5151 | 34. tell | 0.4919 |
| 35. become | 0.5268 | 36. lack | 0.5162 |
| 37. win | 0.4749 | 38. help | 0.4813 |
| 39. gain | 0.5098 | 40. get | 0.5337 |
| 41. take | 0.4920 | 42. use | 0.4799 |
| 43. set | 0.4708 | 44. find | 0.4964 |
| 45. increase | 0.5192 | 46. difficult | 0.4753 |
| 47. go | 0.5139 | 48. man | 0.4700 |
| 49. ten | 0.5235 | 50. year | 0.4820 |

## 学号随机抽取的四词与完整 Top-10

随机序列前四个零起点索引为 `30, 13, 23, 22`，依次对应 `police, happy, politics, war`。下表括号内为余弦相似度，保留四位小数；完整精度见 CSV。四张 300 DPI 独立横向柱状图使用相同的 `[-1, 1]` 横轴，并直接从保存的 CSV 绘制。后续报告可按已确定的 2×2 版式使用。

| 名次 | police | happy | politics | war |
| ---: | --- | --- | --- | --- |
| 1 | sitting (0.5040) | talking (0.5854) | iringa (0.5433) | imbalance (0.5381) |
| 2 | lion (0.5029) | icc (0.5183) | tragedy (0.5244) | practices (0.5305) |
| 3 | particulartly (0.4713) | interested (0.5171) | refile (0.5183) | breakout (0.5202) |
| 4 | freezings (0.4699) | lengthy (0.5127) | accommodation (0.5153) | crafting (0.4943) |
| 5 | wednesday (0.4569) | negotiated (0.5014) | privatization (0.5044) | surplus (0.4814) |
| 6 | stirred (0.4560) | happened (0.4986) | hartley (0.4959) | nahayan (0.4709) |
| 7 | basra (0.4540) | hdpe (0.4978) | mcandrews (0.4953) | sanctions (0.4670) |
| 8 | collaterals (0.4473) | threatened (0.4975) | troubles (0.4884) | clayton (0.4606) |
| 9 | nickel (0.4441) | important (0.4973) | quickly (0.4822) | disproportionate (0.4574) |
| 10 | seedlings (0.4425) | complied (0.4952) | consortium (0.4818) | imbalances (0.4552) |
| **均值** | **0.4649** | **0.5121** | **0.5049** | **0.4876** |

图片：[police](figures/knn_01_police.png) · [happy](figures/knn_02_happy.png) · [politics](figures/knn_03_politics.png) · [war](figures/knn_04_war.png)。图的数据快照见 [figure_data.json](figure_data.json)。

## 初步分析素材

**直接观察：** 整体均值约 0.4901 只表示每个有效词最相近的 10 个向量在几何上的平均接近程度，不能单凭它判断语义质量。四组结果中，`politics → privatization` 和 `war → sanctions` 有明显主题关系，`happy → interested` 至少有宽泛的情绪或态度联系；`police → lion`、`happy → hdpe`、`politics → iringa` 和 `war → nahayan` 则难以按通常词义解释为近义词。`war → imbalance / surplus` 更像新闻或经济话题关联，而非同义关系。这里对“合理”的判断是人工语义评论，不是额外的定量指标。

**已有词频证据：** 按原训练流程对完整 Reuters 的句子 token 小写后计数，`politics` 出现 **2** 次、`police` **23** 次、`happy` **26** 次、`war` **202** 次；一些较难解释的近邻 `lion`、`freezings`、`nahayan` 各 **1** 次，`iringa` **2** 次。具体统计保存在 [term_frequencies.json](term_frequencies.json)。这些频次与源码 `min_freq=1` 一致，说明低频词确实参与训练。

**合理解释及边界：** 低频 token 的上下文证据少，可能令其词向量不稳定；Reuters 新闻语料偏向财经、政治和事件报道，可能让 `privatization`、`sanctions` 等主题词靠近相关查询词。CBOW 从上下文预测目标词，学到相近上下文的词不必是同义词。这些是对观察的解释，当前 KNN 实验没有做因果检验，不能据此断言某个异常近邻的唯一成因。`realm` 的 OOV 限制则是直接由正式词表与查询清单核实的事实。

## 独立验收与异常

[validation.json](validation.json) 的全部检查通过：正式向量 SHA 一致；50 词原顺序和 49/1 覆盖一致；每个有效词恰好 10 条，排除自身且无重复，余弦有限并位于 [-1,1]、排名降序；逐词及总体均值独立复算一致。另从原始 `.vec` 文本用 NumPy 的 `dot/(norm·norm)` 独立计算 6 个随机有效查询词，Top-10 名次全部一致，余弦最大绝对差约 `1.00×10^-8`。学号抽样重放相同，四张图的数据与 CSV 一致，PNG 均约 2850×1890 像素、300 DPI。上游训练源码、正式词向量及老师原始材料的哈希均未改变。

执行时 Fontconfig 提示缓存目录不可写，Matplotlib 随后构建字体缓存；进程退出码为 **0**，四张图片已生成并目视检查，未影响结果。Step 7 已完成，可在 Step 8 开始 Gold Standard/SimLex 评估；本阶段没有运行该实验。
