# Epoch Optimization Evaluation：跨轮次结果与分析

## 口径与运行状态

本实验只比较同一条 seed 42、完整 Reuters 连续训练轨迹的 E10、E15、E20、E25、E29。五份向量已按 `checkpoint_manifest.json` 核对 SHA-256，均为 31,081 词、64 维，词条及顺序完全一致。五次统一 Pipeline 都正常退出；KNN、SimLex、类比三个子任务的退出码也全部为 0。逐次命令、时间和日志见 `batch_run_status.json`、`batch_run.log`，各轮原始结果位于 `../epoch_N/evaluation/`。原始正式 10 轮模型单列为 Historical Baseline；其随机初始化不同，不参与严格轮数归因。本阶段未训练、续训或调整模型。

所有五轮使用相同的 49 个有效 KNN 查询词（50 词中的 `realm` 为 OOV）、680 个有效 SimLex 词对、8,591 道有效类比题；完整词表及候选词顺序、4/20/10 个随机展示案例、5 个语义类别绘图案例均逐一核对一致。类比覆盖率为 8,591/19,544 = 43.9572%，SimLex 为 680/999 = 68.0681%，KNN 为 49/50 = 98%。同一组有效样本与候选词使本轨迹内的指标可直接比较。

## 核心指标

| 模型 | Mean Batch Loss | KNN Top-10 均余弦 | SimLex Spearman ρ | 类比正确/8,591 | 类比准确率 | 语义正确/3,091 | 句法正确/5,500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Baseline† | 4.104708 | 0.490073 | 0.056712 | 36 | 0.4190% | 4 | 32 |
| E10 | 4.104294 | 0.492486 | 0.094645 | 44 | 0.5122% | 8 | 36 |
| E15 | 3.874511 | 0.505528 | 0.109856 | 89 | 1.0360% | 26 | 63 |
| E20 | 3.722499 | 0.513404 | 0.118914 | 111 | 1.2920% | 29 | 82 |
| E25 | 3.611909 | 0.517549 | 0.124439 | 146 | 1.6995% | 40 | 106 |
| E29 | 3.542100 | 0.518957 | 0.125883 | 152 | 1.7693% | 37 | 115 |

†历史参考来自原始正式训练与冻结的统一 Pipeline 复测，不能当作本次 E10 的重复实验。完整精度及每项覆盖率、维度、哈希、E10 差值见 `epoch_comparison.csv/json`。

相对 E10，E29 平均 Batch Loss 降低 0.562194（13.70%），KNN 均余弦增加 0.026471，SimLex ρ 增加 **0.031238**。类比多答对 108 题，准确率增加 **1.2571 个百分点**，相对 E10 提高 **245.45%**。百分比提升以 E10 的非零准确率为分母；E29 的绝对类比准确率仍只有 **1.7693%**。没有把不同性质的三个指标合成总分。

## KNN：均余弦与实际近邻

五个观测点的总体均余弦逐次升高，但 49 词中 E29 相比 E10 为 38 词升高、11 词下降。四个固定随机词的完整各轮 Top-10、排名与相似度在 `knn_case_comparison.csv`，全部 49 词逐词均值在 `knn_query_mean_comparison.csv`。

| 查询词 | E10 均值 → E29 均值 | E10 Top-3 → E29 Top-3 | 两轮 Top-10 交集 | 观察 |
| --- | ---: | --- | ---: | --- |
| police | 0.474458 → 0.474518 | becomleted, incapable, quibble → foodstuffs, multiyear, liquors | 2/10 | `becomleted` 消失，但大部分近邻仍难以解释为警察的语义相近词；E29 均值几乎未变。 |
| happy | 0.504564 → 0.613862 | pleased, satisfied, negotiating → pleased, satisfied, impressed | 5/10 | `unhappy`、`comfortable` 进入 E29 Top-10，`saturn` 消失；与情绪/状态有关的词增多，但反义词也可能因相似上下文而邻近。 |
| politics | 0.478991 → 0.500167 | broadcast, tk, tokyo → tk, investigate, sunstates | 3/10 | `broadcast` 消失，`tk` 仍列第一；出现 `investigate`，但仍有若干难解释的专名或缩写。 |
| war | 0.470557 → 0.478369 | distorting, govt, verging → axis, distorting, govt | 3/10 | `nakhimov` 消失，`axis`、`clash` 进入；`distorting` 仍靠前，改善并不整齐。 |

`happy` 的变化提供了直观的正面案例；`police` 则说明平均余弦变高不等于每个词的语义近邻改善。Reuters 新闻语料及低频词可能影响这些邻居，但本阶段未作完整词频诊断，不能把该解释写成已证实原因。

## SimLex：同一 680 个有效词对

Spearman ρ 在五个观测点上为 **0.094645 → 0.109856 → 0.118914 → 0.124439 → 0.125883**，逐次增加，但仍偏低。这里衡量的是 680 对词与人工评分的**排序一致性**，并非换算后的分数是否接近某一个人工分数。固定 20 对展示样本和指定六个案例的全部五轮结果在 `simlex_case_comparison.csv`。

| 词对 | 人工分 | E10 → E29 原始余弦 | 观察 |
| --- | ---: | ---: | --- |
| plead–beg | 9.08 | 0.0701 → 0.1768 | 同义词余弦升高，但绝对关联仍弱。 |
| shelter–hut | 6.47 | 0.1581 → 0.1311 | 没有随轮次增加而改善。 |
| horse–colt | 7.07 | -0.0977 → -0.0894 | 始终为负，和人工较高相似度不符。 |
| sharp–dull | 0.60 | 0.1407 → 0.1428 | 低人工相似度词对仍有正余弦。 |
| borrow–sell | 1.73 | 0.1382 → 0.2892 | 人工低分、模型余弦却持续升高，可能反映主题相关性或共用语境；未进一步验证。 |
| meat–bacon | 5.80 | -0.1578 → 0.0064 | 有改善但仍接近零。 |

上述单对变化只说明具体案例，不直接决定整体 Spearman。E25→E29 的 Spearman 增量仅 0.001444；相较 E10→E15 的 0.015211，后期边际变化变小。

## Analogical Reasoning：分类与题目迁移

总体正确数 **44 → 89 → 111 → 146 → 152**，E29 最多；语义类 **8 → 26 → 29 → 40 → 37**，在 E25 达到本次最高后下降；句法类 **36 → 63 → 82 → 106 → 115**，持续增加。14 个子类别的完整有效数、覆盖率、正确数和准确率在 `category_comparison.csv`，对应热力图在 `figures/analogy_category_heatmap.png`。例如 `gram6-nationality-adjective` 为 **26→45**，`gram3-comparative` 为 **4→37**；`family` 和 `gram1-adjective-to-adverb` 五轮均为 0。`currency` 从 E10 的 1 题变为 E29 的 0 题。类别表现并未同步改善。

相对 E10，E29 有 **116** 道原本错误的题变正确、**8** 道原本正确的题变错误（净增 108）。例如 `Beijing China Tokyo Japan` 的预测从 `records` 变为正确的 `japan`；`cheap cheaper low lower` 从正确的 `lower` 变为错误的 `high`。E25→E29 则新增正确 **15**、丢失正确 **9**，净增仅 **6**。全部 8,591 道可评估题在 E10 与后续每轮的迁移记录见 `analogy_prediction_transitions.csv`，汇总见 `analogy_transition_counts.json`。

固定随机展示的 10 道题在五轮中**全部仍预测错误**，虽然不少预测词改变；完整变化见 `analogy_case_comparison.csv`。这与整体正确数上升并不矛盾，也不能用这 10 题取代全量准确率。E29 的 152 道正确题中，`gram6-nationality-adjective` 有 45 道、`gram3-comparative` 有 37 道；标准答案为 `korean` 的有 25 道、`german` 的有 12 道。因此正确题仍集中于少数类别与答案词，但并非只集中于 `german`。五个语义绘图案例在各轮选择相同，原始向量和每轮图可从对应的 `evaluation/analogy/plot_data/` 与 `figures/` 查看。

## Loss、边际收益和解释边界

在五个已保存、已评估的点上，Loss 逐次下降，KNN 均余弦、SimLex ρ 和总体类比准确率逐次升高；这是一条**观察到的同向趋势**，不能凭单条 seed 42 轨迹证明 Loss 下降必然造成语义质量提升。KNN 的 `police` 与类比语义组 E25→E29 的反例也提示不同任务不一定同步改善。

E25→E29，Loss 从 **3.611909** 降到 **3.542100**，KNN 均余弦只增加 **0.001408**，SimLex ρ 只增加 **0.001444**，总体类比多答对 **6** 题，语义组少答对 **3** 题。第 27–29 轮平均 Batch Loss 的相邻改善连续低于 0.5%，按预设的训练 Loss 平台期规则在第 29 轮停止。这不是语义最优证明，也没有独立验证集；目前没有充分证据支持立即续训到更高 Epochs。

本次评估结果若用于选择轮次，只能称为**探索性模型选择**，不等同于在独立测试集上取得无偏最终性能。这里只有一次固定种子的训练轨迹，不支持跨随机种子稳定性结论。下一步建议见 `optimization_recommendations.md`；本阶段没有执行任何下一轮优化。

## 图与原始数据

六张 300 DPI PNG 在 `figures/`：`mean_batch_loss.png`、`knn_mean_cosine.png`、`simlex_spearman.png`、`analogy_overall_accuracy.png`、`analogy_semantic_syntactic_accuracy.png`、`analogy_category_heatmap.png`。绘图原始数据在 `plot_data/core_plots.json`。Loss 使用实际全部 29 轮；评估曲线仅使用 10、15、20、25、29 五个实测点，横轴间距按真实轮次绘制，没有第 30 轮评估结果或插值点。

独立验收见 `validation.json`：五轮模型哈希、词表顺序、共同有效样本集合、固定抽样、汇总数值、类比分类、绘图向量、六图及 212 个预先冻结文件的哈希均通过。
