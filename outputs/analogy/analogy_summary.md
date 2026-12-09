# Step 9：CBOW Analogical Reasoning Evaluation

本阶段只使用已冻结的 10 epochs 正式 CBOW 向量，不重新训练或调整模型。依据为 [PROJECT_REQUIREMENTS.md](../../PROJECT_REQUIREMENTS.md) 第 3.3 节、老师 [Project 1 and 2 Evaluations.pdf](../../materials/01_task_guidance/Project%201%20and%202%20%20Evaluations.pdf) 第 2–4 页、[Analogy Reasoning Evaluation details.pdf](../../materials/01_task_guidance/Analogy%20Reasoning%20Evaluation%20details.pdf) 第 1 页、[助教课件](../../materials/01_task_guidance/Project_1_and_2_evaluation_Yue_Lin.pdf) 第 24、27–28 页，以及 [evaluateCD.py](../../materials/03_evaluation_code/evaluateCD.py) 和 [类比模板](../../materials/03_evaluation_code/analogical%20reasoning%20template.py)。老师要求类比准确率和随机展示 10 例；14 类细分及两大类统计是本项目的诊断补充，不作为老师新增评分项。

## 输入、计算与复现

- [正式 cbow.vec](../formal_training/cbow.vec) 运行前 SHA-256 已核对为 `b6eaa03f3448b81fca78663219d62cc9436149e9c74830f418268c0c997e2036`。通过上游原始 `utils.load_pretrained()` 读取 **31,081×64** 词向量；CPU 上用 float64 计算。上游加载器先把文本读为 float32，故这里的 float64 只避免后续运算再次舍入，未恢复文本十进制值的额外精度。
- [原始类比数据](../../materials/04_evaluation_data/analogical%20reasoning%20task.txt) 实际共有 **19,558 行**：冒号开头的 14 个类别标题，以及 **19,544** 道 A B C D 题目。5 个语义类别共 **8,869** 题，9 个句法类别共 **10,675** 题。标题不进入题目结果；[analogy_results.csv](analogy_results.csv) 保留全部题目的物理行号、原始文本和原始/小写匹配词。
- 查词使用与训练一致的 `.lower()`，仅四词 A/B/C/D 均直接存在于词表时评估。OOV 题记录缺失词，预测与分数留空，不使用 `<unk>`，也不计入错误数。
- 对有效题先用**原始向量**计算 `v(B) − v(A) + v(C)`，再与预归一化的完整词表候选向量计算余弦。分 **128 题/批** 检索，不构造全词表两两相似度矩阵。候选包含特殊 token，明确排除 A/B/C，但不额外排除 D；完全相同的余弦按原词表索引升序决定 Top-1。预测词与小写标准答案相同才判正确。
- 若词表向量或预测向量非有限、零范数，脚本写单独的异常 JSON 并报错终止；本次无此异常。完整运算精度保存在 CSV/JSON，仅下文显示时四舍五入。

项目根目录的实际运行命令：

~~~sh
zsh outputs/analogy/reproduce.sh
zsh outputs/analogy/validate.sh
~~~

[run.log](run.log) 记录实际命令、批次进度、时间与退出码；[evaluation_config.json](evaluation_config.json) 记录输入哈希、设备、批大小、版本和计算口径。参数化入口 `src/evaluate_analogy.py` 支持 `--vector-path`、`--data-path`、`--output-dir`、`--seed`、`--dry-run`，还可用 `--batch-size` 调整内存批大小和 `--include-combined` 选择三线图。自定义向量可另给 `--expected-vector-sha256`；默认正式向量始终强制校验冻结哈希。`--dry-run` 不读取向量或开展评估。

## 总体及两大类结果

| 范围 | 总题目 | 有效 | OOV | 覆盖率 | 正确 | 错误 | 有效题 Top-1 Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | **19,544** | **8,591** | **10,953** | **43.9572%** | **36** | **8,555** | **36/8,591 = 0.4190%** |
| Semantic | 8,869 | 3,091 | 5,778 | 34.8517% | 4 | 3,087 | 0.1294% |
| Syntactic | 10,675 | 5,500 | 5,175 | 51.5222% | 32 | 5,468 | 0.5818% |

准确率始终用**有效题数**作分母，整体与两大类均从题目数及正确数汇总，未平均类别百分比。准确率较低不等于完全没有学到语言关系，见后文实际答对的例子。本次没有特殊 token 被选作 Top-1；它们仍在候选集合中。[analogy_metrics.json](analogy_metrics.json) 保存全部精度和缺失词统计。

## 14 个子类别

下表的类别名称严格保留数据标题中的 `gram1` 等前缀。[category_metrics.csv](category_metrics.csv) 同时保存这 14 行及 Semantic/Syntactic 两个汇总行。各类均有有效题；若后续模型出现某类有效数为零，脚本会将准确率留空，而非记为 0。

| 类别 | 总题 | 有效 | OOV | 覆盖率 | 正确 | Top-1 Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| capital-common-countries | 506 | 342 | 164 | 67.59% | 1 | 0.2924% |
| capital-world | 4,524 | 863 | 3,661 | 19.08% | 2 | 0.2317% |
| currency | 866 | 236 | 630 | 27.25% | 0 | 0.0000% |
| city-in-state | 2,467 | 1,630 | 837 | 66.07% | 0 | 0.0000% |
| family | 506 | 20 | 486 | 3.95% | 1 | 5.0000% |
| gram1-adjective-to-adverb | 992 | 552 | 440 | 55.65% | 0 | 0.0000% |
| gram2-opposite | 812 | 272 | 540 | 33.50% | 1 | 0.3676% |
| gram3-comparative | 1,332 | 1,056 | 276 | 79.28% | 2 | 0.1894% |
| gram4-superlative | 1,122 | 380 | 742 | 33.87% | 2 | 0.5263% |
| gram5-present-participle | 1,056 | 552 | 504 | 52.27% | 0 | 0.0000% |
| gram6-nationality-adjective | 1,599 | 906 | 693 | 56.66% | 23 | 2.5386% |
| gram7-past-tense | 1,560 | 1,056 | 504 | 67.69% | 4 | 0.3788% |
| gram8-plural | 1,332 | 306 | 1,026 | 22.97% | 0 | 0.0000% |
| gram9-plural-verbs | 870 | 420 | 450 | 48.28% | 0 | 0.0000% |

Semantic 只有 3,091/8,869 题可评估；尤其 `family` 仅 **20** 道有效题，其 5% 是 **1/20**，不能凭这个百分比断言该关系优于其他类别。`gram6-nationality-adjective` 贡献 **23/36** 个正确预测；在全量结果里，36 道正确题的标准答案有 **20** 道是 `german`。这显示正确预测集中在少数模式/答案，不能把 36 道视为广泛而均匀的关系掌握。

## 学号随机抽取的 10 道题

老师要求随机展示 10 例，但未规定种子。本项目使用学号 **225040087**，从原始顺序的 8,591 道有效题中由独立 `random.Random(seed).sample(..., k=10)` 无放回抽取，不按结果筛选。本次**10 道均预测错误**，全部原样保留。下表两个余弦分别是预测向量与检索词、与标准答案的余弦；完整数值与原始大小写见 [sampled_questions.csv](sampled_questions.csv)。

| 序号 | 原始行 | Category | A:B :: C:D | Predicted Word | 结果 | cos(预测,检索) | cos(预测,标准) |
| ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| 1 | 17070 | gram7-past-tense | spending:spent :: predicting:predicted | waive | Incorrect | 0.5271 | 0.1772 |
| 2 | 9442 | gram1-adjective-to-adverb | professional:professionally :: sudden:suddenly | gaspar | Incorrect | 0.4640 | 0.1774 |
| 3 | 14411 | gram6-nationality-adjective | Brazil:Brazilian :: Mexico:Mexican | favorite | Incorrect | 0.4897 | -0.0283 |
| 4 | 13784 | gram5-present-participle | run:running :: slow:slowing | strackbein | Incorrect | 0.4859 | 0.2164 |
| 5 | 16402 | gram7-past-tense | listening:listened :: walking:walked | incidences | Incorrect | 0.4635 | 0.2666 |
| 6 | 426 | capital-common-countries | Rome:Italy :: Beijing:China | peacetime | Incorrect | 0.4971 | 0.4192 |
| 7 | 15168 | gram6-nationality-adjective | Korea:Korean :: Israel:Israeli | term | Incorrect | 0.5018 | -0.0472 |
| 8 | 5457 | currency | Japan:yen :: Brazil:real | guilder | Incorrect | 0.5218 | -0.1147 |
| 9 | 9383 | gram1-adjective-to-adverb | possible:possibly :: swift:swiftly | salutary | Incorrect | 0.4833 | -0.1062 |
| 10 | 16666 | gram7-past-tense | running:ran :: thinking:thought | archives | Incorrect | 0.5136 | 0.1385 |

完整随机规则、有效题池大小及原始行号见 [sampling_config.json](sampling_config.json)。`Japan:yen :: Brazil:real` 检索为同属货币名称的 `guilder`，但它并非标准答案；这是可见的主题/类型关联，不能按严格 Top-1 规则判对。`Rome:Italy :: Beijing:China` 的标准答案余弦为 0.4192，而检索词为 0.4971，说明两者并非同一个词；近似接近也不等于预测正确。

## 五个语义类别的向量图

助教历史课件第 28 页提到“每个 5 类各选 1 例”，本项目**暂按数据中的 5 个语义类别**执行；老师今年没有进一步确认这句话的类别范围。绘图案例与上表随机 10 题是**两套独立抽样**。对 5 类依老师列举顺序，使用另一独立 `random.Random(225040087)`，从每类有效题中各随机选择 1 题；没有按正确与否筛选。这 5 题也都预测错误。

| 类别 | 原始行 | A:B :: C:D（小写匹配） | 检索词 | cos(预测,检索) | cos(预测,标准) | 两线图 |
| --- | ---: | --- | --- | ---: | ---: | --- |
| capital-common-countries | 382 | ottawa:canada :: baghdad:iraq | intentions | 0.4705 | -0.0768 | [Search](figures/capital-common-countries_search.png) / [Ground truth](figures/capital-common-countries_ground_truth.png) |
| capital-world | 1627 | cairo:egypt :: kingston:jamaica | nalco | 0.4908 | 0.0572 | [Search](figures/capital-world_search.png) / [Ground truth](figures/capital-world_ground_truth.png) |
| currency | 5360 | hungary:forint :: nigeria:naira | describe | 0.5045 | 0.1371 | [Search](figures/currency_search.png) / [Ground truth](figures/currency_ground_truth.png) |
| city-in-state | 8179 | akron:ohio :: oakland:california | assemblies | 0.4956 | 0.0322 | [Search](figures/city-in-state_search.png) / [Ground truth](figures/city-in-state_ground_truth.png) |
| family | 8582 | he:she :: brothers:sisters | huron | 0.4951 | 0.0233 | [Search](figures/family_search.png) / [Ground truth](figures/family_ground_truth.png) |

默认生成 **10 张** 300 DPI PNG：每题一张 **Search comparison**（预测向量与实际检索词，助教课件第 27 页）和一张 **Ground truth comparison**（预测向量与标准答案，老师补充 PDF 第 1 页）。若某题检索正确，两种比较的第二条线相同，代码只保存一张，不重复出图。`--include-combined` 可选生成三线图，本次未生成；此模式不增加第四个评估实验。横轴显示真实的 **1–64** 维，纵轴是各维**未归一化的原始分量**。每题的预测、检索和标准向量全量保存在 [plot_data/](plot_data/)，绘图模式与文件对应见 [figure_manifest.json](figure_manifest.json)，选择状态见 [sampled_plot_cases.csv](sampled_plot_cases.csv)。5 图最终如何放入 5–7 页报告仍待报告制作时决定，不把本阶段的 10 张文件都误写成报告必放图数。

从表中可直接看到，五例的预测向量都更接近实际检索词，而非标准答案；这是 Top-1 检索失败的数值证据。折线形状供逐维观察，但判题依据仍是**余弦检索与词项完全匹配**，不是目测线条重合程度。

## 初步分析素材与边界

**已观察到的关系：** 总体只有 **36/8,591** 题答对，句法组 **32/5,500** 高于语义组 **4/3,091**，但两组都很低。确有正确案例，例如原始第 8398 行 `brother:sister :: he:she` → `she`、第 12058 行 `big:biggest :: large:largest` → `largest`、第 14286 行 `Australia:Australian :: Germany:German` → `german`。因此不能仅凭低总体准确率说模型没有学到任何关系。随机 10 题均错也不能替代全量准确率。

**语料证据与合理解释：** 原始 Reuters 训练入口处理 **54,716** 个句子、**1,720,917** 个句子 token。按照源码的小写规则实测，随机错误例中的 `beijing` 出现 **2** 次、`rome` **6** 次、检索词 `strackbein` **1** 次；`japan` **1,890** 次、`yen` **902** 次、`brazil` **546** 次、`real` **343** 次；绘图例的 `sisters` 仅 **2** 次。所涉词频见 [term_frequencies.json](term_frequencies.json)。低频词可提供的训练上下文较少，Reuters 新闻/财经领域也可能使地名、国别或货币的表示偏向报道语境；这些都是**可能的解释**，本次评估没有做因果检验。低词表覆盖直接限制了可评估范围，例如 `family` 只有 20/506 题有效，这是可核验的事实。

**与前两项评估的关系：** [KNN](../knn/knn_summary.md) 中有 `politics → iringa`、`happy → hdpe` 等难以按词义解释的近邻；[SimLex](../simlex/simlex_summary.md) 的 Spearman ρ≈0.0567，显示人工相似度排序与模型排序的一致性很弱。本次大量类比预测错误在定性上与这些观察相符。KNN 平均余弦、SimLex 排序相关系数和类比 Top-1 准确率的定义和分母不同，**不能直接比较数值**，也不能据此证明它们有同一个成因。

## 独立验收与待续问题

[validation.json](validation.json) 全部检查通过：正式向量 SHA；19,544 道题与 14 标题的原序和类别；小写匹配、OOV 明细和空分数字段；A/B/C 排除、D 保留；全量与 14 类及两组计数和加权准确率；两套随机选择重放；图用向量、模式、PNG 格式、尺寸及 300 DPI。独立验证从原始 `.vec` 文本直接用 NumPy 计算 12 道随机有效题的预测向量和全词表 Top-1，预测词全部一致，余弦最大绝对差约 **1.21×10^-8**。绘图分量与原始文本直接解析的最大差约 **3.26×10^-7**，源于原始加载器先转换为 float32；采用覆盖该舍入量的严格容差后通过，绘图数据仍与正式评估所用向量一致。5 类的两线图已目视检查；三线模式在临时目录单独渲染验证。运行前记录的 **71** 个正式训练、KNN、SimLex 与老师原始材料文件哈希均未改变，见 [input_baseline_sha256.json](input_baseline_sha256.json)。

老师要求的三个评估实验现均已有可运行代码、原始结果和独立验收记录。若后续把三套脚本统一成 Evaluation Pipeline，需统一向量解析精度与哈希检查、OOV/大小写口径、跨模型抽样在词表覆盖变化时的对应方式、确定性并列处理，以及报告对“5 类”绘图要求的最终解释；当前阶段没有为此重构或增加实验。
