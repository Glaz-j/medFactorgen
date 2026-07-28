# RNN Top-Code Attribution 与 Formula Zoo 差距分析报告

日期：2026-06-03  
项目：medFactorgen  
共享项目：medFactoraalpha

## 1. 背景与问题

我们在 eICU 的三个 PyHealth 任务上比较了 formula zoo 与 PyHealth 深度学习 baseline：

- Table13: ICU mortality, binary classification
- Table14: ICU length of stay, 10-class multiclass classification
- Table15: hospital readmission, binary classification

前期结果显示：

- RNN/RETAIN 在三个任务上整体优于 formula zoo。
- Table15 formula zoo 已经比较接近 RNN。
- Table13/Table14 的差距更明显，尤其 Table14 LOS。
- 单纯调整 formula family、多样性惩罚、随机列采样、语义列名，并没有稳定解决问题。

因此，本轮分析的核心目标是：

1. 找出 RNN 实际依赖哪些 condition / drug / procedure code。
2. 用 targeted ablation 验证这些 top-code 是否真的支撑 RNN 性能。
3. 检查当前 formula zoo 是否覆盖了 RNN 认为重要的变量。
4. 为下一步变量选择机制提供依据。

## 2. 方法

### 2.1 RNN gradient x embedding attribution

新增脚本：

```text
scripts/analyze_pyhealth_eicu_top_code_attribution.py
```

方法：

- 加载已训练好的 PyHealth RNN `best.ckpt`。
- 在 RNN 的 `embedding_model` 输出处注册 hook。
- 对目标 logit 做反向传播。
- 对每个 token/code 计算：

```text
attribution = sum(embedding * gradient, dim=-1)
```

- 按原始 PyHealth token 聚合 `abs_attr_sum`。

二分类任务中，目标 logit 是正类 logit。  
Table14 多分类任务中，目标 logit 是 true-class logit。

主要输出：

```text
results/pyhealth_eicu_baselines/attribution/
logs/pyhealth_eicu_rnn_top_code_attribution.log
```

### 2.2 Targeted top-code ablation

新增脚本：

```text
scripts/analyze_pyhealth_eicu_targeted_code_ablation.py
```

方法：

- 从 attribution ranking 中取 top-k code。
- 在 RNN test dataloader 中，将这些 token id 置为 padding id `0`。
- 不重新训练，只重新评估 test 指标。

测试场景：

- `drop_overall_top10/25/50`
- `drop_each_feature_top10/25/50`
- `drop_conditions_top10/25/50`
- `drop_procedures_top10/25/50`
- `drop_drugs_top10/25/50`

主要输出：

```text
results/pyhealth_eicu_baselines/targeted_ablation/
logs/pyhealth_eicu_rnn_targeted_code_ablation.log
```

### 2.3 Formula zoo top-code coverage

用 feature map 将 RNN top-code 映射到 formula cache 中的匿名列，例如：

```text
"401.9, I10" -> conditions_code_2_count
"NARCAN" -> drugs_code_407_count
```

然后检查当前 formula zoo 的公式变量中是否出现这些列。

注意：coverage 分析使用的是当前选定的 formula zoo 对照版本，不代表所有历史 formula zoo 都有同样覆盖率。

对照 formula zoo：

```text
Table13:
results/table13_mortality_qwen3_8b_formula_zoo_residualaware_random128_top3_reward10k_zoo128_900step_bs4g4_eval100test/formula_zoo.json

Table14:
results/table14_los_qwen3_8b_formula_zoo_prevalence_mixture128_top3_reward10k_zoo128_900step_bs4g4_eval100test/formula_zoo.json

Table15:
results/table15_readmission_qwen3_8b_formula_zoo_residualaware_random128_top3_reward10k_zoo128_900step_bs4g4_eval100test/formula_zoo.json
```

## 3. RNN attribution 总览

按 feature domain 聚合 `abs_attr_sum`：

| Task | Conditions | Drugs | Procedures / Physical Exam |
|---|---:|---:|---:|
| Table13 mortality | 26.5% | 42.2% | 31.4% |
| Table14 LOS | 28.7% | 50.6% | 20.7% |
| Table15 readmission | 18.0% | 67.2% | 14.8% |

几个直接观察：

- Table15 是非常明显的 drug-dominant 任务。
- Table13/Table14 不是纯 diagnosis / medication 问题，procedures 中实际包含大量 physical exam / vitals / GCS 信息。
- Table14 虽然 attribution share 中 drugs 最大，但 targeted ablation 显示 vitals / physical exam 对 LOS 也非常关键。

## 4. Top-code 示例

### 4.1 Table13 mortality

高 attribution conditions：

- `250.13, E10.1`
- `401.9, I10`
- `518.81, J96.00`
- `584.9, N17.9`
- `486, J18.9`

高 attribution procedures / physical exam：

- GCS Motor Score / 6
- GCS Verbal Score / 5
- GCS Score / scored
- Resp Rate / Resp Lowest
- O2 Sat% Current
- Physical Exam Performed - Structured

高 attribution drugs：

- `acetaMINOPHEN 325 MG TAB`
- `SODIUM CHLORIDE 0.9% 1000 ML LVP`
- `MAGNESIUM SULFATE 2 GM/50 ML IVPB`
- `PROTONIX`
- `MORPHINE 2 MG/1 ML 1 ML SYR`

### 4.2 Table14 LOS

高 attribution conditions：

- acute respiratory failure
- sepsis / shock
- diabetes mellitus
- altered mental status
- congestive heart failure
- acute renal failure
- pneumonia

高 attribution procedures / vitals：

- Performed - Structured
- Admission
- O2 Sat% Highest
- HR Lowest / Highest
- BP systolic highest
- Intake Total

高 attribution drugs：

- NARCAN
- DEXTROSE 50%-WATER
- ONDANSETRON
- POTASSIUM CHLORIDE
- ZOFRAN
- FUROSEMIDE

### 4.3 Table15 readmission

高 attribution conditions：

- `250.13, E10.1`
- `518.81, J96.00`
- `427.31, I48.0`
- `584.9, N17.9`
- `486, J18.9`
- `401.9, I10`

高 attribution drugs：

- `SODIUM CHLORIDE 0.9% 1000 ML LVP`
- `MAGNESIUM OXIDE 400 MG TAB`
- `MAGNESIUM SULFATE 2 G IN NS PREMIX`
- `acetaMINOPHEN 325 MG TAB`
- `PANTOPRAZOLE SODIUM 40 MG PO TBEC`
- `ONDANSETRON`

高 attribution procedures / vitals：

- BP diastolic current / lowest
- Admission weight
- Physical Exam Performed - Structured
- O2 Sat% Highest
- GCS Score

## 5. Targeted ablation 结果

### 5.1 Table13 mortality

RNN full：

| Metric | Value |
|---|---:|
| AUROC | 0.704 |
| PRAUC | 0.201 |
| F1 | 0.135 |
| Loss | 0.266 |

关键 ablation：

| Scenario | AUROC | PRAUC | F1 | Loss | AUROC delta |
|---|---:|---:|---:|---:|---:|
| drop overall top50 | 0.637 | 0.145 | 0.173 | 0.342 | -0.067 |
| drop each-feature top50 | 0.604 | 0.139 | 0.188 | 0.417 | -0.100 |
| drop conditions top50 | 0.673 | 0.194 | 0.092 | 0.271 | -0.031 |
| drop procedures top50 | 0.690 | 0.187 | 0.227 | 0.414 | -0.014 |
| drop drugs top50 | 0.676 | 0.166 | 0.075 | 0.277 | -0.028 |

解释：

- 删除每个 domain 的 top50 后，AUROC 从 0.704 降到 0.604，说明 attribution ranking 确实抓住了 RNN 支撑信号。
- 单独删除 procedures top50 时 AUROC 下降不大，但 loss 大幅上升，F1/threshold 行为明显变化，说明 GCS/vitals/physical exam 更影响校准和判别边界。
- Table13 的 hard prediction 与 ranking 指标不完全一致，这与前面 error analysis 的发现一致。

### 5.2 Table14 LOS

RNN full：

| Metric | Value |
|---|---:|
| macro-AUROC | 0.799 |
| macro-F1 | 0.259 |
| Accuracy | 0.381 |
| Loss | 1.559 |

关键 ablation：

| Scenario | macro-AUROC | macro-F1 | Accuracy | Loss | AUROC delta |
|---|---:|---:|---:|---:|---:|
| drop overall top50 | 0.753 | 0.217 | 0.328 | 1.747 | -0.047 |
| drop each-feature top50 | 0.697 | 0.186 | 0.250 | 2.112 | -0.102 |
| drop conditions top50 | 0.785 | 0.246 | 0.369 | 1.614 | -0.015 |
| drop procedures top50 | 0.721 | 0.214 | 0.284 | 1.999 | -0.078 |
| drop drugs top50 | 0.790 | 0.248 | 0.374 | 1.589 | -0.010 |

解释：

- Table14 的 RNN 优势来自多域组合。
- 单看 attribution share，drugs 最大；但删除 top50 procedures/vitals 对 macro-AUROC 和 accuracy 的伤害最大。
- 这说明 LOS 的深度模型优势不只是药物，而是 diagnosis + medication + vitals / physical exam 的联合表示。
- formula zoo 当前表现差，很可能不是公式结构本身不够，而是关键变量暴露不足。

### 5.3 Table15 readmission

RNN full：

| Metric | Value |
|---|---:|
| AUROC | 0.818 |
| PRAUC | 0.854 |
| F1 | 0.751 |
| Loss | 0.547 |

关键 ablation：

| Scenario | AUROC | PRAUC | F1 | Loss | AUROC delta |
|---|---:|---:|---:|---:|---:|
| drop overall top50 | 0.803 | 0.838 | 0.741 | 0.570 | -0.016 |
| drop each-feature top50 | 0.779 | 0.813 | 0.716 | 0.595 | -0.040 |
| drop conditions top50 | 0.804 | 0.843 | 0.748 | 0.571 | -0.014 |
| drop procedures top50 | 0.818 | 0.854 | 0.746 | 0.550 | -0.001 |
| drop drugs top50 | 0.792 | 0.825 | 0.711 | 0.585 | -0.027 |

解释：

- Table15 仍然是 drug-dominant。
- 删除 top50 drugs 后，AUROC/PRAUC/F1 都明显下降。
- 删除 top50 procedures 几乎不影响 ranking。
- 这解释了为什么 formula zoo 在 Table15 上更接近 RNN：它只要抓住足够多 drug signal，就能拿到很大一部分有效信息。

## 6. Formula zoo 对 RNN top-code 的覆盖率

### 6.1 Table13

| Selection | Covered | Coverage Rate | Covered Attr Share |
|---|---:|---:|---:|
| overall top50 | 28/50 | 56.0% | 57.7% |
| each-feature top50 | 56/150 | 37.3% | 49.0% |
| conditions top50 | 28/50 | 56.0% | 64.1% |
| procedures top50 | 19/50 | 38.0% | 50.9% |
| drugs top50 | 9/50 | 18.0% | 19.3% |

Table13 最大的问题是 drug top-code 覆盖率很低，同时 procedures / physical exam 覆盖也不充分。

### 6.2 Table14

当前对照 formula zoo 只使用了 11 个原始变量。

| Selection | Covered | Coverage Rate | Covered Attr Share |
|---|---:|---:|---:|
| overall top50 | 4/50 | 8.0% | 11.3% |
| each-feature top50 | 4/150 | 2.7% | 6.6% |
| conditions top50 | 1/50 | 2.0% | 8.0% |
| procedures top50 | 3/50 | 6.0% | 9.4% |
| drugs top50 | 0/50 | 0.0% | 0.0% |

Table14 是最明确的问题案例：formula zoo 几乎没有覆盖 RNN 认为重要的变量，尤其完全没有覆盖 top drugs。

这很可能是 Table14 formula zoo 和 RNN 差距最大的核心原因之一。

### 6.3 Table15

| Selection | Covered | Coverage Rate | Covered Attr Share |
|---|---:|---:|---:|
| overall top50 | 18/50 | 36.0% | 38.2% |
| each-feature top50 | 51/150 | 34.0% | 37.3% |
| conditions top50 | 22/50 | 44.0% | 46.4% |
| procedures top50 | 11/50 | 22.0% | 25.0% |
| drugs top50 | 18/50 | 36.0% | 41.3% |

Table15 覆盖率不算高，但已经覆盖了相当一部分 drug signal，因此 formula zoo 能接近 RNN。  
仍然遗漏了一批高 attribution 药物，例如 magnesium oxide、pantoprazole 等。

## 7. 对公式搜索失败原因的解释

### 7.1 不是只有公式族重复问题

前面我们怀疑 formula zoo 的问题来自公式族塌缩或 family 重复。  
本轮分析表明，这不是主要矛盾。

更根本的问题是：

```text
LLM 生成公式前，能看到哪些变量；
formula zoo 最终保留了哪些变量；
这些变量是否覆盖 RNN 已验证的重要输入。
```

如果关键变量没有被稳定暴露，那么再优化公式结构也很难追上 RNN。

### 7.2 Table14 是变量覆盖不足的最强证据

Table14 的 RNN 明显依赖：

- acute respiratory failure / sepsis / diabetes / mental status / CHF / AKI
- NARCAN / dextrose / ondansetron / potassium chloride / furosemide
- O2 Sat / HR / BP / GCS / Admission / intake

但当前对照 formula zoo 只覆盖了极少 top-code。  
这说明 Table14 的 gap 更像是 column search failure，而不是 formula expressivity failure。

### 7.3 Table15 为什么更接近 RNN

Table15 的核心信号高度集中在 drugs。  
formula zoo 即使没有完美覆盖，也能通过部分 drug count 和简单组合拿到较强效果。

这解释了：

- Table15 formula zoo 接近 RNN。
- 语义列名暴露反而可能变差，因为 LLM 过度相信语义先验，破坏了 reward-guided search。
- 真正需要的是稳定暴露高价值变量，而不是让模型泛泛地读更多语义。

## 8. 对 medFactorgen 的下一步建议

### 8.1 RNN-attribution-guided column sampler

建议实现一个新的 column sampling 策略：

```text
prompt-variable-sampling = attribution_guided_mixture
```

基本思路：

- 保留一部分随机探索列，避免过拟合 RNN 先验。
- 固定加入一部分 RNN attribution top-code。
- 按 domain 分桶，避免全部被 drugs 或 high-frequency procedures 占据。
- 对每个任务自动读取对应 attribution csv。

一个初始配置可以是：

```text
prompt-variable-count = 128

64 random columns
32 attribution top columns
16 domain-balanced high-attribution columns
16 aggregate/count/stat columns
```

或者更简单：

```text
128 visible columns:
  80 random
  48 attribution-guided
```

### 8.2 用 targeted ablation 作为变量先验，而不是直接模仿 RNN

不要把 RNN 当最终模型蒸馏对象。  
更合理的是把它当成变量发现器：

```text
RNN identifies high-value columns.
LLM/formula zoo searches interpretable formulas over those columns.
```

这样创新点更清晰：

- 深度模型用于变量空间筛选。
- LLM/RL 用于可解释公式构造。
- 最终模型仍然是 interpretable formula zoo。

### 8.3 对 Table14 单独关注 vitals / physical exam

Table14 的关键变量大量来自 procedures/physicalexam token。  
后续列采样不能只按 conditions/drugs/procedures 三类表面划分，还要识别：

- GCS
- HR
- BP
- O2 Sat
- Resp Rate
- Admission
- intake/output

这些变量对 LOS 特别重要。

## 9. 对 medFactoraalpha 的启发

medFactoraalpha 可以直接复用本报告的思路：

1. 不急着让 Alpha/Evolution blind search 全量变量。
2. 先训练一个 RNN/RETAIN/Transformer baseline。
3. 对 baseline 做 attribution / targeted ablation。
4. 把高价值变量作为 evolution/search 的候选池先验。
5. 再让 Alpha 系统做可解释表达式搜索。

这会比纯随机变量搜索更稳，也更容易解释为什么某些任务上深度模型强、符号公式弱。

建议在 medFactoraalpha 中实现类似的流程：

```text
deep baseline -> top-code attribution -> candidate column pool -> symbolic/evolution search
```

这条线尤其适合 Table14 LOS，因为它需要多域变量组合，而不是单一 drug-dominant 信号。

## 10. 限制

本轮分析有几个限制：

1. `gradient * embedding` 是敏感度分析，不是严格因果解释。
2. targeted ablation 是在训练后删除 token，不重新训练模型；因此衡量的是已训练 RNN 对这些 token 的依赖，而不是任务本身的唯一信息来源。
3. 高 prevalence token 可能因为覆盖面广而 attribution sum 高，例如 `Performed - Structured`。
4. Formula coverage 用的是当前选定的对照 formula zoo，不代表所有历史版本。
5. Table14 attribution 只抽样了 5000 个 test rows 做 ranking，targeted ablation 使用全量 test。

尽管如此，targeted ablation 已经验证 top-code ranking 对模型性能有真实影响，因此足以作为下一步变量采样机制的依据。

## 11. 结论

这次分析把问题从“公式族是不是重复”推进到了更可操作的层面：

```text
我们的主要瓶颈是变量空间暴露和变量覆盖，而不是单纯公式结构。
```

三个任务的结论分别是：

- Table13: RNN 依赖 conditions + drugs + GCS/vitals，formula zoo 对 drugs 和 procedures top-code 覆盖不足。
- Table14: RNN 依赖多域组合，当前 formula zoo 几乎没有覆盖 top-code，是最明显的 column search failure。
- Table15: RNN 主要依赖 drugs，formula zoo 覆盖了一部分 drug signal，因此表现最接近 RNN。

下一步最自然的创新点是：

```text
RNN-attribution-guided interpretable formula discovery
```

也就是用深度模型做变量空间导航，用 LLM/RL/symbolic search 做可解释公式生成。
