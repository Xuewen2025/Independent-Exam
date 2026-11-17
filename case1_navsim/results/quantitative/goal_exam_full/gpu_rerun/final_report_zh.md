# General Exam vs Goal Exam 最终分析报告（6 个规划器，GPU，冻结考试 v1）

日期：2026-10-25　|　对应英文版：`final_report.md`　|　运行记录：`../RUN_gpu_rerun.md`

## 0. 一句话结论

Goal exam 的**核心机制目标基本实现**：
- 去污染：考试指标与训练目标解耦，并经独立 probe 交叉验证。
- 揭示 PDMS 看不到的行为：comfort 排名与 PDMS 完全反转。
- 冗余控制、版本冻结、置信度：均已落地。

但 idea.tex 定义的**核心任务——"验证规划器声明的强项"——本次没有真正被检验**，因为 6 张 planner card 都是 `declared_goal: none`。另外，安全维度在头部规划器之间区分力不足，comfort 会奖励"不动就平稳"的退化行为。Stage III（weakness exam）未实现。

---

## 1. 实验设置

| 项目 | 设置 |
|---|---|
| General exam | NAVSIM v1.1 PDMS，navtest_full 共 12146 场景；下表用评估集 6069 场景（63 个 log），与 goal exam 完全同一批场景 |
| Goal exam | 冻结考试 `navtest_full_common` v1（sha256 `11e044dc…`），由 5 次 gpt-6-luna 组卷做逐 facet 多数投票得到 |
| 校准 | 冻结的 `navtest_full_logsplit_v2_cal_v1`（参考人群为 CPU 结果；按你的决定保留）。只在评估集上打分，校准集与评估集按 log 切分，无泄漏 |
| 设备 | 5 个学习型规划器全部在 GPU（A10G）上运行。TF / EgoMLP 于 10-23 重跑：EgoMLP 与 CPU 结果逐位一致；TF 的 PDMS 均值差 +0.0001，12146 个场景中仅 5 个翻转 |
| 置信区间 | 按 log 重采样的 bootstrap，1000 次，95% |

## 2. 主要结果

### 2.1 总表

| 规划器 | PDMS [CI] | Safety [CI] | Safety 5 次组卷范围 | Comfort [CI] | Comfort 5 次组卷范围 |
|---|---|---|---|---|---|
| constant_velocity (CV) | 0.212 [0.191, 0.232] | 38.9 [36.2, 41.6] | 38.7 – 44.9 | 72.2 [70.9, 73.5] | 72.2 – 73.3 |
| ego_status_mlp (EgoMLP) | 0.659 [0.622, 0.695] | 51.9 [49.2, 54.4] | 51.9 – 52.7 | 50.5 [48.8, 52.2] | 49.9 – 50.5 |
| transfuser (TF) | 0.838 [0.811, 0.861] | 56.0 [53.6, 58.2] | 54.6 – 56.1 | 46.3 [44.3, 48.2] | 46.3 – 47.0 |
| ltf (LTF) | 0.843 [0.819, 0.865] | 56.1 [53.8, 58.1] | 54.8 – 56.2 | 45.5 [43.3, 47.6] | 45.3 – 45.5 |
| diffusiondrive (DD) | 0.885 [0.870, 0.899] | 56.7 [54.5, 58.8] | 55.3 – 56.9 | 45.1 [42.9, 47.3] | 44.9 – 45.1 |
| diffusiondrive_v2 (DDv2) | 0.918 [0.905, 0.931] | 55.8 [53.7, 57.6] | 54.6 – 56.0 | 31.3 [29.7, 32.7] | 30.6 – 31.3 |

### 2.2 冻结的共同考试（多数投票）

| goal | facet | 指标 | 票数 |
|---|---|---|---|
| safety | risk_exposure | pet_min | **3/5** |
| safety | interaction_burden | imposed_agent_deceleration | 5/5 |
| safety | recoverability | recovery_margin | 5/5 |
| comfort | longitudinal_smoothness | lon_jerk_rms | 5/5 |
| comfort | lateral_smoothness | lat_jerk_rms | 5/5 |
| comfort | oscillation | heading_jitter | 5/5 |

### 2.3 考试置信度

| goal | C_facet | C_scenario | C_method | C_stability | **C** | 精度（CI 半宽） | 可区分 pair 率 |
|---|---|---|---|---|---|---|---|
| safety | 1.00 | 1.00 | 1.00 | 0.87 | **0.87** | ±2.0 – 2.7 | 0.80（12/15） |
| comfort | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | ±1.3 – 2.2 | 0.93（14/15） |

---

## 3. General exam 与 goal exam 的关系

### 3.1 规划器层面的排名一致性（Spearman，与 PDMS 对比）

| goal | 全部 6 个 | 5 个学习型 |
|---|---|---|
| safety | +0.66 | +0.40 |
| comfort | **−1.00** | **−1.00（完全反转）** |

### 3.2 逐场景独立性

5 个学习型规划器、评估集场景合并计算：

| 指标 | 是否在共同考试 | Spearman(PDMS, m) | 探针 R²：D_k | 独立性 I_k = 1 − D_k |
|---|---|---|---|---|
| pet_min | ✅ | +0.10 | 0.19 | 0.81 |
| imposed_agent_deceleration | ✅ | +0.06 | 0.03 | 0.97 |
| recovery_margin | ✅ | −0.07 | 0.11 | 0.89 |
| lon_jerk_rms | ✅ | +0.20 | 0.03 | 0.97 |
| lat_jerk_rms | ✅ | −0.07 | 0.02 | 0.98 |
| heading_jitter | ✅ | −0.06 | 0.02 | 0.98 |
| min_clearance | 专家固定卷 | −0.05 | 0.09 | 0.91 |
| **ttc_min** | ❌（对 DDv2 被剔除） | +0.03 | **0.41** | **0.59** |
| **perturbation_failure_rate** | ❌（对 DDv2 被剔除） | −0.41 | **0.70** | **0.30** |

探针的定义直接对应 idea.tex 中的 D_k = R²(f_k(O_train), m_k)：用 PDMS 的 5 个子分数（NC、DAC、TTC、EP、Comfort）及其二次交互项，线性回归预测该指标，5 折交叉验证。

**解读**
- **探针与 LLM 判断一致。** LLM 谱系分析（Stage 3）仅凭训练卡做语义判断，认定 ttc_min 和 perturbation_failure_rate 是 DDv2 奖励（PDMS）的确定性变换，因此剔除。独立的数据探针恰好也判定这两个是最不独立的指标（I = 0.59 / 0.30），其余指标全部 ≥ 0.81。两种完全不同的方法给出同一结论，这是本项目最有力的方法学证据之一。
- **共同考试与 PDMS 几乎正交。** 6 个共同考试指标与 PDMS 的逐场景 |ρ| ≤ 0.20，提供的是 PDMS 本身不包含的信息。

### 3.3 一致、分歧、冲突

**一致：safety 的粗粒度分层。** 两个考试给出相同的三层：CV < EgoMLP < {TF, LTF, DD, DDv2}。尾部指标同样分层：

| 规划器 | 落入参考人群最差 10% 的场景比例 |
|---|---|
| DD | 3.5% |
| TF / LTF / DDv2 | 4.2% / 4.4% / 4.6% |
| EgoMLP | 8.9% |
| CV | 23.5% |

**分歧：safety 的头部。**
- PDMS 把前 4 名拉开 0.08（DDv2 > DD > LTF ≈ TF），goal exam 上它们只差 0.9 分。
- 显著性分组为 DD > {LTF, TF, DDv2}。DDv2 的 PDMS 第一并没有转化为安全优势；其 PDMS 增益主要来自 EP（+0.052）和 DAC（+0.016），而不是碰撞相关的安全性。
- 5 次组卷的分数范围在头部互相重叠，而且头部顺序取决于 risk_exposure 用哪个指标。结论：头部之间不存在稳健的安全排序。

**冲突：comfort。**
- PDMS 的 comfort 子分饱和（所有规划器 ≥ 0.999），对舒适性没有分辨力。
- goal exam 的 comfort 排名与 PDMS 完全反转。
- DDv2 最差，为 31.3 分，比 DD 低约 14 分：

| 对比项 | DDv2 | DD |
|---|---|---|
| 规划器原始 waypoint 的纵向 jerk 中位数 | 0.755 | 0.307 |
| 跟踪误差 exec ADE | 0.77 m | 0.35 m |

- 原始 waypoint 的 jerk 已经是 2.5 倍，所以不是 LQR 控制器造成的：DDv2 自己就输出了更粗糙的速度曲线。
- 加 competence gate（NC=1、DAC=1、EP≥0.5）之后，在 5 个学习型规划器都通过的同一批 3836 个场景上，DDv2 仍为 31.5 分，排除了"场景选择偏差"的解释。
- 这符合"RL 直接优化 PDMS，代价转移到 PDMS 看不见的维度"的假说（相关性证据，非因果证明）。

---

## 4. 重点：goal exam 的目标是否实现？

逐条对照 idea.tex（Stage II Strength Examination）和 phase 2 设计目标。

| # | 目标（来源） | 结论 | 证据 |
|---|---|---|---|
| 1 | **独立验证，不复用训练目标**："Same capability ≠ same measurement"，避免 O_train → E_g（idea.tex §Independent Goal Verification） | ✅ **实现** | 对 DDv2，LLM 剔除了 ttc_min 和 perturbation_failure_rate，共同安全卷因此改用 pet_min。消融对比见下 ¹。独立探针确认被剔除的正是 I_k 最低的两个（§3.2） |
| 2 | **指标非冗余**：与训练目标的冗余 R(M', O_train) 低，选中指标之间的冗余 C(M') 低（idea.tex §Metric Non-Redundancy） | ✅ **实现（有一处例外）** | 与训练目标：共同卷指标 I_k ≥ 0.81。卷内冗余：safety 的 R_empirical 为 0.26，而专家固定卷 0.43、PDMS 对齐卷 0.62；语义硬冲突为 0 对。例外：comfort 中 heading_jitter 与 lat_jerk_rms 的 ρ = 0.86（语义关系为 shared_principle）。这是按"facet 覆盖 > 冗余"的优先级规则有意保留的 |
| 3 | **从标量排名走向行为画像**（idea.tex 总目标："move from scalar ranking toward behavioral profiling"） | ✅ **实现，是本项目最强的结果** | 每个规划器都有 goal 分、facet 分、证据矩阵、尾部风险、competence-gated comfort 和控制器贡献分解。最有价值的发现：comfort 与 PDMS 完全反转；DDv2 存在隐性舒适代价；"PDMS 越高越安全"在头部不成立 |
| 4 | **验证声明的强项**："Does the planner genuinely possess the capability that it claims?"（idea.tex Stage II 的核心问题） | ❌ **未被检验** | 6 张 planner card 都是 `declared_goal: none`，所以本次是"对所有 goal 做全面考试"，没有任何一个开发者声明被验证或证伪。只间接检验了隐含主张"高 PDMS = 更好的驾驶"：comfort 否定它，safety 头部不支持它。**这是与原始 idea 最大的差距** |
| 5 | **区分力** | ⚠️ **部分实现** | comfort 可区分 pair 率 0.93。safety 只有 0.80，与固定卷相同；去掉去污染的卷可达 0.93，说明部分区分力其实来自训练目标相关的指标。imposed_agent_deceleration 对所有学习型规划器都约 51 分，几乎没有区分力（agent 不会反应导致的上限） |
| 6 | **组卷稳定性 / 可复现** | ⚠️ **部分实现 → 已用机制补救** | comfort 5/5 完全一致；safety 的 risk_exposure 只有 3/5（pet_min 3、proximity 1、min_clearance 1）。谱系判断和硬冲突判断 100% 一致。补救：多数投票 + 冻结哈希版本（gap 4/5）。分数对组卷随机性的敏感度：头部 ≤ 1.6 分，CV 6 分 |
| 7 | **考试置信度有信息量** | ✅ **本次改善**（之前 ❌） | 之前 C 对所有情况都饱和为 1.00。加入 C_stability 后，safety 为 0.87、comfort 为 1.00，能如实反映 safety 卷的不稳定。精度和可区分率单独报告 |
| 8 | **跨时间可比**（新规划器加入后旧分数不变） | ✅ **机制已实现**，⚠️ 未实战 | 冻结考试的 sha256 在打分前校验，版本不可覆盖。后加入的规划器若污染了某个共同指标，只把该规划器的对应 facet 标为"不可比"并用同 facet 替补，其他规划器不受影响。已有单元测试，但尚未用真实的新规划器跑过 |
| 9 | **LLM 组卷优于专家固定卷** | ⚠️ **仅 safety** | safety：去污染更干净、冗余更低、spread 17.8（专家卷 13.4），可区分率相同。comfort：与专家卷几乎相同，LLM 没有额外价值 |
| 10 | **兼容现有 benchmark**（idea.tex：保留 PDMS 而不是替代） | ✅ **实现** | General exam 完整保留，并与 goal exam 在同一批场景上逐场景对齐 |

¹ 消融对比（safety）：

| 卷 | 直接重叠指标数 | 训练重叠均值 |
|---|---|---|
| 完整 composer | 0 | 0.27 |
| PDMS 对齐固定卷 | 1 | 0.52 |
| 去掉去污染的 LLM 卷 | 1 | 0.48 |

**总评**
- **机制层面**（去污染、非冗余、行为画像、版本化）：目标达成，而且有数据交叉验证。
- **科学问题层面**（"声明的强项是否真实"）：方法已经就绪，但还没有真正提出过一个声明去验证。
- **评估质量层面**：comfort 很好；safety 受限于"agent 不反应"和 risk_exposure 选择不稳定，头部区分力不足。

---

## 5. 消融（Stage 19，用冻结卷的共识判断统一评判）

| safety 卷 | 训练重叠 | 直接重叠 | R_semantic | R_empirical | facet 覆盖 | 场景覆盖 | 分数 spread | 可区分 pair |
|---|---|---|---|---|---|---|---|---|
| 专家固定卷 | 0.28 | 0 | 0.39 | 0.43 | 1.00 | 1.00 | 13.4 | 0.80 |
| PDMS 对齐固定卷 | 0.52 | 1 | 0.36 | 0.62 | 0.67 | 1.00 | 19.1 | 0.80 |
| 随机（均值 ± std） | 0.46 ± 0.14 | 0.8 | 0.35 | 0.44 | 0.65 | 1.00 | 19.2 | 0.85 |
| LLM 去掉去污染 | 0.48 | 1 | 0.21 | 0.16 | 1.00 | 1.00 | 15.7 | 0.93 |
| LLM 去掉覆盖约束 | 0.27 | 0 | 0.29 | 0.26 | 1.00 | 0.80 | 16.9 | 0.80 |
| **冻结完整 composer** | **0.27** | **0** | **0.29** | **0.26** | **1.00** | **1.00** | **17.8** | **0.80** |

comfort：所有方法得到的卷几乎一样（可区分率 1.00，spread 约 41），各约束在 comfort 上不起决定作用。

## 6. 与 10-22 分析相比的变化

| 变化 | 影响 |
|---|---|
| TF / EgoMLP 改为 GPU | PDMS 在噪声内不变；"CPU/GPU 混用"的 caveat 消除 |
| seed0 单次组卷 → 5 次多数投票 | 指标集合与 seed0 相同，部分场景族被投票调整（例如 pet_min 去掉了 dense_interaction）；分数变化 ≤ 0.7 分，结论不变 |
| 考试冻结并加哈希版本 | 解决了"不同组卷 run 的分数不可比"的问题 |
| 加入 C_stability | 置信度不再饱和 |

## 7. 局限与威胁

1. **Comfort 奖励退化行为。** CV 不转弯、匀速前进，comfort 排第一（72.2）。competence gate 也修不好这个问题（CV 在自己通过的场景上仍有 69.8），需要"机动需求"参考。
2. **Agent 不会反应。** imposed_agent_deceleration 和 recovery_margin 都是基于日志轨迹的反事实，区分力有上限。
3. **校准参考人群的 TF / EgoMLP 用的是 CPU 值**（cal_v1，按你的决定保留）。CPU 与 GPU 差异可忽略，影响极小。
4. **组卷模型是 gpt-6-luna**（总成本约 $0.2）。safety 的 risk_exposure 只有 3/5 票，是稳定性的主要短板，计划用更强的模型重做。
5. **gaps 4-6 的若干默认设置由 Claude 自定**，待你确认（见 `RUN_gpu_rerun.md`）：
   - 谱系平票时判为排除；
   - 语义关系平票时取更严重的关系；
   - 覆盖度取 5 次的平均；
   - 场景族按多数票取；
   - C_stability 取各 facet 票率的平均；
   - 后加入的规划器不组扩展卷。
6. **D_k 探针是线性 + 二次项的近似**。更强的非线性探针可能给出更高的 D_k；结论方向（被剔除的指标最不独立）不太可能改变。
7. **Stage III（weakness exam）未实现。**

## 8. 建议的下一步（按对"实现 goal exam 目标"的价值排序）

1. **补上目标 #4。** 给至少 2 个规划器写真实的 `declared_goal`。例如：DDv2 声明 safety/progress（其 RL 奖励），DD 声明 safety。然后检验声明是否成立。按现有数据，预计 DDv2 的 safety 声明在头部"不被支持"，正好构成论文里"声明 vs 验证"的案例。
2. **修复 comfort 的退化奖励问题**：加入机动需求参考，或按场景需求做条件归一化。
3. **提升 safety 的区分力**：引入可反应的 agent，或换一个区分力更强的 interaction_burden 指标；用更强的模型重新组卷，提高 risk_exposure 的投票一致性。
4. **在论文中采用 §3.2 的 probe 表格**，作为"LLM 去污染判断与数据驱动的独立性一致"的证据。
5. **实现 Stage III**，找出"PDMS 高但行为差"的场景；DDv2 的高 jerk 场景是现成的候选。
