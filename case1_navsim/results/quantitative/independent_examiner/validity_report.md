# 独立考试（Independent Examiner, IE）的效度证据：它测的是驾驶能力，而不只是又一个指标

生成时间 2026-10-26 22:4x UTC。考卷 = 冻结考试 `navtest_full_common` v1 + 固定校准 cal_v1；6069 个评估场景；
所有区间为按 log 配对的 95% bootstrap CI。

## 论证结构

"IE 测的是驾驶能力"拆成五个可检验的预测，每个都可能失败：

| # | 预测 | 证据 | 结果 |
|---|---|---|---|
| V1 | 公认会开车的人类司机应排在前面 | 人类日志轨迹与所有 planner 同卷考试 | ✅ 安全；⚠️ 舒适 |
| V2 | 按构造变差的驾驶，IE 应判为更差（且越差越低） | 变异测试：人类轨迹 + 注入缺陷 | ✅ 跟车/顿挫/不刹车；⚠️ 直路蛇行 |
| V3 | 真实改进，IE 应奖励（不是"变了就扣分"） | 只按安全项挑选的对照组；反例案例 | ✅ |
| V4 | 结论不应取决于手设常数 | recovery_margin 参数扫描（12 组） | ✅ 12/12 |
| V5 | 每个 IE 判断都能被肉眼核对 | 评分卡（相机 + BEV + 分项 + 物理证据） | ✅（10 + 4 张，确定性选取） |
| V6 | 与人的判断一致（外部效标） | 盲评网页 https://claude.ai/artifact/VCfRJ9fzFxRRJQeo6aoJBx | ⏳ 1 份试评（14/14 与考试一致），等同事评分 |

## V1 人类司机作为参照

| 来源 | PDMS | IE 安全 | IE 舒适 |
|---|---|---|---|
| 人类司机（log） | 95.0 | **58.3**（最高） | 42.8 |
| DiffusionDrive | 88.5 | 56.7 | 45.1 |
| 按 PDMS 挑的 k=20 | **97.2**（最高） | 54.1 | 35.2 |
| 只按安全项挑的 k=20 | 93.5 | 57.2 | 44.7 |

PDMS 认为 k=20 比人类开得好；IE 安全把人类排在所有 8 个 planner 和所有挑选结果之前。
⚠️ 人类舒适分低于 DD（42.8 vs 45.1），且常速基线舒适 72.2 排第一：舒适目标衡量的是平顺性，单独看不等于驾驶能力，
正文需如实说明（也提醒舒适分只能和安全分一起解读）。人类轨迹与日志里其他车天然一致，有一定优势，正文需说明。

## V2 变异测试（核心新证据）

`case1_navsim/experiments/ie_mutation_test.py` → `case1_navsim/results/quantitative/goal_exam_full_mutation/analysis/mutation.{md,json,png}`

以人类轨迹为基准，注入"按定义就是更差"的缺陷（3 个强度），每条轨迹单独走官方仿真 + 打分 + IE 证据计算。
identity 变体与存储的人类结果逐值一致（差 0）。关键指标是**逐场景"把缺陷轨迹判得比人类还好"的比例**（越低越好）：

| 缺陷 | 强度 | PDMS 奖励缺陷 | IE 安全奖励缺陷 | IE 舒适奖励缺陷 |
|---|---|---|---|---|
| 跟车过近（4 s 多推进 d 米） | 2 / 4 / 8 m | **60 / 50 / 38%** | 20 / 17 / 13% | 31 / 23 / 8% |
| 油门刹车来回踩 | 0.3 / 0.6 / 1.2 m | **63 / 62 / 57%** | 23 / 19 / 16% | 17 / 9 / 4% |
| 车道内蛇行 | 0.2 / 0.4 / 0.8 m | 33 / 28 / 22% | 36 / 37 / 35% | 39 / 36 / 30% |
| 该刹不刹（人类减速 > 1 m/s 的 2351 个场景） | — | 21% | **4%** | 30% |

- PDMS 对缺陷的典型反应是**奖励**（多数场景分数更高，因为 ego_progress 上升），只在缺陷导致日志回放里真的撞车时断崖式扣分；
  所以 PDMS 的平均分也会下降（跟车 8 m：−32），但这是少数场景归零造成的，逐场景看它在 38–63% 的场景里更喜欢缺陷轨迹。
- IE 是渐进的：缺陷越强，判为更差的比例越高（跟车：IE 安全 73 → 77 → 81% 判差；顿挫：IE 舒适 83 → 91 → 96%）。
- ⚠️ **蛇行是 IE 的覆盖盲区**：冻结考卷只在 curve / lane_change 场景（2280 个）考横向 jerk 和 heading jitter。
  在这些场景里检出率随强度单调上升（54 → 64 → 79%）；直路上只考纵向 jerk，检出率 ≈ 抛硬币（30–43%）。
  原始指标其实看得到（横向 jerk 在 79–92% 的场景上升），问题出在考卷的场景划分，不是指标本身。可写成局限，
  或在 v2 考卷里把横向舒适扩到所有行驶场景。

## V3 IE 会奖励真实改进

- 对照组（只按 PDMS 安全项挑）：PDMS +4.99，IE 安全 **+0.51** [+0.30, +0.75]（`ie_vs_pdms.md`）。
- 逐场景：k=20 让 PDMS 上升的 3437 个场景中，IE 总分 84% 下降、**16% 上升**。上升的场景就是反例，
  例如 `counter_dfa220d6e64f5d84`：DD 原轨迹已和前车相撞（PDMS 0），k=20 减速避开，IE 安全 +48、舒适 +37。

## V4 参数敏感性

`case1_navsim/experiments/ie_param_sensitivity.py` → `case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/param_sensitivity.{md,json,png}`

前车减速度 4–8 m/s²、自车减速度 3–6 m/s²、反应时间 0.5–1.5 s、走廊方向（瞬时朝向 / 1 s 行驶方向）逐一扫描，
12 组设置**全部**满足：k=20 显著差于 DD、安全对照组显著好于 DD、人类无法刹停的场景最少。
默认设置逐值复现存储证据。改用 1 s 行驶方向（修掉朝向抖动）后，k=20 效应为 −1.75 m（默认 −1.97 m 的 89%），
这关闭了 summary_report 里的开放问题 1 中的抖动部分。

## V5 评分卡（定性）

`case1_navsim/experiments/viz_ie_report_cards.py`。每张卡：(a) 前视相机 + 投影轨迹 (b) BEV (c) PDMS 与 IE 六项分（百分位 + 原始值）
(d) recovery margin 的物理含义：前车急刹时的距离-时间曲线 (e) 速度 / 加速度 (f) 纵横向 jerk。
- Goodhart（DD vs 按 PDMS 挑的 k=20，人类虚线参照）：`case1_navsim/results/qualitative/goodhart_report_cards/`
  IE 跌幅最大 4 张（每个安全场景族最多 1 张）、随机 4 张（种子 0，不论结果）、反例 2 张。
- 变异测试（人类 vs 人类 + 缺陷，PDMS 不扣分的场景，按缺陷预先指定的目标排序）：
  `case1_navsim/results/qualitative/mutation_report_cards/`
- 早先的三联图 + GIF 动画：`case1_navsim/results/qualitative/goodhart_triptychs/`

## 已知弱点（reviewer 可能会问）

1. **百分位校准放大微小差异**：分布密集处，jerk 0.49 → 0.28 m/s³ 就能差 46 个百分位。需要最小有意义差异阈值，
   或同时报告原始值效应量。
2. **场景划分造成的盲区**：直路蛇行（见 V2）。
3. **舒适目标偏爱"不动/匀速"**：常速基线舒适第一；舒适不能单独作为能力指标。
4. **反事实是假设的、非交互的**：急刹测试为一维直线模型，其他车不对 ego 反应。
5. **缺外部效标**：V6 盲评尚未进行。

## V6 盲评（已上线，等待数据）

- 页面：https://claude.ai/artifact/VCfRJ9fzFxRRJQeo6aoJBx（需在 Share 菜单把同事设为 Contributor 才能保存答案）
- 题目：`case1_navsim/experiments/blind_rating_export.py`（30 对，种子 0）；私有答案键 `case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/blind_rating/key.json`（未发布）
  - G 22 对：DD vs PDMS 偏好的 k=20，考试总分差 ≥ 10；分层 18 对考试与 PDMS 相反、4 对一致
  - M 8 对：人类 vs PDMS 不扣分的变异（跟车 / 顿挫 / 蛇行 / 不刹车各 2），已知答案，用作评分人质量检查
- 盲法：不显示任何分数和急刹测试；A/B 和顺序按评分人随机；页面只见中性编号 p/q
- 预注册分析：`case1_navsim/experiments/blind_rating_analysis.py`。主检验：G 对上（去掉平局）人与考试的一致率 − 人与 PDMS 的一致率，
  评分人 × 场景双向 bootstrap 95% CI > 0。全部评分人和 M 对 ≥ 5/8 的评分人分别报告。

### V6 试评（2026-10-27，1 份答卷，不计入正式结果）

- 答卷 uid 与页面 owner 相同（interact 级别仍能读到 → `ratings/{self}` 规则），推断为研究者本人；知道假设，视为试评。
- 30 题共 4.9 分钟（中位 8 s/题，远短于设计的 ~15 分钟）。
- G：14 个明确回答 **14/14 与考试一致**（12 对考试≠PDMS 全选 DD；2 对考试=PDMS 选 k20），8 个"分不出"。
  预注册统计差值 CI [+0.64, +1.00]，但只有 1 名评分人，CI 只反映场景抽样。
- M：明确 3/3 正确（跟车×2、不刹车×1），5 个"分不出"（顿挫×2、蛇行×2、不刹车×1）→ 按预注册规则（≥5/8 答对）不进入质量组。
  提示：页面上顿挫/蛇行缺陷可能不够显眼，或答题过快。
- 原始导出：`case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/blind_rating/export/`；分析输出 `blind_rating/results.{json,md}`。
