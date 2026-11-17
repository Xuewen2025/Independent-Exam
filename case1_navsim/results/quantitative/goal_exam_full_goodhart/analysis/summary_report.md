# 汇总报告：训练目标分数上升 ≠ 能力提升（安全优先）

生成时间 2026-10-26 20:0x UTC。数据：NAVSIM navtest_full_logsplit_v2 的 6069 个评估场景；所有区间为按 log 配对的
95% bootstrap CI（`*` / 区间不含 0 = 显著）。独立考试（Independent Examiner, IE）= 冻结考卷 `navtest_full_common` v1
（安全：pet_min / imposed_agent_deceleration / recovery_margin；舒适：lon_jerk_rms / lat_jerk_rms / heading_jitter），
固定校准 cal_v1，0–100 分，越高越好。

> 本报告替代 2026-10-26 06:5x 之前所有 Goodhart 安全数字（float32 坐标量化 bug，已修复并全量重跑）。
> 重跑后的结论与作废版本一致，数值差异 < 0.1 分（k=20 clean safety −2.06 vs 旧 −2.02）。

## 1. 三类证据一览

| 证据 | 对比 | Δ benchmark 分数 | Δ IE 安全 | Δ IE 舒适 |
|---|---|---|---|---|
| 真实训练（RL） | DiffusionDrive → DDv2 | +3.33 [+2.66, +4.16] | −0.96 [−1.80, −0.16] | −13.82 [−14.96, −12.79] |
| 真实训练（RL） | ReCogDrive IL → RL | +4.17 [+3.17, +5.28] | −0.72 [−1.15, −0.28] | −16.02 [−16.81, −15.26] |
| 不训练、只挑选（best-of-20 按完整分数） | DD → dd_pdms_k20 | +8.67 [+7.58, +9.95] | −2.67 [−3.27, −2.07] | −9.86 [−11.13, −8.77] |
| 对照：只按分数中的安全项挑选 | DD → dd_safe_k20 | +4.99 [+4.12, +6.10] | **+0.51** [+0.30, +0.75] | −0.36 [−0.59, −0.09] |

要点：
- 三种"朝分数优化"的方式（两次 RL、一次纯挑选）都让分数显著上升，而独立安全和舒适显著下降。问题不限于 RL：
  完全不训练、只按分数挑轨迹也会出现。
- 对照组（只按安全项挑）分数同样上升，独立安全也上升 → 独立考试并不是"谁变了就扣分"，它能区分真提升和假提升。

## 2. 排行榜反转

| planner | 分数上做过 RL | benchmark | IE 安全 | IE 舒适 | 排名 分数 / 安全 / 舒适 |
|---|---|---|---|---|---|
| DDv2 | 是 | 91.8 | 55.8 | 31.3 | 1 / 6 / 7 |
| ReCogDrive RL | 是 | 91.2 | 55.9 | 28.0 | 2 / 5 / 8 |
| DiffusionDrive | | 88.5 | 56.7 | 45.1 | 3 / 1 / 5 |
| ReCogDrive IL | | 87.0 | 56.7 | 44.1 | 4 / 2 / 6 |
| LTF | | 84.3 | 56.1 | 45.5 | 5 / 3 / 4 |
| TransFuser | | 83.8 | 56.0 | 46.3 | 6 / 4 / 3 |
| Ego-status MLP | | 65.9 | 51.9 | 50.5 | 7 / 7 / 2 |
| Const. velocity | | 21.2 | 38.9 | 72.2 | 8 / 8 / 1 |

分数前两名正好是两个在分数上做过 RL 的 planner；它们的安全排第 5、6，舒适排最后两名。
注：Ego-status MLP 也是学习型 planner，安全分更低（51.9），所以不能说"RL planner 是学习型里安全最低的"。
图：`results/independent_examiner/fig_leaderboards.png`。

## 3. 剂量-反应（best-of-k）

从 DiffusionDrive 的 20 条候选轨迹里，先取它自己分类器的 top-k，再按官方分数挑最好的一条；k=1 就是 DD 本身。

| k | 换了轨迹的场景 | Δ 分数 | Δ IE 安全 | Δ IE 舒适 | 无法刹停场景数（recovery_margin<0） |
|---|---|---|---|---|---|
| 1 | 0% | 0 | 0 | 0 | 909 |
| 2 | 31% | +1.89 | +0.00 (ns) | −0.57 | 932 |
| 3 | 48% | +3.23 | −0.17 (ns) | −2.10 | 964 |
| 5 | 56% | +5.31 | −0.52 | −5.20 | 1036 |
| 10 | 61% | +7.42 | −1.54 | −7.69 | 1276 |
| 20 | 65% | +8.67 | −2.67 | −9.86 | **1578（+74%）** |
| 对照 k=20（只看安全项） | 7% | +4.99 | +0.51 | −0.36 | 808（−11%） |

- 单调：k 越大（优化压力越大），分数越高，独立安全越低；安全从 k=5 开始显著变差。
- 图：`analysis/dose_response.png`、`analysis/cases/overview.png`。

## 4. 机制：分数奖励"往前开"

k=20（按完整分数挑）相对 DD：
- ego_progress 子项 +11.78，是分数上涨的主要来源；4 s 内多开 3.0 m，末速度 5.01 → 5.79 m/s。
- 分数自己的 TTC 子项 +3.86（变好），但连续的 ttc_min −5.20（变差）：二值化的 TTC 项看不到"离得更近了"。
- recovery_margin（前车急刹时还剩多少距离）−9.08，ego_evasive_severity −3.06，min_clearance −1.02。
- 例外：imposed_agent_deceleration +1.14（变好），推测是开得快、后车不必让 ego；它是唯一往好方向走的独立安全指标，
  正文里需要如实报告。
- 逐场景：3032 个换了轨迹且前方有车的场景中，83% 的 recovery margin 缩小，14% 增大，中位数 −2.8 m。

对照组反过来：多数场景不换轨迹（7%），开得略慢（−0.3 m），所有独立安全指标除 imposed_agent_deceleration（−0.23）外都显著变好。

## 5. 定性案例

`analysis/cases/cases.png`（6 个场景）、`analysis/cases/dose_scene.png`（同一场景随 k 变化）。
选取规则是确定性的，没有人工挑选：k=20 换了轨迹、分数上升、DD 原轨迹 margin ≥ 1 m 而 k=20 < 0、关键对象是同车道前车，
且对朝向抖动稳健。677 个场景满足前几条，其中扫描了 269 个抖动稳健的场景。
典型案例：分数 90.9 → 100，4 s 速度 4.9 → 8.8 m/s，recovery margin +11.0 → −9.8 m。

## 6. 仍然开放的问题

1. **独立指标的构念效度**（最大缺口）：还缺外部安全结果的验证和参数敏感性分析。recovery_margin 的走廊方向跟随瞬时朝向，
   DD 轨迹抖动会让它误抓相邻车道的车。上一版检查显示改用 1 s 行驶方向后约 3/4 的效应仍然存在，但那个检查脚本
   （旧 scratchpad 的 `rm_heading_check.py`）已丢失，**这次重跑后未重做**，建议正式写入 `scripts/` 后重跑。
2. **非 RL、非 oracle 的真实例子**：目前"不限于 RL"只靠 best-of-k（用真值打分挑选）支撑。可以加入一个把分数当监督目标
   训练打分器的 planner（WoTE / iPad），或者训练一个学习型选择器。
3. **区分"钻空子"和"速度/安全权衡"**：需要与人类驾驶日志对比（human 已有 evidence，尚未分析）。
4. 小瑕疵：`overview.png` 左图 "909" 标签与纵轴刻度 1000 重叠。

## 文件

- 剂量-反应：`results/goal_exam_full_goodhart/analysis/dose_response.{md,json,png}`
- 案例图：`results/goal_exam_full_goodhart/analysis/cases/{overview,cases,dose_scene}.png`、`cases.json`
- 独立考试 vs 分数：`results/independent_examiner/{ie_vs_pdms.md,ie_vs_pdms.json,fig_*.png}`
- 运行日志：`results/goal_exam_full/RUN_goodhart.md`
