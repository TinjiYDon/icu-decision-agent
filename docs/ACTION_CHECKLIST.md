# icu-decision-agent 全流程计划行动清单（2026.11 – 2027.04）

> **配套规范**：[OPTIMIZATION_SPEC.md](OPTIMIZATION_SPEC.md) · **唯一指标台账**：[METRICS_LEDGER.md](METRICS_LEDGER.md) · **阶段门禁**：[STAGE.md](STAGE.md)  
> **团队边界**：3 人（A=数据/ETL、B=模型/算法、C=应用/UI/集成）、周期 5 个月、剩余经费 206 元、严格遵守 [001-layer-boundaries.md](adr/001-layer-boundaries.md)（不耦合床位调度）。

---

## 阶段 0：仓库治理、文档清淤与代码合仓（第 1 周 · 2026.11 下旬）

- [x] **0.1a 同步远端 `origin/main` 并验证 11 月模块**
  - 已将本地 `main` 快进至 `177f2cc`（标签 `v2026.11-midterm-sync`），拉齐 `domain/labels/time_coarsening.py`、`domain/models/lare.py`、`lar_policy.py`、`policy_set.py`、`selective_review.py`、`pac_safety_net.py`、`scripts/lare_mimic_run.py` 等 10 个 11 月 PR；核心无 DB 单元测试 `90 passed`。
- [x] **0.1b 合入仍滞留仓外的 11 月最新脚本（已完成）**（负责人：A / B）
  - 已于 `92fdb67`（2026-11-24）完整合入 `experiments/`（含 B0–B7 8 模型全量体征管道与结果表，已登记为 V2b 非严格因果历史对照）；原 `lare_controlled_validation.py` 未独立提交，由阶段 2/3 直接在 V3 底座上基于仓内 `time_coarsening.py` + `policy_set.py` 升级复现。
  - 已取消暂存根目录两份重复草稿文件，并正式确定 V3 多时点网格为等距逐小时 `1..12h`。
- [x] **0.2 清理与归档淘汰文档**
  - 已通过 `git mv` 将 25 份过时文档（10 月 9 日旧 H4/H5/H6 CUGEW 文档及 7–9 月进度/计划文档）无损归档至 `docs/archive/`（归档区现共 30 份，保留 `preflight.yaml` 与代码注释引用的必需文档）。
  - 已落地新 SSOT 文档：`docs/OPTIMIZATION_SPEC.md`、`docs/ACTION_CHECKLIST.md`、`docs/METRICS_LEDGER.md`，并更新 `AGENTS.md`、`README.md`、`docs/README.md`、`docs/STAGE.md`、`docs/MASTER_NARRATIVE.md`。
- [x] **0.3 统一旧报告与 PPT 口径冲突**
  - 已在 `docs/METRICS_LEDGER.md` 登记 V0/V1/V2a/V2b 四套历史口径边界，正式作废旧 S2/H4/H5/H6 数字，预留 V3 封版指标槽位。

> **Gate 0 验收**：✅ **已通过**（`92fdb67` 合仓 + 文档归档 + 网格拍板 `1..12h` 全部落地）。

---

## 阶段 1：数据底座修复与封版（2026-11-26 已完成 ✅）

- [x] **1.1 `labevents.storetime` 专项审计与因果过滤改造**（负责人：A）
  - 已完成全库 `158,374,764` 行流式扫描与 ICU 窗口 `5,565,144` 行实证审计，产出 [docs/STORETIME_AUDIT.md](STORETIME_AUDIT.md) 与 `artifacts/v3/storetime_audit.json`：ICU 窗口内有效数值化验 `storetime IS NULL` 为 `0.00%`，延迟分位数 P50=`51m` / P90=`101m` / P99=`253m`（`38.40% > 60m`），同步验证 `strict_storetime` 与 `coalesce_storetime` 覆盖一致，并找回 `833,983` 条（`14.99%`）急诊无 `hadm_id` 入科前化验。
  - 已同步改造 `data_access/mimic_repo.py`、`domain/models/temporal/lab_temporal.py`、`train_grud.py` 及新版无 DB 管道 `domain/etl/v3_causal_pipeline.py` 强制执行 `storetime <= t`。
- [x] **1.2 修复已定位的源码数据坑（旧仓 + 新 V3 管道）**（负责人：A）
  - 已修复 `domain/features/build.py` 预入科化验锁死 Bug 并新增在院存活过滤 `is_eligible_at_hour`；
  - 已修复 `data_access/mimic_repo.py` `fetch_gcs_total` / `fetch_sofa_components` 全缺测 GCS 归零 Bug，并永久禁用 `fetch_elixhauser` / `fetch_genetic_flags`（调用即抛 `RuntimeError`）；
  - 已修复 `domain/models/lgbm.py` 推理零填充并移除 `scale_pos_weight`；
  - 已在 `domain/etl/v3_causal_pipeline.py` 彻底剔除本次住院 `diagnoses_icd`（`hx_*`）、补齐华氏体温 `223761`（找回 `561,947` 行，体温住院覆盖达 `97.1%`）、消除 `_right` 重名列、新增 3 分项完整 GCS 与窗口 `delta`/`miss_*`/`hsince` 特征。
- [x] **1.3 统一患者级切分（`subject_id`）与精确结局标签**（负责人：A + B）
  - 已更新 `migrations/001_layer1_schemas.sql` 显式保留 `subject_id`、`intime`、`outtime`、`deathtime`；
  - 已在 `domain/models/split.py` 新增 `split_frame_by_subject`（60/20/20 分层，`seed=42`），导出 `artifacts/v3/split_manifest_subject_v3.json`；
  - 主结局固定为仅使用 `admissions.deathtime` 的半开窗 `[t, t+12h)` 死亡（不回退 `dod`），并在 `cohort_audit.parquet` 中保留原始 `deathtime` 供阶段 3 受控粗化。
- [x] **1.4 编写红线测试并封版（含 V3 强基线 M0）**（负责人：A + B）
  - 已新增 `tests/test_causal_data_v3.py` 并扩展 `tests/test_features_leak.py`，全量无 DB + 实盘 111 万行零泄漏红线测试 **`114 passed`**；
  - 已封版 `artifacts/v3/dataset_v3_causal/`（`1,110,304` 行 / `94,261` stays / `65,323` subjects / `1,958` 独立死亡事件 / `382` 特征，SHA256 `6609d00c8848`）及 `data_manifest_v3.json`；
  - 已通过 `scripts/train_m0_baseline_v3.py` 与 `domain/models/calibration.py` 完成 V3 强基线 M0（单种子 AUPRC `0.4044`；5 种子集成 + Platt 校准 AUPRC **`0.4298 [0.3801, 0.4842]`**、AUROC **`0.9626`**、Brier **`0.007816`**、ECE **`0.000881`**，1,000 次患者级 Bootstrap）并正式登记至 [docs/METRICS_LEDGER.md](METRICS_LEDGER.md)。

> **Gate 1 验收**：✅ **已通过**（全部红线单测全绿、SHA256 冻结、M0 强基线入台账）。

---

## 阶段 2：算法构建与模型修改（2026-11-30 已完成 ✅）

- [x] **2.1 预测模型修改与自定义目标构建（`domain/models/`，负责人：B）**
  - **M0 强基线**：已在阶段 1 完成 `scale_pos_weight` 移除、`np.nan` 缺失统一与 `domain/models/calibration.py`（Platt / Isotonic + Brier / ECE / 可靠性曲线 + 患者级 Bootstrap）。
  - **M1a / M1b 事件加权**：已在 `domain/models/event_objective.py` 实现 `compute_event_weights`（事件权重归一 $w_{s,h} = \bar{m}/m_s$ 及提前量偏好归一 $u_{s,h}=1+\kappa(\tau_{s,h}/\Delta)$），内置断言校验 $\sum_{y=1} w_{s,h}=N_+$ 与单事件权重和恒等于 $\bar{m}$。
  - **M2a 自定义 `fobj`**：已在 `domain/models/event_objective.py` 向量化实现 `EventSmoothMaxBCEObjective`（事件级 Smooth-Max + BCE 精确一阶梯度 $g_{s,h}$ 与严格正定凸 MM 海森 $h_{s,h} \ge 10^{-6}$）、早停 `make_event_loss_feval` 及显式注入 `init_score = logit(train_pos_rate)` 的 `fit_lgbm_event_model`。
  - **数学单测**：新建 `tests/test_event_objective.py`（18 passed），全部通过 9 组 $(\alpha,\tau)$ 有限差分梯度检验（误差 $<10^{-6}$）、$\alpha=0$/$m_s=1$ 精确退化检验（误差 $<10^{-12}$）、MM 凸上界校验、极端 logit `[-30, +30]` 数值稳定性及 LightGBM 4.6 单调收敛与原生 `binary` 精度对齐检验。
- [x] **2.2 状态依赖动态复核队列引擎（`domain/decision/`，负责人：B + C）**
  - 新建 `domain/decision/review_queue.py`：实现因果前向状态转移 $\mathbf{z}_{s,h}=(I_{s,h},\tau^{\mathrm{last}}_{s,h},p^{\mathrm{last}}_{s,h})$、边际效用 `marginal_utility`、四策略族 `D0 / D1 / D2 / D2-Dual`、`PreparedQueueData` 预索引仿真与 dev 预算标定器 `calibrate_threshold_for_budget`（对齐 $B \in \{20, 50, 100\}$ / 千 stay-hour，含饱和保护与局部微调）。
  - 新建 `domain/decision/event_metrics.py`：输出独立事件首次覆盖率、漏报事件数、提前时长（中位数/IQR/均值）、Event-NNR、重复报警率、复核/升级分离占用，以及按 `subject_id` 聚合的千次整组 Bootstrap 与配对差值检验；新建 `tests/test_review_queue.py`（18 passed，含 5 例迷你队列逐时点精确手算断言）。
- [x] **2.3 扩展现有 LARE 与 $\varepsilon$-近优模块至多自由度策略空间（负责人：A + B）**
  - 向后兼容扩展 `domain/labels/time_coarsening.py`：保留原有纯函数不变，新增向量化存活队列粗化 `coarsen_survival_labels`（支持 `overlap` / `conservative` 与 `datetime64` 自然日对齐）及同翻转率时间无关随机噪声生成器 `generate_matched_random_noise`。
  - 新建 `domain/decision/policy_stability.py`（保持旧 `domain/models/policy_set.py` 零改动）：支持 D2 / D2-Dual 多自由度策略网格枚举、`compute_dev_one_se_bandwidth`、住院级去重 Jaccard、共识/争议集划分、$D_{\mathrm{within}}(\varepsilon)$ vs $D_{\mathrm{cross}}(\varepsilon, g)$ 归因判定、LARE 实验 A/B 以及多自由度 min-max `select_lar_dynamic_policy`；新建 `tests/test_policy_stability.py`（7 passed）。
- [x] **2.4 Gate 2 端到端烟雾与全仓验收**
  - 新建并运行 `scripts/smoke_stage2_v3.py`，直接衔接阶段 1 封版 `dataset_v3_causal` 与 `preds_m0_v3_causal.parquet` 跑通三大支柱并落盘 `artifacts/v3/smoke_stage2_v3.json`；ADR-001 分层边界检查通过，全仓无 DB + 实盘红线单测 **`157 passed`**。

> **Gate 2 验收**：✅ **已通过**（M2a 梯度误差 $<10^{-6}$、43 项新增算法单测与 114 项历史单测共 `157 passed`、端到端烟雾验收通过）。

---

## 阶段 3：模型训练与全量对照实验（2026-11-30 已完成 ✅）

- [x] **3.1 目标函数与校准消融（`C0–C3` + `M0 / M1a / M1b / M2a`）**（负责人：B）
  - 已通过 `scripts/run_stage3_models_v3.py` 在严格因果底座 `dataset_v3_causal` 上补齐同源基线 `C0–C3`，并在 `dev` 上零泄漏搜索选出 `M1b*`（$\kappa^*=2.0$）与 `M2a*`（$\alpha^*=0.8,\tau^*=2.0$），完成全部 5 种子（`42–46`）集成与 `Raw / Platt / Isotonic` 对比（落盘 `artifacts/v3/stage3/models/` 与 `artifacts/v3/{m1a,m1b,m2a}/`）。
  - `M2a* + Platt` 取得最高测试集 PR-AUC **`0.4375 [0.3899, 0.4871]`** 与最优校准 ECE **`0.000487`**；`M1a + Platt` 取得 PR-AUC **`0.4368`** 与最优 Brier **`0.007753`**（纯 CPU 环境按规范不阻塞重跑神经时序附录）。
- [x] **3.2 模型 × 动态决策队列全交叉实验**（负责人：B + C）
  - 已通过 `scripts/run_stage3_queue_v3.py` 跑通 `{M0, M1a, M1b*, M2a*} × {D0, D1, D2, D2_fixed, D2-Dual} × B ∈ {20, 50, 100}` 共 60 格全矩阵、$B \in \{10..150\}$ 连续帕累托曲线与 $T_{\mathrm{sil}}\times\delta$ 热图（落盘 `artifacts/v3/stage3/queue/`）。
  - **止损门控与机制分解结论**：① 动态队列排重相对静态 `D0` 取得高度显著净增益（`M0` 下 $B=20$ `+9.67%, p=0.001`、提前时长 `+0.78h, p=0.038`；$B=50$ `+5.85%, p=0.004`）；② `M2a` 在无记忆 `D0` 下全部三档预算显著优于 `M0`（$B=50$ `+4.58%, p=0.001`），叠加自适应 `D2` 后因功能同向收敛（`M2a×D2` vs `M0×D2` 边际 `+1.53%, p=0.200`），联合系统 `M2a×D2 / D2-Dual` 在 $B=50$ 达 **`93.89%`**（369/393 例）、$B=100$ 达 **`97.20%`**（382/393 例），且 `D2-Dual` 跃升机制多捕获 35.7% 静默期内二次恶化升级事件。
- [x] **3.3 多粒度同源粗化（LARE）与 $\varepsilon$-近优归因实验**（负责人：A + B）
  - 已通过 `scripts/run_stage3_lare_v3.py` 在 `dev` 选定的主模型 `M2a` 上跑完 `exact / 1h / 6h / 12h / 24h`（重叠/保守）+ 10 种子随机对照 + 真实 `patients.dod` + 四组代价比（`4/8/16/32:1:0.2`）实验 A/B 与动态 LAR-Policy（落盘 `artifacts/v3/stage3/lare/`）。
  - 验证真实 `dod` 与同源 `24h` 粗化策略选择 100% 重合（零超集违例），在高漏报代价 `32:1:0.2` 下确认 $D_{\mathrm{cross}}(0.3614) > D_{\mathrm{within}}(0.0000)$ 归因显著（Jaccard `0.6386`），同时证实固定配额队列（$B=50$，Jaccard `0.8972`）与多自由度动态 LAR-Policy（最坏代价较单时点降低 `39.0%`）的双重鲁棒治理效果。

> **Gate 3 验收**：✅ **已通过**（全部主实验产物与 1,000x 患者级 CI 落盘、正式指标全部登记至 [METRICS_LEDGER.md](METRICS_LEDGER.md)、全仓单测 `159 passed`）。

---

## 阶段 4：严格结果验证与统计审计（第 11–13 周 · 2027.03 上中旬）

- [ ] **4.1 1,000 次患者级整组 Bootstrap 与配对检验**（负责人：B）
  - 编写 `scripts/audit_bootstrap_v3.py`，按 `subject_id` 整组重抽样 1,000 次计算所有主指标 95% CI 与配对差值显著性（严禁按行重抽）。
- [ ] **4.2 50 例人工时间戳溯源与零泄漏终审**（负责人：A）
  - 抽查 50 例高危及“D2 新增覆盖”病例核对原始 MIMIC 时间戳；交叉复核开发集参数选择未接触测试集。
- [ ] **4.3 亚组稳健性、典型案例与一键出图脚本**（负责人：B + C）
  - 按科室、年龄、高/低缺测亚组、早/后期时段分层验证；整理 10 例成功与 10 例失败/争议复核案例；编写 `scripts/render_paper_artifacts.py` 自动从 `artifacts/v3/` 生成全部论文图表并回填 `docs/METRICS_LEDGER.md`。

---

## 阶段 5：Streamlit 原型升级、软著材料与结题投稿（第 14–20 周 · 2027.03 下旬 – 2027.04）

- [ ] **5.1 推理底座迁移与 ADR-001 队列服务接入**（负责人：C + B）
  - 将 `application/predict_patient.py` 与 `domain/models/lgbm.py` 迁移至 V3 封版模型并彻底移除缺失填 `0`；新增 `application/review_queue_service.py`。
- [ ] **5.2 接通“带时间与来源的事实纠正 + VoI 演示”原型**（负责人：C）
  - 扩展 `domain/explain/hitl_audit.py` 与 `presentation/ui/explain.py`：支持字段级纠错（校验 `timestamp <= t` 防未来回填）→ 联动重算派生特征 → 展示纠正前后校准风险、队列优先级与 SHAP 变化 → 保存双快照 JSONL。
  - 新增动态复核队列 & LARE 共识/争议集可视化演示；严控剩余 206 元经费，不再对 LLM 解释链做大规模重跑。
- [ ] **5.3 软著申报、结题报告与会议投稿**（负责人：全员）
  - 整理软著说明书、源程序代码文档与截图并提交申请。
  - 定稿结题报告、答辩 PPT 与投稿论文；**逐条人工核验所有参考文献链接（含 2026 年 arXiv 预印本）**；封存 `README_REPRO.md` 与结题标签 `v2027.04-final-release`。

---

## 附录：六大里程碑硬性门控（Gate）

| 里程碑 | 预计时间 | 硬性通过条件 |
| :--- | :--- | :--- |
| **Gate 0 合仓清淤** | 2026.11 底 | 主干同步至 `177f2cc`（✅）；旧文档归档（✅）；台账建立（✅）；待补齐 B0–B7 与 `lare_controlled_validation.py` 合仓 |
| **Gate 1 底座封版** | 2026.12 中 | `storetime` + 在院存活 + `subject_id` 红线测试全绿；封版复现 B5/B7 并冻结 SHA256 |
| **Gate 2 算法单测** | 2027.01 上 | M2a 梯度有限差分误差 $<10^{-6}$；动态队列与多自由度 $\varepsilon$-近优单测全绿 |
| **Gate 3 主实验收敛** | 2027.02 底 | M0–M2a × D0–D2 × 多预算 + 多粒度 LARE/$\varepsilon$-近优全量产物落盘 |
| **Gate 4 统计终审** | 2027.03 中 | 1,000 次患者级 Bootstrap 完成；50 例人工溯源零泄漏；论文图表一键生成 |
| **Gate 5 结题交付** | 2027.04 底 | 新版 Streamlit 原型流畅演示；软著提交；结题报告与论文定稿 |
