# 唯一指标台账（METRICS LEDGER）

> **更新日期**：2026-11-26（**阶段 1 因果数据封版 + M0 强基线已完成，Gate 1 通过 ✅**）  
> **规则**：本文件是全仓实验数字与口径的**唯一登记处**。任何论文、PPT、结题报告中引用的数字，必须可追溯到本台账中带 `Git Commit + 数据版本 + 分母口径` 的条目；标记为 `[已作废]` 的历史数字禁止再混入新主表。

---

## 1. 四套历史口径冲突对照与作废声明

本项目在 2026 年 7 月至 11 月经历了四次数据与实验口径演进，不同汇报材料之间曾出现数字打架。现正式划清边界：

| 批次 | 状态 | 来源 / Commit | 数据规模与切分 | 关键特征与标签 | 代表指标（仅作溯源） | 使用边界 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **V0 旧 S2 底座** | `[已作废]` | `artifacts/models/metrics_mortality_12h.json`（2026-08-05）· dump `20260802` | 94,458 stays / 472,290 行 · 按 `stay_id` 70/10/20（测试 18,891 stays / 94,455 行） | 19 特征（**体征全空**）· `dod` 阳性率 2.34% · `scale_pos_weight` | ROC `0.779` · PR-AUC `0.139` · Brier `0.040`；旧 H4 NB `-0.053→-0.035`；旧 H6 SUFH Brier `0.022` | **禁止再作主结果**（体征缺失、旧 `dca.py` 符号反了、H6 仅补校准） |
| **V1 旧 S2 + v2 标签** | `[已作废 / 仅历史审计]` | `main@177f2cc`（2026-11-11）· `docs/STATUS.md` / `scripts/lare_mimic_run.py` | 同 472,290 行 · `stay_id` 切分 · 5 次按行重抽 | 同 19 特征（**体征全空**）· `deathtime` 1.19%（5,638 阳）vs `dod` 2.34%（11,039 阳，dod-only 5,401 / 48.9%） | 基线 PR-AUC `0.092` · Brier `0.151`；LARE K=0.35 yield `1.51%` vs `3.17%`；Jaccard `0.2429`（K=0.20）/ `0.2405`（K=0.35）；LAR robust `0.0708` | **仅保留标签审计事实**（dod-only 占比 48.9%）；模型与 LARE 须在 V3 重跑 |
| **V2a 中期受控粗化独立验证** | `[历史参考 · 未入仓]` | 2026-11 中期报告 §3.8 / 附录 B（仓外脚本 `lare_controlled_validation.py` 未独立提交，阶段 2/3 将直接在 V3 底座上用仓内 `time_coarsening.py` + `policy_set.py` 升级复现） | 93,673 stays · 按 `subject_id` 60/20/20（测试 12,980 人 / 18,515 stays）· 单时点 `h=1` | 6 项入科前/首小时变量 · 同源 `deathtime` 日级粗化（阳性 `213 → 397`） | 10% 预算、代价 `4:1:0.2` 下 Jaccard `1.00`（两套均复核 1,851 例、0 升级）；漏报权重 32 时 Jaccard 降至 `0.081`、代价 `0.2456 → 0.2821` | 仅作中期历史对照；V3 将在多自由度动态队列空间升级复现 |
| **V2b 补体征 8 模型对照（B0–B7）** | `[已入仓历史对照 · 非严格因果]` | `main@92fdb67`（2026-11-24，`experiments/` 归档，对应 11-18 修订版 PPT） | 测试集 94,645 行（**13,073 位病人**，70/10/20 患者级切分，`h∈{0,1,2,4,6}`）· 阳性 1,154 行（1.22%） | 补齐 **3,542 万条体征** · 无 `scale_pos_weight` · 8 模型（B0–B7）；**审计发现含出院结算 ICD `hx_*`（虚抬 AP 约 +0.0425）、化验未滤 `storetime`、缺在院存活过滤与华氏体温 `223761`** | B4 旧 19 特征 AP=`0.1253` · B3 逻辑回归 AP=`0.2445` · **B5 全体征时序 AP=`0.3232`（Brier `0.00974`）** · B6 等渗校准 ECE=`0.0022` · **B7 五种子集成 AP=`0.3335`（Brier `0.00964`）** · 50 条/千时点敏感度 `39.2% → 69.2%`；双口径 LARE Jaccard `0.514` | **仅作历史对照**，不作为 V3 结题主结果；已在阶段 1 全面替换为严格因果 `dataset_v3_causal` |

---

## 2. 仓库代码同步清单（截至 `v2026.11-midterm-sync` = `177f2cc`）

### 2.1 已合入本仓 `main` 的 11 月模块（单元测试 90 passed）
- 受控时间粗化纯函数：`domain/labels/time_coarsening.py` + `tests/test_time_coarsening.py`
- LARE 评估协议：`domain/models/lare.py` + `tests/test_lare.py`
- LAR-Policy 与 Hoeffding 上界：`domain/models/lar_policy.py` + `tests/test_lar_policy.py`
- $\varepsilon$-最优策略集与共识/争议摘要：`domain/models/policy_set.py` + `tests/test_policy_set.py`
- 选择性复核与 PAC 安全网基线：`domain/models/selective_review.py`、`domain/models/pac_safety_net.py`
- MIMIC 运行器与导入工具：`scripts/lare_mimic_run.py`、`scripts/import_mimic_31.py`

### 2.2 阶段 0/1 新增与同步清单（2026-11-24 – 2026-11-26）
1. **已合入的历史对照归档**（`92fdb67`）：`experiments/` 目录下 B0–B7 完整取数、特征、训练、LARE、消融与绘图脚本及结果表（已登记为 V2b 非严格因果历史对照）。
2. **阶段 1 正式落地模块**（无 DB 实盘单测 `114 passed`，含全量 111 万行因果红线校验）：
   - V3 无 DB 严格因果流式管道：`domain/etl/v3_causal_pipeline.py` + `scripts/build_v3_causal_dataset.py`
   - 化验 `storetime` 专项审计报告：[docs/STORETIME_AUDIT.md](STORETIME_AUDIT.md) + `artifacts/v3/storetime_audit.json`
   - 患者级 60/20/20 切分与校准/Bootstrap 库：`domain/models/split.py`（`split_frame_by_subject`）、`domain/models/calibration.py`
   - V3 M0 强基线训练评估脚本：`scripts/train_m0_baseline_v3.py`
   - V3 因果红线自动化测试：`tests/test_causal_data_v3.py` + `tests/test_features_leak.py`

---

## 3. V3 正式封版指标登记表（阶段 1 底座与 M0 已封版 ✅）

> **封版数据底座 `dataset_v3_causal`（2026-11-26 冻结）**：
> - **严格因果红线**：零出院结算 ICD（`hx_*`/`elix_*`/`diagnoses_icd` 永久禁用）· 化验强制 `storetime IS NOT NULL AND storetime <= t AND charttime <= t`（详见 [STORETIME_AUDIT.md](STORETIME_AUDIT.md)，ICU 窗口内 `storetime` 缺失率 `0.00%`，P50/P90/P99 延迟 `51/101/253 min`）· 每时点强制在院存活过滤（`t < outtime & t < deathtime`）· 补齐华氏体温 `223761` 与 15.0% 急诊无 `hadm_id` 入科前化验 · 缺失值统一保留 `NaN`（禁止填 0）· 无 `scale_pos_weight`。
> - **时间网格与切分**：等距逐小时 $\mathcal{H} = \{1, 2, \dots, 12\}$；精确结局仅用 `admissions.deathtime` 未来 12h 死亡（不回退 `dod`）；按 `subject_id` 分层 60/20/20（`seed=42`）。
> - **样本规模**：全量 **`1,110,304` 行** / **`94,261` stays** / **`65,323` subjects** / **`1,958` 例独立死亡事件** / **`382` 维纯因果特征**。
>   - `train`：`39,194` 人 / `56,436` stays / `665,024` 行 / `7,286` 阳行（`1.096%`）/ `1,174` 独立死亡事件（`2.080%`）
>   - `dev`：`13,064` 人 / `18,752` stays / `220,685` 行 / `2,335` 阳行（`1.058%`）/ `391` 独立死亡事件（`2.085%`）
>   - `test`：`13,065` 人 / `19,073` stays / `224,595` 行 / `2,431` 阳行（`1.082%`）/ `393` 独立死亡事件（`2.061%`）
> - **校验指纹（SHA256）**：`features.parquet` = `6609d00c8848e8af2fa64841ea2560b1411d762b7fdaa6200d06a697ab00dba9` · `split_manifest_subject_v3.json` = `347b17323e88d3813982eb30fc5f5a0f91fba3cf2e3fed649ea99ebb4a6f2ad6`。
> - **统计推断口径**：全部置信区间采用 **1,000 次按 `subject_id` 整组 Bootstrap 95% CI**。

### 3.1 预测骨干与目标函数消融（M0 → M1a → M1b → M2a）

| 模型版本 | 数据版本 / SHA256 | 校准方式 | Test PR-AUC (95% CI) | Test AUROC (95% CI) | Test Brier | Test ECE(15) | 产物路径 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **M0 单模型（seed=42）** | `dataset_v3_causal` (`6609d00c8848`) | 无（Raw） | `0.4044 [0.3521, 0.4591]` | `0.9609 [0.9524, 0.9687]` | `0.008080` | `0.002230` | `artifacts/v3/m0/metrics_m0_v3.json` |
| **M0 单模型（seed=42）** | `dataset_v3_causal` (`6609d00c8848`) | Platt（dev） | `0.4044 [0.3521, 0.4591]` | `0.9609 [0.9524, 0.9687]` | `0.008045` | `0.001577` | `artifacts/v3/m0/metrics_m0_v3.json` |
| **M0 五种子集成（42–46）** | `dataset_v3_causal` (`6609d00c8848`) | 无（Raw） | **`0.4298 [0.3801, 0.4842]`** | **`0.9626 [0.9547, 0.9696]`** | `0.007848` | `0.001748` | `artifacts/v3/m0/metrics_m0_v3.json` |
| **M0 五种子集成（42–46）** | `dataset_v3_causal` (`6609d00c8848`) | **Platt（dev，推荐）** | **`0.4298 [0.3801, 0.4842]`** | **`0.9626 [0.9547, 0.9696]`** | **`0.007816`** | **`0.000881`** | `artifacts/v3/m0/metrics_m0_v3.json` |
| **M0 五种子集成（42–46）** | `dataset_v3_causal` (`6609d00c8848`) | Isotonic（dev） | `0.4118 [0.3631, 0.4660]` | `0.9623 [0.9543, 0.9694]` | **`0.007800`** | **`0.000505`** | `artifacts/v3/m0/metrics_m0_v3.json` |
| **M1a**（事件权重归一） | `dataset_v3_causal` (`6609d00c8848`) | Platt / Isotonic | — | — | — | — | `artifacts/v3/m1a/` |
| **M1b**（提前量加权归一） | `dataset_v3_causal` (`6609d00c8848`) | Platt / Isotonic | — | — | — | — | `artifacts/v3/m1b/` |
| **M2a**（事件级 LSE+BCE `fobj`） | `dataset_v3_causal` (`6609d00c8848`) | Platt / Isotonic | — | — | — | — | `artifacts/v3/m2a/` |

> **与历史 V2b（B5/B7）同窗口切片对照（测试集 `h ∈ {1, 2, 4, 6}`，`75,790` 行 / `878` 阳性，阳性率 `1.16%`）**：
> - `M0 单模型（seed=42）`：AUPRC `0.3425` · AUROC `0.9501` · Brier `0.009165` · `sens@50 = 74.1%`；
> - `M0 五种子集成`：AUPRC **`0.3743`** · AUROC **`0.9526`** · Brier **`0.008828`** · `sens@50 = 74.5%`；
> - 全量 1..12h 下 `M0 五种子 + Platt` 在 50 条/千时点预算下的逐行敏感度达 **`79.6%`**（PPV `17.2%`，Row-NNR `5.81`），校准斜率 `1.028`（Raw）/ 15 分箱可靠性曲线贴合对角线，且 Top-30 增益特征全部为标准危重症生理与化验指标（`news2`、`l_lactate_last`、`l_ph_last`、`v_gcs_motor_last`、`v_spo2_last`、`vaso_rate_max`、`l_lactate_delta`、`uo_24h` 等）。

### 3.2 动态复核队列事件级主对比（固定实际提醒预算 $B \in \{20, 50, 100\}$ / 千 stay-hour）

| 组合（模型 × 策略） | 预算档位 $B$ | 实际报警负荷 | 独立死亡首次覆盖率 $\mathrm{Cov}_{\mathrm{event}}$ (95% CI) | 首次提前时长中位数 (IQR) | Event-NNR | 重复提醒率 | 漏报事件数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0 × D0`（静态直选） | 50 | — | — | — | — | — | — |
| `M0 × D1`（静默排重） | 50 | — | — | — | — | — | — |
| `M0 × D2`（静默+跃升再报） | 50 | — | — | — | — | — | — |
| `M2a × D2`（目标改写+动态队列） | 50 | — | — | — | — | — | — |

### 3.3 LARE 同源粗化与 $\varepsilon$-近优归因主表（基于 D2 / D2-Dual 策略空间）

| 粗化粒度 $\Delta_g$ | 标签翻转率 | 精确测试覆盖差 $\Delta\mathrm{Cov}$ (95% CI) | 住院级 Jaccard | 同标签近优离散度 $D_{\mathrm{within}}(\varepsilon)$ | 跨标签置换度 $D_{\mathrm{cross}}(\varepsilon, g)$ | 共识/争议复核占比 | 同率随机对照 $\Delta\mathrm{Cov}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1h` | — | — | — | — | — | — | — |
| `6h` | — | — | — | — | — | — | — |
| `12h` | — | — | — | — | — | — | — |
| `24h (day)` | — | — | — | — | — | — | — |
