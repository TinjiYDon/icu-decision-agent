# STAGE（icu-decision-agent 阶段门禁）

> 项目：icu-decision-agent｜当前阶段：**阶段 3（全量 5 种子模型训练与 M0–M2a × D0–D2 × 多粒度 LARE/$\varepsilon$-近优对照实验）已完成（Gate 3 ✅）→ 准备进入阶段 4（统计终审、50 例原始时间戳人工溯源、亚组分析与一键出图）**｜更新时间：2026-11-30  
> 规则：不跨阶段开工；旧阶段文档归档至 `docs/archive/`，保存不删；实验数字唯一登记于 [METRICS_LEDGER.md](METRICS_LEDGER.md)。

---

## 1. 中期后结题执行阶段（2026.11 – 2027.04 · 当前生效）

| 阶段 | 目标 | 核心规范与产出 | Exit 门禁条件 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **阶段 0 仓库治理与合仓** | 同步 `origin/main`、归档淘汰文档、统一口径台账、合入仓外 11 月脚本 | [OPTIMIZATION_SPEC.md](OPTIMIZATION_SPEC.md)、[ACTION_CHECKLIST.md](ACTION_CHECKLIST.md)、[METRICS_LEDGER.md](METRICS_LEDGER.md)、`docs/archive/`（30 份）、`experiments/`（`92fdb67`） | `main` 同步（✅）、B0–B7 合仓审计（✅）、旧文档归档（✅）、`1..12h` 网格拍板（✅） | ✅ |
| **阶段 1 因果数据封版** | 审计化验 `storetime`、修复预入科化验锁死/华氏体温/在院存活过滤/禁用出院 ICD、统一 `subject_id` 60/20/20 切分并封版 M0 基线 | [STORETIME_AUDIT.md](STORETIME_AUDIT.md)、`domain/etl/v3_causal_pipeline.py`、`domain/models/calibration.py`、`dataset_v3_causal`（SHA256 `6609d00c8848`）、`tests/test_causal_data_v3.py` | 114 项无 DB + 实盘 111 万行零泄漏红线单测全绿（✅）；M0 5 种子+Platt（AUPRC `0.4298` / Brier `0.007816` / ECE `0.000881`）入台账（✅） | ✅ |
| **阶段 2 算法构建与单测** | 构建动态复核队列（D0/D1/D2/D2-Dual）、LightGBM M0/M1/M2a 自定义 `fobj`、扩展多自由度 LARE/$\varepsilon$-近优 | `domain/models/event_objective.py`、`domain/decision/review_queue.py`、`domain/decision/event_metrics.py`、`domain/decision/policy_stability.py`、`domain/labels/time_coarsening.py` 扩展、`scripts/smoke_stage2_v3.py` | M2a 有限差分梯度误差 $<10^{-6}$、$\alpha=0$/$m_s=1$ 退化 $<10^{-12}$、MM 上界与 5 例迷你队列全绿（✅）；全仓 157 项无 DB 单测全绿 + 端到端烟雾通过（✅） | ✅ |
| **阶段 3 全量训练与对照** | 跑完 M0–M2a × D0–D2 × 多预算交叉消融，以及 1h/6h/12h/日级 LARE 与 $\varepsilon$-近优归因 | `scripts/run_stage3_{models,queue,lare}_v3.py`、`artifacts/v3/stage3/`、[METRICS_LEDGER.md](METRICS_LEDGER.md) §3.1–3.3 | 完整实验矩阵与 1,000x 患者级 CI 落盘（✅）；止损门控分解清晰（✅）；全仓 `159 passed`（✅） | ✅ |
| **阶段 4 统计验证与终审** | 1,000 次患者级 Bootstrap CI、50 例原始时间戳人工溯源、亚组检验与一键出图 | `scripts/audit_bootstrap_v3.py`、`scripts/render_paper_artifacts.py` | 零泄漏交叉复核通过；[METRICS_LEDGER.md](METRICS_LEDGER.md) 全表填齐 | ⏳ |
| **阶段 5 原型、软著与投稿** | 修复推理零填充并迁移 Streamlit 至 V3、接入事实纠正/VoI 与队列演示、软著与结题定稿 | 新版 Streamlit 原型、软著材料、结题报告与投稿论文 | 原型与实验同源一致；参考文献逐条核实；打 `v2027.04-final-release` 标签 | ⏳ |

---

## 2. 中期前历史阶段记录（S0–S4，2026-10-31 – 2026-11-11）

| 阶段 | 目标 | 关键证据 | 状态 |
| :--- | :--- | :--- | :---: |
| S0 问题定义 | 明确“标签语义决定复核评估” | `docs/BRIEF.md` | ✅ |
| S1 证据底座 | 标签审计（dod-only 5,401 / 48.9%） | `docs/LABEL_AUDIT.md` | ✅ |
| S2 方法原型 | LARE + LAR-Policy 合成跑通 | `domain/models/lare.py` / `lar_policy.py` | ✅ |
| S3 真实数据 | 旧 S2 MIMIC 两标签离线对照 | `scripts/lare_mimic_run.py`（已入台账 V1） | ✅ |
| S4 中期收口 | 受控粗化（D1）与 $\varepsilon$-策略集初版入库 | `time_coarsening.py`、`policy_set.py`（`177f2cc`） | ✅（合并转入阶段 0–5） |

---

## 3. 阶段变更日志

| 日期 | 变更 | 依据 |
| :--- | :--- | :--- |
| 2026-11-03 | S3 → S4 | F1 确认 + MIMIC LARE 跑通 |
| 2026-11-11 | S4 口径修订 | 补齐 `time_coarsening.py`（#33）与 `policy_set.py` |
| 2026-11-21 | 转入中期后阶段 0–5 | 同步 `origin/main@177f2cc`，整合 11-18 B0–B7 进展与导师三项核心意见（动态队列决策 + LightGBM M0→M1→M2a + 多自由度 LARE/$\varepsilon$-近优），归档 25 份淘汰旧文档 |
| 2026-11-26 | **阶段 0 收尾 + 阶段 1 通过（Gate 1 ✅）** | 完成 `storetime` 1.58 亿行审计（[STORETIME_AUDIT.md](STORETIME_AUDIT.md)）、修复全部 6 处源码与数据泄漏坑、无 DB 封版 `dataset_v3_causal`（111 万行 / 382 特征 / SHA256 `6609d00c8848`）、114 项单测全绿、M0 基线（5 种子+Platt AUPRC `0.4298` / Brier `0.007816` / ECE `0.000881`）正式入台账 |
| 2026-11-30 | **阶段 2 通过（Gate 2 ✅）** | 落地 `domain/models/event_objective.py`（M1a/M1b 权重 + M2a LSE+BCE `fobj`/`feval`）、`domain/decision/review_queue.py` & `event_metrics.py`（状态转移 $z$ + D0/D1/D2/D2-Dual + dev 标定器 + 患者级整组 Bootstrap）、`domain/labels/time_coarsening.py` 存活粗化扩展与 `domain/decision/policy_stability.py`（多自由度 $\varepsilon$-近优、$D_{\mathrm{cross}}$ vs $D_{\mathrm{within}}$ 与动态 LAR-Policy）；新增 43 项数学/功能单测（全仓 `157 passed`）、ADR-001 分层检查通过、`scripts/smoke_stage2_v3.py` 在封版 V3 底座端到端烟雾跑通 |
| 2026-11-30 | **阶段 3 通过（Gate 3 ✅）** | 完成同源基线 `C0–C3` 与 `M0/M1a/M1b*/M2a*` 5 种子集成 + 校准对比（`M2a*+Platt` AUPRC `0.4375` / ECE `0.000487`）、4×5×3 全交叉动态复核队列实验（`B=50` 首次覆盖率 `87.28% → 93.89%`）、以及 `1h/6h/12h/24h` + 10 种子随机噪声 + 真实 `dod` + 4 组代价比 LARE 归因与多自由度 LAR-Policy 对照，正式回填 [METRICS_LEDGER.md](METRICS_LEDGER.md) |
