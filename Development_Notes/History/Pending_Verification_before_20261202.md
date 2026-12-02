# Pending Verification — 本地与云端验收清单

## 当前权威状态（2026-11-28 · EXP001 v3 技术验收完成）

> 本节优先于下方全部历史状态、旧待办及候选验收门槛；历史内容原样保留。技术验收已完成，归档结项尚待独立备份及冻结核对。不得将本次 PASS 理解为模型质量达标、生产就绪或其他实验的训练授权。

- 正式验收源码：`0e099e4e1d26c76e081a9756b09f773dc997fbb9`，源码发布 ZIP SHA256 `ed7a6ebadf8e12d48164b0f186070569c7394f1ba083cbe08bce36a444c3528b`。后续纯文档提交不替代此正式运行身份。
- 原始验收包：`EXP001_Final_Acceptance_v3_20261128T091956_145633Z.tar.gz`，SHA256 `f32fdd42078a9bf8549fa76dd84e6230cbc3c63167bbab85dacd8186d6fbae28`；MacBook 下载校验 PASS，内部75/75文件校验、29/29阶段 PASS、12/12条件完整。完成时间 2026-11-28 09:48:09 UTC（UTC+8 17:48:09）。
- `EXP001_E_F_TECHNICAL_COMPLETE`；Phase E `E_AUTOMATED_EVALUATION_COMPLETE`；Phase F `F_GPU_SMOKE_AND_HTTP_MEASURED_ALL_REQUESTS_SUCCESS`。未重新训练，临时服务已停止。
- C08 历史训练源码身份 `UNRECOVERED`，仅 EXP001 已记录有限评估例外，不修改历史身份，不继承到 EXP002/003。E07 需要另一组正式实验；真实模型浏览器 DOM、生产长稳及 GPU kernel 同时性未验收。

### 当前结项执行清单（唯一有效）

- [x] EXP001 Base/SFT 正式训练（10705/18262 steps）、B09/C09.02 定量、C09/D06 自动联合验收。
- [x] 四模型身份/加载、E00 容量检查、E01–E06 正式评估，12项完整；F 单/双卡真实 smoke、HTTP/SSE 96/96 请求成功。
- [x] v3 MacBook D/E 74 + F 26 测试通过；正式发布及云端部署完成。
- [x] 最终证据归档下载与 SHA256 核验；正式 Final Report 已编制，操作者报告本地归档 SHA256 检查通过。
- [ ] 应用本次纯文档补丁，核对文件与 Git 状态并提交（不改变正式验收源码身份）。
- [ ] 生成最新项目完整快照及清单；将正式验收 v3 源码发布、报告、最终证据、参考 SFT/Tokenizer/Jinja 与新增必要恢复资产纳入独立备份；核对既有备份覆盖范围，不重复上传已验证内容。
- [ ] 完成新增独立备份回读与身份核验，记录恢复范围及回执，确认重要训练资产均有独立副本。
- [ ] 操作者确认 EXP001 正式冻结及结项；确认无运行任务、备份完成后才释放云实例。

EXP002/003 及 E07 为后续独立实验；不阻塞 EXP001 本次技术结项，不继承其授权。模型质量改善、Tokenizer 分语言诊断、推理 profiling、continuous batching 和生产部署是独立后续研究，不重跑 EXP001 作为默认步骤。

详见 [最终结项记录](../EXP001_Closeout.md)。

---

## 历史记录（以下保留原文，不作为当前执行清单）


## 当前执行状态（2026-11-28，143923 + D-Lite-V Universal 已入库）

- 输入基准 `LLM_From_Scratch_to_Chat_20261128_130013.zip`（SHA256 `c6022c2b5c78a189bd86e75e725dfbae829f98e37bd2e983ae3163c8361c8a0f`）。已直接应用 `D_Lite_V_Universal_All_In_One_130013.zip`（取代未应用的旧 D-Lite-V 补丁），并打包维护快照 `LLM_From_Scratch_to_Chat_20261128_143923.zip`（620 条目，13,078,515 bytes，CRC PASS；SHA256 `b92a76615659aed98cc83d8296b9aacaa7afc43ec1d9b57353a9fea00353786e`）。合并入库 Commit `6185b65`（`6185b650d1192079dc277d6a1e46e9273f5508de`）。Step00–07、训练配置、训练锁、历史原始验收证据不变。
- EXP001 Base 10705/10705、SFT 18262/18262 已完成；B09 共同3480篇 BPB 自研0.823391593 / 参考0.836429926；C09.02 NLL 1.9959423281987552 / PPL 7.359134481466114。已有定量结果不重跑，PPL与不同文本BPB不得直接跨实验比较。全面取消人工评分和 LLM-as-a-Judge，历史盲评仅归档，工程授权及备份治理保留。
- D-Lite-V Universal：共享100案例/120轮，固定自动评分器；共享标准任务、512 Token评分条件及共同引擎负载；三个独立 profile、registry；后续候选资产模板默认 pending。C09/D06 `--registry`、E01–E06 通用、E07跨实验报告，Serving `--registry` / 动态发现 model ID；不复制模型核心。Nanochat d6d86cb 原生 Adapter 为候选，真实参考版本、权重/Tokenizer/patch 兼容性尚待验证。未来正式 C08 专用准备流程、扩展长上下文/官方 CORE 等仍需实际资产与独立授权。
- 最新交付环境回归177项：160 passed、17 skipped、0 failures（15缺 tiktoken、1缺 lm_eval、1缺 transformers），13.94秒。13新增通用化测试实例。真实本地 HTTP FakeWorker 新模型ID及三档 benchmark 功能 PASS，JS syntax PASS；新版真实 Chromium 访问被容器策略拒绝，MacBook 必须复验，非性能结果。旧139/139及原浏览器证据与旧164项候选日志保持历史。
- 尚未执行正式模型 v2、真实题库冻结、真实依赖接口、正式参考权重/GPU、E03–E07 实测结果。Phase F C-Lite+ 已有实现，新增通用入口仍待 MacBook 与真实 CUDA 验收。夸克增量最终回读、C08训练源码身份/归档未确认，不得覆盖原云端目录。EXP002/003 不继承任何正式训练或部署授权。

### 唯一当前执行清单

- [x] EXP001 正式 Base/SFT 训练、B09 自动量化、C09.02 独立定量；历史 MacBook139/139及旧浏览器证据已归档。
- [x] 确认 D-Lite-V Universal，交付一次性候选代码及新版自动评分、通用配置、模型适配、E07报告、Serving 模型发现。
- [x] 本地已应用并入库 All-in-One（Commit `6185b65` / 打包 `143923`）；[ ] MacBook `--prepare-only` 100/120、Serving 环境177项联合回归（预计2外部库 skip、实际为准）、新版浏览器 smoke（FakeWorker exp003-sft）仍待复验。
- [ ] 独立 Evaluation 环境安装/`uv pip check`，Phase E+joint 专项（43收集，包含2外部库接口）；保存实际依赖freeze与报告。
- [ ] 云端夸克最终回验、恢复目录覆盖范围、真实历史 C08 source_digest 身份及独立归档；完成后同步维护源码。
- [ ] EXP001 E02 正式资产确认，C09/D06 v2 正式生成一次，E01实际数据冻结；E03标准选择题、E04复用本实验native结果、E05空闲GPU、E06自动报告。参考 Chat 精确 full_sft 104M 待确认，不用替代权重；缺证据为 PARTIAL，不设置人为质量分数阈值。
- [ ] 正式 F04 单卡/双卡、HTTP 并发及真实模型性能验收；EXP001 结项。未来 EXP002/003 独立训练/正式SFT准备、参考资产核定、通用入口验收、E07共同条件跨实验报告。

执行说明：`Evaluation/README.md`；通用化契约：`Development_Notes/Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md`。下方旧设计、状态、人工门槛、命令和测试计数均为历史，若冲突以上述清单为准。

---

## 历史记录（非当前执行清单）

## 2026-11-28 — 最新维护及本地验收状态（优先）

- 输入基准：`LLM_From_Scratch_to_Chat_20261128_123110.zip`，SHA256 `9bc689aaefa955e24d32b29403e71da3e091977187819ef9463e01cf9ed7471c`，加已由用户确认应用的 `C09_D06_Missing_Files_123110_patch.zip`（9个原始联合验收文件；SHA256 `d9ce632d610b76672a0e21765305c13be5f408247bf3128d61605d8b36ea74d3`）。这是本次文档补丁的输入基准，不是本轮验收后新完整 ZIP 或 Git 发布；未访问 MacBook 文件系统或 Git。此前源码/补丁身份仅作历史记录。
- EXP001 Base 10705/10705、SFT 18262/18262 完成；C09.02 正式 FP32 Assistant NLL `1.9959423281987552` / PPL `7.359134481466114` 已归档，**不重跑**。数据与监督范围不同，不直接比较 Base/SFT PPL。
- C09/D06 联合文件已补齐，`--prepare-only` 实测 24 cases / 29 planned turns，prompt SHA256 `22994664431c505e221fddd4bdf4700ada3b548ffa76c164e992178122a6e8a3`；正式权重生成、真实 tokenizer 预算及人工审核仍待执行。
- C-Lite+ 已实现。MacBook 独立 Serving 环境，Python 3.12.13；依赖检查38包兼容；联合139 passed / 0 failed / 0 errors / 0 skipped，22.74s，1条 AnyIO/PytestRemovedIn10Warning；原始状态 `F_CPU_PASS_GPU_PENDING`，`formal_smoke: null`。
- 真实 Chromium + FakeWorker 浏览器功能通过；HTTP benchmark 功能通过（no performance claim）。汇总状态建议 `F_CPU_AND_BROWSER_PASS_GPU_PENDING`，不是 Workflow 原始输出。F01/F02 CPU、F03 本地模拟模型浏览器功能和 F04 benchmark 工具功能完成；正式 CUDA 单/双卡、实际模型 Web/API、并发性能及部署放行仍待验收。
- 夸克增量最终回读及 C08 历史训练源码身份/归档未获得新证据；不得覆盖旧云端训练树。Phase E E00 设计完成，E01–E06 尚未实施；可在 MacBook 并行实现候选，不启动新正式训练。EXP002/003 不继承授权。
- 证据：`Verification_Evidence/C09_EXP001/assistant_evaluation.json`（输入 ZIP 内实际读取）；`Verification_Evidence/Phase_F_Deployment/20261128T043911_912976Z/report.json`、`serving_freeze.txt`、`browser_smoke.log`（用户终端报告，原件在 MacBook）；本补丁附独立终端摘录及汇总，不重建或覆盖原始报告。

## 当前唯一执行清单（2026-11-28）

### 已完成，不重复执行
- [x] EXP001 B08/B09 自动评估及 C01–C08 正式 SFT；本地最终 SFT 归档。
- [x] C09.02 正式 Assistant FP32 JSON 已拷回 MacBook，资产身份一致。
- [x] C09/D06 缺失9文件恢复、固定协议检查 24/29。
- [x] 独立 Serving 环境、38包兼容、139/139 CPU 联合回归（含恢复的联合协议测试）。
- [x] Chromium FakeWorker 多轮、Unicode、HTML转义、停止/重试、Reset、独立会话；HTTP benchmark 功能。
- [x] E00 与 F00 设计、C-Lite+ F01–F04 代码实现。

### MacBook 当前任务
- [ ] 保留已有 `serving_freeze.txt`；另保存安装 Playwright 后的 `serving_browser_freeze.txt` 并执行 `uv pip check`（尚无该命令实测输出）。
- [ ] 合并本笔记及独立记录，生成新完整维护 ZIP，保留原始 report/pytest/browser 日志；核对源代码及 C09/D06 协议文件齐全。
- [ ] 可并行实施 E01–E06 候选（设计已完成，尚未声称代码或测试完成）。锁定参考模型与协议，复用 B09/C09，避免重复实验。

### 云端门槛及实际验收
- [ ] 夸克增量 `EXP001_INCREMENTAL_READBACK_PASS`，检查 receipt、restore catalog、source_identity `matches_training_plan`；真实历史训练源码归档及 SHA256 回验。若不匹配则先找回真实版本，不修改训练 plan。
- [ ] 上述门槛满足后同步最新完整维护源码至原工作目录；保留冻结资产与独立训练/Serving 环境；不重跑旧 prepare/check。将 `/tmp` 中 C09 JSON 持久化（MacBook 已有副本）并纳入后续备份。
- [ ] 执行 `workflow02_c09_d06_joint` 一次，归档正式24案例、29计划轮次、报告、原始回答与人工评分；接口 PASS 与质量放行分别判断。
- [ ] E01–E06 综合评估与操作者结论；固定模型身份/评估协议，保留局限性。
- [ ] F01/F02 真实单GPU正式模型 smoke、再双GPU WorkerPool 实测；F03 真实模型 API/Web、F04 并发/取消/重启/稳定性与性能；E06 放行后私有部署。性能测试不与备份/训练并行，不预设双卡加速比。
- [ ] EXP001 结项、独立证据备份；EXP002/003 单独准入。

详细命令见 [D06/C09 联合验收](../Phase_D_Chat_Pipeline/D06_C09_joint_acceptance.md)、[C09](../Phase_C_SFT/C09_sft_evaluation.md)、[F01–F04](../Phase_F_Deployment/F01_F04_implementation_and_verification.md) 与 Serving README。

---

## 历史验收清单（归档原文，禁止作为当前任务清单）

下方所有复选框及“当前/最新”字样仅表示各自历史时点，不要求重复执行。以文首唯一执行清单为准。

> **2026-11-28 — C-Lite+ 实现候选已交付：** F01–F04 部署代码、兼容生成接口、单/多设备 WorkerPool、JSON/SSE API、静态 Web UI、独立依赖版本清单、3个 Workflow 已实现。交付侧 F 专项25/25；联合 CPU 124 passed / 15 skipped（均缺 tiktoken），实际 HTTP FakeWorker smoke/benchmark 功能通过，浏览器受容器策略阻止、真实 GPU/正式权重/质量/性能尚待验收。`F_CPU_CANDIDATE_SKIPS_PENDING`。Step05/07 两文件扩展，Step00–04/06、正式配置、协议和原训练 lock 不变。夸克最终回验与历史训练源码身份确认前不覆盖云端训练目录。详见 [F01–F04 实际实现记录](../Phase_F_Deployment/F01_F04_implementation_and_verification.md)。


> **历史设计决策（2026-11-28，以下为设计交付时状态）：** 用户已确认合并 `EXP001_C09_D06_Phase_E_F_All_In_One_111133.zip`，并选定 **C-Lite+ Serving**（单 ASGI 进程、每设备一个完整模型副本、可配置单/多 GPU WorkerPool、有界 FIFO、OpenAI 风格 API）。Phase D C-Lite 不改名；F00 设计已定，F01–F04 尚未实施/验收。C09/D06 及 E01–E06 当前验收口径不变；未获得新的实际测试或夸克最终回验证据。见 [F00](../Phase_F_Deployment/F00_overview.md) 与 [F01–F04 实施契约](../Phase_F_Deployment/F01_F04_implementation_contract.md)。

> **2026-11-28 联合准备更新：** 已交付 C09/D06 固定24案例（29计划回答轮次）与一次性 `workflow02_c09_d06_joint`、Phase E/F 设计。CPU 新专项6/6，合并 Phase C+D 44 passed / 3 skipped（交付环境无 tiktoken；MacBook 预期47/47，尚未实际运行）。本地准备不等于正式模型验收；夸克增量备份、历史源码身份、C09.02、D06/C09人工审核继续待实测。正式入口及评分见 [D06/C09 联合验收](../Phase_D_Chat_Pipeline/D06_C09_joint_acceptance.md)。


> **最新状态（2026-11-28，基于 `LLM_From_Scratch_to_Chat_20261128_111133.zip` 及最新云端终端报告）：** EXP001 Base 10705/10705、SFT `formal_001` 18262/18262 均已完成训练；SFT 最终权重云端本地归档及复制校验通过，夸克增量备份正在执行（旧333项冻结数据、63个分卷及 Base 归档已复用历史回读证据，新增资产尚未确认 PASS）。MacBook D01–D05 已通过 Phase C+D 41/41，Tiny Model 接口 smoke 通过；C09 全量 Assistant 评估、D06 正式模型集成及联合人工质量审核待执行。当前维护快照 SHA256 `83c11490a3a4f1c00de480ebadda539442c6d55a1f43167401da15e83c2d9c14`，记录 Git HEAD `fafe6a7`、工作树14条未提交状态，非干净 Git 发布。历史 B0614 训练版本、formal_001 数据/配置/权重不变。先完成外部备份与源码身份核对，再归档历史训练版本并在原工作目录继续开发；不永久维护两套目录，不重跑旧 run 的 prepare/check 或训练。EXP002/003 不自动继承授权。以下旧记录为历史快照，以本段及最新追加记录为准。

> **历史版本记录（保留原文；不得作为当前待办）：**

> **最新状态（2026-11-28，Phase D C-Lite 候选交付）：** 维护基准为 `LLM_From_Scratch_to_Chat_20261128_101351.zip`（SHA256 `1199d6b2730447f6466fd083ecc1fe357b0d3de0ea036267a0c3d6cb68d2a12b`）。EXP001-SFT 最近确认 20/18262 步、首段通过并获操作者授权；尚无后续训练完成证据。Phase D 在本地并行开发，D01–D05 CPU 功能候选已验收（38 passed / 3 skipped，含 Phase C 回归）；MacBook 实际合并/真实 tokenizer 验收、D06 正式模型集成与 C09 质量审核待执行。**保持云端训练源码冻结**：C08 `source_digest()` 包含全部 Step 目录，Step07 更新也会改变旧 Training Plan 的源码身份。不要覆盖正在使用的训练目录，不重跑旧 run 的 prepare/check，不改变正式数据、YAML 或 resume 配置。旧记录均为历史快照。


> **当前执行方案（2026-11-27，最新）：** EXP001-SFT `formal_001` 已完成 prepare/`check --reviewed`/首 20 步；方案 C 已合并同步，**不重做当前数据**，从 step 20 续训至 18262。以后新数据准备用方案 C。无独立 Performance Pilot；不修改冻结 B0614。

> **当前状态（2026-11-27，以最新证据为准）：** EXP001 B08 已完成，B09 自动评估与最终权重独立备份回验有归档；B09 人工质量门槛尚未通过。Phase C D++ 已完成 macOS/Linux CPU 及真实 EXP001 双 GPU 短程技术验收，状态 `C01_C07_PILOT_TECHNICAL_PASS_C08_REVIEW_PENDING`。建议阶段性冻结核心实现，C08 正式 SFT 未授权；EXP002/003 不继承本次验收。以下旧状态、待办和提交记录保留为历史快照。详见最新验收记录与 Phase C 一键验收笔记。

> **下列旧状态说明为历史记录，不是当前执行门槛。**

> **2026-11-27 最新补充（D++ 候选交付）：** 用户报告 EXP001 正式预训练已完成；此前 RUNNING/Step10 是历史最后日志。B08 最终产物、备份、B09 质量评估和人工确认仍待证据。Phase C/D 最小代码候选已交付，非正式 SFT 授权；EXP002/003 仍需独立验收。

> **当前状态（2026-11-27）：** EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式预训练已完成（用户报告；原 Step 10/10705 为历史最后日志，最终证据待确认）；EXP002/003 尚未单独验收放行。 历史段落及旧待办仅为当时快照，以本文件末尾最新记录为准。

> 历史 B07-A.3 冻结基准：`LLM_From_Scratch_to_Chat_20261126_230626.zip`。B07-A.3 落地 Commit `64da3e9` 仍有效；B07-B All-in-One 落地提交 Commit ID `51400d2`（`51400d2a4e8305647fb3e68ba28d171a4f95093b`）；附带打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（含合并后笔记与证据目录；SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。（历史记录）
> 当前正式运行发布基准：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip`；EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式预训练已完成（用户报告；原 Step 10/10705 为历史最后日志，最终证据待确认）；EXP002/003 尚未单独验收放行。
> 历史记录保留为当时快照；最新状态以文首及文末 C01–C07 技术验收记录为准，旧待办和硬件计划不再是当前执行要求。

## 1. 验收原则

L1 代码实现；L2 本地功能验证；L3 真实 GPU 分布式正确性；L4 性能/容量/成本。L2 不自动等同 L3/L4。Windows CPU Gloo launcher 仍存在兼容性问题；Linux 双卡 FP32 已提供替代验收。正式四卡实际验收仍是 B08 的硬门槛。历史结果仅作参考，不预先勾选未获得当前证据的项目。

## 2. B06 / B07-A 功能验收与待办

| ID | 验收任务 | 当前状态 / 完成证据 |
|---|---|---|
| L01 | 结构补丁、旧路径清理、Git diff | 源码合并与旧路径清理已确认；最新 Git commit/diff 待用户确认 |
| L02 | uv lock / sync / pip check | Linux 通过：64 locked、62 installed checked；pytest 9.2.0、HF 1.16.1 已同步至 162254；Windows 新锁文件复验未提供 |
| L03 | 环境 Workflow 与全量 pytest | Linux 62/62；最新 GPU 可见全量 229 passed / 2 skipped / 2 warnings（231项）；Workflow10 专项8/8 |
| L04 | topology 拒绝不匹配、checkpoint / resume | Linux 全量回归及双卡 FP32 resume 专项通过；正式四卡与跨 torchrun 重启待验 |
| L05 | CPU Gloo DDP、FP32/BF16 resume | Linux 全量回归通过（仅两项 native CUDA BF16 skip）；Windows 最新 launcher 问题未解决，GPU BF16 不在本次范围 |
| L06 | Distributed Optimizer | Linux 双卡 FP32 专项及 bucket view 对照通过 |
| L07 | Training Monitoring | Linux 全量回归通过；正式规模监控与真实 WandB 待验 |
| L08 | Experiment Runner | Linux 全量回归及 Local Pilot 16/16 通过 |
| L09 | B07-A.2 真实小语料单设备 Pilot | **通过**；真实 WikiText-2、CPU/单卡 FP32、Step 2 暂停/Step 4 恢复完成、推理、指纹及离线复用通过 |
| L11 | B07-A.3.1 正式 Corpus Selection | 候选方案确定；固定 revision、候选分片；许可和历史参考精确对应待验 |
| L12 | B07-A.3.2 Corpus Budget | 元数据预检通过；244个文件，22.791 GiB；不等于下载完成 |
| L13 | B07-A.3.3.1 首批下载 | 首批8/8；后续244/244全量 SHA256 通过 |
| L14 | B07-A.3.3.2 四组划分/审计 | MiniMind 精确全文跨集合重合0；FineWeb 240片清理、split 实际文件复验通过 |
| L15 | B07-A.3.3–A.3.6 All-in-One | **云端执行通过**；v002 三组 accepted；最终报告已归档核验，实际备份及迁移待办 |
| L10 | Cloud Readiness / Git Freeze | 正式数据统一验收及证据审查通过；230626 源码冻结；迁移、预算/评估协议和 commit 确认待办 |

可选复验命令（Windows 或后续源码变更后使用；不要求重复已通过的 Linux 验收）：

```powershell
uv lock --check
uv sync --locked --inexact --extra hf --group dev
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 5
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb06_distributed_optimizer.py -v
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb03_ddp.py -k native_ddp -v
uv run --no-sync python -m pytest Test --collect-only -q
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb07_training_monitor.py -v
uv run --no-sync python -m pytest Test -q -k "not test_cuda_compile_preserves_parameter_identity"
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb05_distributed_checkpoint.py -k topology -v
```

全量 pytest 包含 CPU 多进程测试。Windows 如需复验先设置 `PYTHONUTF8=1`；若 launcher 仍失败，记录失败并使用 Linux 证据，不称 Windows 全量通过。独立 CPU-only 全量回归未执行；本次全量为 GPU 可见环境。不要把缺依赖、失败或 deselect 算成通过。

## 3. B07-B 正式四卡云端验收清单（仍待执行）

当前双卡只提供预验证证据，不勾销正式四卡门槛。

| ID | 项目 | 通过条件 / 证据 |
|---|---|---|
| C01 | 环境、驱动、GPU、互联 | 正式四卡待验；双卡 Linux 环境、NCCL/DeviceMesh 已通过。记录正式型号、拓扑、依赖版本和节点成本 |
| C02 | 完整语料、Train/Val、Tokenizer、Dataset | 可追溯版本/指纹、统计有效 tokens、词表和三组模型一致 |
| C03 | 四卡原生 DDP FP32 | 双卡 FP32 已通过；四卡同 global batch 对照、各 Rank 参数/梯度/完整 optimizer state、裁剪、LR、step 次数仍需验收 |
| C04 | 四卡 BF16 AMP | 数值对照、dtype、optimizer state 一致、无 NaN/Inf，记录 TF32；容差事先确定 |
| C05 | 四卡 Strict Resume | 双卡同一任务内 resume 专项通过；四卡独立 torchrun 重启、样本/RNG/LR/模型/optimizer 一致仍待验 |
| C06 | DDP checkpoint 推理 | Step05 实际加载正确 checkpoint 与 tokenizer 并生成 |
| C07 | FlashAttention / Native GQA | 确认实际 kernel、前后数值误差、速度及显存 |
| C08 | torch.compile | Windows 历史 TritonMissing/deselected；当前双卡因 native CUDA BF16 required 跳过。正式硬件实际通过、预热后计时、参数身份与 checkpoint 兼容、记录重编译 |
| C09 | Fused AdamW / BF16 residual / bucket view | 双卡 FP32 bucket view 数值检查通过；正式硬件逐项验证数值、速度、显存，不默认加速 |
| C10 | BF16 gradient communication | NCCL 独立对照；通信收益和误差；组合后复验 |
| C11 | Pinned Memory / Workers / 真实 IO | 吞吐、稳定性、真实数据读取；不是合成数据估算 |
| C12 | 实际模型规模 Pilot | 三组候选 context、优化器状态分配后显存、稳定性、吞吐与耗时 |
| C13 | 预算、配置与质量门槛冻结 | 实际 tokens/step、max_steps、LR、checkpoint/评估频率、GPU 选择、费用和质量目标获确认 |

云端示例命令（只在实际四卡节点执行，不是正式预训练）：

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cuda
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cuda --precision bf16
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume --device cuda --precision bf16 --checkpoint outputs/verification/ddp_resume.pt
```

注意微型 resume Workflow 不是实际 561M 规模验证。Benchmark 入口与候选参数见 [B06.3.2](../Phase_B_Base_Model_Scaling/B06_Training_System/B06_03_02_performance_optimization.md)。实际长程规模的 checkpoint 验证须单独设计并运行。若选用 FP32 对照的严格 resume，使用独立 checkpoint 路径。

## 4. 统一实测记录模板

| 字段 | 实际值（执行后填写） |
|---|---|
| 验收 ID / 日期 / commit / 配置指纹 | 待填 |
| 设备 / 软件版本 / world size / backend | 待填 |
| 数据版本 / context / micro batch / accumulation / global batch | 待填 |
| 精度 / TF32 / 优化开关 / 实际 SDPA kernel | 待填 |
| 命令 / 日志与产物路径 | 待填 |
| Loss / 梯度范数 / 数值容差 / 误差 | 待填 |
| warmup / timed steps / 最慢 Rank step time / tokens/s | 待填 |
| 最大 allocated / reserved / 显存余量 | 待填 |
| 训练耗时 / 节点价格 / 预算 | 待填 |
| 结果（通过/失败/跳过/未运行）及问题 | 待填 |

## 5. 正式训练 Go / No-Go

- [x] B06 必要代码完成，Linux 锁定环境双卡 FP32 回归通过；Windows launcher 兼容性保留，GPU BF16 跳过项纳入 B07-B。
- [ ] B07-A 与 Cloud Readiness 完成，代码基准可追溯。
- [ ] B07-B C01–C06、C12–C13 通过；计划启用的可选优化通过 C07–C11 对应检查，未启用项明确记录为不适用。
- [ ] 三组实验正式配置、Token 预算、成本与质量目标已冻结并获确认。

若出现 OOM、NaN/Inf、恢复不一致或成本超预算，先定位并调整候选配置，再复验；不直接开启未实现的 FSDP/ZeRO/TP/PP。全部必要项满足后才启动 B08。

B06.11 新监控：C12 补充 CSV 全局 Token/最慢 Rank 窗口吞吐/峰值显存核对；如启用 WandB，另验真实 SDK/认证或 offline、恢复分 session、CSV 作为原始记录。


B06.12 补充：执行 `uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb01_model_configs.py Test/test_phase_B/test_phaseb08_experiment_runner.py -v`，再执行 `uv run --no-sync python -m pytest Test -q -rs`。Triton 不可用时 CUDA compile 测试会 skip；C08 云端必须真实运行 `uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb04_mixed_precision.py -k test_cuda_compile_preserves_parameter_identity -v -rs` 并得到 `1 passed`。B07-A.2 已验证真实小语料和真实 Tokenizer 推理；B07-B 后冻结正式候选（EXP001 预算、其余候选预算、数据路径及特殊 Token 协议）。


## B06 收尾 / B07-A 附加验收（2026-11-26，当前状态）

| ID | 验收项 | 状态/条件 |
|---|---|---|
| H01 | 整数配置和日志开关 | Linux Local Pilot 及全量回归通过 |
| H02 | Retention / Tokenizer 快照 / Manifest / 主动暂停 | Linux 专项与真实 Pilot 脚本产物断言均通过；独立归档及直接二进制复核未执行 |
| H03 | Rank 0 异常传播 | Linux CPU Gloo 故障注入通过（16/16 专项）；NCCL 故障传播仍待验证 |
| H04 | 真实小语料 BPE → Dataset → 暂停 → 独立进程恢复 → 推理 | 真实外部 WikiText-2 独立 CPU 与单卡 GPU 实验通过，非仅 fixture |
| H05 | 审计、原始文件 SHA、独立评估集、训练有效数据量 | WikiText-2 源 SHA 与 Train/Val 精确重合检查通过；首批正式语料 size/SHA 及 MiniMind 精确审计已通过；FineWeb 完整审计、清理和独立评估协议待验 |
| H06 | Cloud Readiness | `workflow07` 预算/磁盘/环境预检；不得替代真实 Pilot |
| H07 | 锁定环境全量 pytest | Linux GPU 可见全量 212 passed / 2 skipped / 2 warnings；正式 BF16/compile 待补验 |

[完整执行步骤与 Go/No-Go](../Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)。不要求本地执行真实多 GPU 测试。

历史合并补丁交付证据（不是当前验收结论）：较广 CPU 回归 135 passed / 3 skipped / 3 errors（旧数据 fixture 缺 tiktoken）；最终受影响模块复测 59 passed / 1 skipped（真实 tokenizer Pilot 缺 tiktoken）。详见 Development_Log；不是两个不重叠的测试集合，也不是锁定环境全量通过。

## B07 下载与数据向量化附加验收（历史 133612；当前 162254）

| ID | 验收项 | 状态 |
|---|---|---|
| H08 | HF 固定 revision、HTTP/local 兼容、实际文件 SHA | 模拟分流/Reader 通过；HF SDK 1.16.1 声明、安装、锁定通过；真实 WikiText-2 下载及 `HF_HUB_OFFLINE=1` 复用通过；首批8文件（2.128 GiB）真实下载校验通过；完整244文件下载及规模化缓存待验 |
| H09 | 向量化 Sample Index 和 X/Y 与旧实现一致 | CPU 合成数据等价通过，Linux 锁定环境全量回归通过 |
| H10 | 真实数据索引构建、读取速度和 GPU 训练吞吐 | 合成 CPU 微基准已记录，云端 C11 实测待执行 |

`uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb10_data_performance.py -v -rs`；可在修改后复验；当前 Windows 专项 10/10，Linux 全量已通过。HF 依赖同步见 B07 手册。

## B07-A.1 / B07-A.2 验收证据与当前清单

- 环境脚本：24 PASS / 0 FAIL / 3 SKIP；完整脚本：29 PASS / 0 FAIL / 2 SKIP。两次脚本统计不与 pytest 用例数相加。
- Full pytest：212 passed / 2 skipped / 2 warnings；Local Pilot 16/16 包含在回归覆盖中。
- GPU FP32 DDP、bucket view、distributed optimizer、resume 已通过；原生 BF16 硬件不支持。两类警告（fork、broadcast_buffers）记录为非阻塞，后续实测稳定性和接口语义。

- [x] 环境、依赖、核心模块导入、Linux 全量回归与双卡 FP32 专项。
- [x] 固定真实小语料来源及 SHA/revision；实际 HF 下载、离线复用通过。
- [x] 独立准备目录与 Run ID 的 CPU Pilot 通过；依据脚本断言及运行日志核对产物和指标。
- [x] 单卡 FP32 Pilot 通过；CPU/GPU source、tokenizer、dataset fingerprints 一致。
- [x] 实验结果已写入本批文档。
- [ ] 用户归档脚本、原日志、关键实验产物并确认最新 Git commit。
- [x] B07-A.3.1 候选数据来源、版本、分片；许可及历史精确对应待验。
- [x] B07-A.3.2 元数据预算预检（244个文件）；硬盘/RAM 不再作为设计上限。
- [x] B07-A.3.3.1 首批下载8/8及身份复核。
- [x] B07-A.3.3.2 MiniMind 四组精确审计与 FineWeb 首批初审；后者不是最终验收。
- [ ] 余下236片下载、完整 FineWeb 审计及评估集清理；三组 BPE/Dataset、静态计划、迁移、Cloud Readiness、四卡验收。

结论：B07-A.1 通过（Linux 双卡 FP32 范围）；B07-A.2 通过（真实小语料 CPU/单卡 FP32 功能范围）；正式训练仍为 No-Go。真实模型规模、四卡 BF16、跨 torchrun 恢复、NCCL 故障传播、WandB、Windows launcher 仍待验。


本轮 B07-A.2 证据：`real_corpus_local_pilot.log` SHA256 `dd42d6f509848bf5fb2442d11fd32f38b83c3fd206639310c606b1549ca9b6b2`，实验 `b07a2_20261126T083337Z_wOshCw`。脚本检查结果通过；尚未直接复查云端 checkpoint 二进制，也未重新执行全量测试。完整指标见 [Development Log](../Development_Log.md)。

## B07-A.3 执行清单（历史快照；最新见文末）

| ID | 项目 | 实际证据 / 验收条件 |
|---|---|---|
| D01 | 固定语料元数据 | 已通过：`corpus_budget_report.txt`，244文件，24,471,528,657 bytes |
| D02 | 首批原始文件 | 已通过：`corpus_download_first.log`，8/8 size/SHA256；清单 `reports/raw_corpus_first_verified.json` |
| D03 | MiniMind 四组审计 | 已通过：`corpus_audit_first.log`，Train 1,398,764 文档，跨集合重合0，评估集去重后7254/3558/3523 |
| D04 | FineWeb 初审 | 已完成：Train 212992文档；Train 对 Val/Calibration/Test 重合110/100/99，评估集间29/32/30；未清理 |
| D05 | All-in-One 合并/回归 | 已合并；P0/P1 云端 9/9 专项与 221 passed/2 skipped 全量通过；完整正式流程待收尾 |
| D06 | 全部语料下载 | 用户报告 244/244 PASS；ModelScope 补齐，最终归档来源与 SHA 清单待核对 |
| D07 | 完整 FineWeb 评估集隔离 | 用户报告240/240扫描完成；清理报告、非空及跨集合零重合证据待独立复核 |
| D08 | 三组正式 BPE | EXP001/002 已报告完成；EXP003 待准备；最终核验：Train-only 跨分片抽样、目标6400/65536/65536、round-trip、Calibration 比较、耗时/RSS、SHA256；保留 trials |
| D09 | 三组 Dataset | EXP001/002 已报告 accepted；EXP003 待完成；最终核验：完整编码、非空 Train/Val、usable_tokens、fingerprints、`_SUCCESS` 与 `*_accepted.json` |
| D10 | 候选训练预算及静态计划 | 待验：EXP001 两倍 usable_tokens，EXP002/003 现有候选 token targets；`final_summary.json` 与静态 check_plan，不等于正式四卡配置冻结 |
| D11 | 数据备份与迁移 | 待验：轻量包、完整 prepared 目录、源与 heldout 文件及审计证据、路径重绑与指纹核验 |
| D12 | 许可与评估协议 | 待验：语料使用权、历史参考精确对应、统一评估文本与 BPB 协议、近似/子串污染风险 |

执行入口 `bash run_formal_data_preparation.sh 2>&1 | tee formal_data_preparation.log`。目前只交付实施包，未见正式 BPE、Dataset 或完整流程运行结果。原 Linux 212 passed/2 skipped 属于修改前基准，不能覆盖新增 Workflow。正式训练仍 No-Go；目标 4 × RTX 6000 型号及混合精度/通信/性能待实测。

### DP01–DP05 候选补丁验收（历史制作环境记录；最新结果见文末）
| 项目 | 制作环境证据 | 剩余验收 |
|---|---|---|
| DP01 | JSONL 多进程审计、跨分片去重、eval 更新、抽样通过 | 真实 Parquet 串并行对照 |
| DP02 | 假编码器缓存写入测试通过 | 真 tiktoken 多进程及真实语料 |
| DP03 | TokenBinWriter 二进制/offset/meta 合并逐字节通过 | 真 tokenizer 全局索引及 Dataset SHA256 |
| DP04 | 审计/模拟编码缓存复用、损坏/源变化及审计 Worker 失败测试通过 | 真编码 Worker 失败及实际中断重启 |
| DP05 | benchmark 已编写、编译通过 | 实测吞吐、加速及资源指标，选择配置 |
完整 uv pytest 待执行；新增测试 6 passed、3 skipped，相关旧测试 31 passed、1 failed、3 errors（依赖缺失）。不得将代码交付视为正式验收。


## 2026-11-26 — 云端验收与续跑决策（历史快照，已由文末 DP05 结果更新）

### 正式数据准备暂停快照（用户报告）

运行目录：`/root/rivermind-data/llm_experiments/formal_preparation/formal_v001`。原串行版本已停止（`PAUSED_AFTER_EXP002`，进程/tmux 已停）；云端已同步 P0/P1 代码。

| 项目 | 状态 |
|---|---|
| ModelScope 补齐 | FineWeb 243/243 PASS（新下56、复用187；此前用户报告） |
| Raw Corpus | 244/244 PASS，约22.8 GiB |
| FineWeb split | 240/240扫描完成；清理报告及身份仍需复核 |
| EXP001 | accepted，约351M train tokens；6400 vocab，选10M chars，B/token约4.528；候选 max_steps10705 / warmup535 / 约702M计划 tokens |
| EXP002 | accepted，约4.24B train tokens，prepared 约8.2G，65536 vocab |
| EXP003 | 未完成；仅空/半截 `EXP003_lfuayo_u`，不作为验收产物 |
| final_summary.json | 未生成 |
| 数据盘 | 约36G/197G；释放实例不保留数据盘，镜像亦不包含数据盘 |

已报告 accepted 不等同本次独立验证 marker、Dataset SHA256、源文件和评估集身份。保留两个正式产物及旧 policy；最终核对 ModelScope 来源与固定 HF SHA256 清单、评估集清理证据和训练预算。实际可用 CPU/RAM 需用 nproc/free/lscpu 重查（欢迎界面24核/116GB与历史56逻辑核/约252GiB不一致）。

### 云端验收证据（2026-11-26 UTC 13:22:52）

- 命令：`UV_DEFAULT_INDEX=https://pypi.org/simple uv run --no-sync python verify_dp_p0_p1.py 2>&1 | tee verify_dp_p0_p1_cloud.log`。
- 首次报告 `20261126T131908408702Z` 在 lock_check 失败：清华默认索引与 uv.lock 中官方 PyPI 来源不一致；临时覆盖环境变量后 64 packages lock check 通过。保留原锁文件，不重新 lock，也不永久改变镜像配置。
- 环境：Linux，Python 3.12.13，pytest 9.2.0，NumPy 2.5.5，PyTorch 2.15.0+cu132，tiktoken 0.14.0，PyArrow 26.0.1。
- 专项：9 passed / 0 failed / 0 skipped，6.92s；全量：221 passed / 2 skipped / 2 warnings，110.68s（223 项）。此前 212 passed / 2 skipped / 2 warnings；新增9项通过，不把专项与全量相加。
- 两项 skip 均为 `test_phaseb04_mixed_precision.py` 的 native CUDA BF16 required（RTX 2080 Ti 环境）；两条 warning 均为 Phase A `test_multiprocess_dataloader` 的多线程进程 fork DeprecationWarning。正式 GPU BF16 仍待验，fork 警告保留跟踪。
- 报告目录 `/workspace/LLM_From_Scratch_to_Chat/outputs/verification/dp_p0_p1/20261126T132252874154Z/`，含 `dp_tests.xml`、`full_regression.xml`、`verification.log`、`summary.json`；建议归档原文件。用户贴出的终端日志为本次证据，未直接读取远端报告或重跑。
- 终端明确 `Performance benchmark NOT run; no speedup claim.`。不能把正确性通过等同性能通过、正式240片规模验收或跨版本迁移通过。

### DP01–DP06 状态

| ID | 最新状态 | 证据或未完成事项 |
|---|---|---|
| DP01 · P0 | 测试范围内通过 | 审计串并行等价、真实 Parquet、评估集变化、抽样顺序、Worker 失败 |
| DP02 · P0 | 测试范围内通过 | 真实 tiktoken 与 Parquet 编码；正式 EXP003 未跑 |
| DP03 · P0 | 测试范围内通过 | bin/offset/meta 有序合并及空分片、真实编码对照 |
| DP04 · P1 | 测试范围内通过 | 审计及编码缓存复用、失效、Worker 异常不发布成功标记；正式长任务重启待验 |
| DP05 · P1 | 待性能实测 | Workflow09 已同步，未运行真实语料 Benchmark；不声明加速倍数 |
| DP06 · P2 | 未实施 | 自研 BPE 核心不改，按实测决定 |

### 下一步与跨版本边界

1. 用 `nproc`、`free -h`、`lscpu`、`df -h /root/rivermind-data` 核实资源。使用 EXP002 accepted marker 定位 prepared config 与已冻结 tokenizer，固定8个 FineWeb 训练分片，独立数据盘输出运行 Workflow09，初选 1x8、4x4、7x4、7x8；逐字节与串行比较，记录 audit/dataset 时间、吞吐、资源统计及加速倍数。必要时32片扩展测试14/28 workers。RSS 指标按 benchmark 实际口径（非完整进程树峰值）解释。
2. 根据实测选择 Worker/Thread 参数，保留 PyArrow 线程与 I/O 余量。无需重复已通过的全量 pytest，除非代码或环境变更。
3. **Workflow10 尚未实现、未交付、未同步、未测试**。拟新增 `Workflows/Phase_B_Base_Model_Scaling/workflow10_resume_formal_preparation.py`，不是 Workflow09 的依赖。
4. 实现并测试跨版本继承：核对旧 policy、EXP001/002 markers、prepared、Tokenizer/Dataset 指纹、raw 与清理后的 heldout 及扫描证据；保留旧 run 不变，使用新 run-id（候选 formal_v002），记录来源及配置。只有证据完整才复用旧 split；缺失则重新验证或扫描。新旧 workflow08 policy/schema/源码指纹不同，不能直接用新版重启 formal_v001，不删除/修改旧 policy 规避保护。新 run 默认也不会自动继承已有实验。
5. 仅准备未完成 EXP003（并行模式），保留其旧半成品但不信任为完成产物；三组统一静态计划、指纹及产物验收，生成 final_summary 和归档。数据迁移需完整 prepared、源与 heldout、证据及路径重绑；轻量 reports ZIP 不含完整数据。
6. 冻结合并后的源码及证据，再进行 B07-B 正式硬件验收和 B08。GPU 具体型号、最终配置、BF16、跨 torchrun 恢复与 NCCL 尚未验收。正式训练目前 No-Go。

### 当前验收清单

- [x] 云端依赖锁及版本检查（临时官方源）。
- [x] DP01–DP04 九项专项测试与全量回归。
- [ ] DP05 固定真实语料 Benchmark、配置选择及一致性报告。
- [ ] Workflow10 实现、失败/身份不一致拒绝及继承幂等测试。
- [ ] EXP001/002 及旧 FineWeb split 迁移身份复核。
- [ ] EXP003 accepted、三组 final_summary、完整备份与路径迁移。
- [ ] 正式 GPU 验收及配置冻结。

## 2026-11-26 — DP05 实测验收与 Workflow10 接续（历史快照，已由文末最终验收更新）

### 当前决策与证据边界

- 最新证据归档：`cloud_sync_from_gpuhome_20261126_214043.zip`，CRC 检查通过；建议将其原目录 `Verification_Evidence/B07_A3_formal_v001_20261126/from_cloud/` 原样归档入项目。归档包含日志、marker、报告、配置与正式 tokenizer，不包含完整 raw、clean heldout 文本或 Dataset 二进制文件。此次未连接云端、未重跑 benchmark/pytest；实际远端文件仍须在迁移前校验。
- 原串行 `formal_v001` 已在 EXP002 accepted 后暂停（`pause_after_exp002.log`: `PAUSED_AFTER_EXP002 2026-11-26T13:13:26Z`）。保留旧 run、旧 policy 与两个正式产物；`EXP003_lfuayo_u` 半成品不得当作完成产物。未见 EXP003 accepted 或 final_summary，B07-A.3 尚未关闭。
- DP01–04：云端 9/9 专项、全量 221 passed / 2 skipped / 2 warnings；真实 tiktoken、Parquet、失败传播、缓存复用与有序合并已通过测试范围内的验收。DP05：8 train shards + clean val 实测与指纹验收已完成。DP06 自研 BPE 优化未实施，不是当前阻塞项。
- 推荐结束本轮 CPU 并行性能探索，采用 `audit_workers=7, encoding_workers=7, encoding_threads=8, sampling_workers=8, resume_shards=True` 作为 EXP003 的候选运行参数（不是模型 YAML 参数）。7×8 为本轮四组中最快；sampling_workers=8 未单独跑性能对照，审计规模与正式240片不同。32片扩展测试可选，不作前置门槛；没有证据证明全局最优或正式全量任务必然获得同样加速。
- 下一项开发任务：`Workflows/Phase_B_Base_Model_Scaling/workflow10_resume_formal_preparation.py`，尚未实现、交付、同步或测试。新 run 候选 `formal_v002`；旧 policy 不修改、不删除，不直接用新源码恢复旧 run。完整迁移验收后只处理 EXP003；不得无验证复制 accepted marker。保留跨版本 provenance，最终统一校验三组数据、静态训练计划和产物并生成 final_summary。正式 GPU 验收与训练仍 No-Go。

### DP05 实测：真实 FineWeb 8 分片

证据：`benchmarks/dp_8shards_20261126_132657/` 下 `data_preparation_benchmark.csv`、`data_preparation_benchmark.json` 和 `profile_0.json`–`profile_3.json`（均位于上述归档的 `from_cloud/root/rivermind-data/llm_experiments/` 下）。固定 EXP002 65,536 词表 tokenizer，8个训练 Parquet + 1个清理后的 validation 文件；审计同时绑定 calibration/test。Train 427,008 documents / 424,368,521 tokens；Val 47,700 / 47,470,115；合计 474,708 documents / 471,838,636 tokens。BPE Training 不计入 benchmark。

| Profile | Audit (s) | Encoding (s) | Merge (s) | Index (s) | Dataset (s) | Audit+Dataset (s) | Dataset tokens/s | 整体 Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1×8 | 33.846 | 223.643 | 0.000 | 0.063 | 224.178 | 258.024 | 2,104,750 | 1.000× |
| 4×4 | 15.047 | 89.840 | 1.014 | 0.049 | 91.455 | 106.502 | 5,159,246 | 2.423× |
| 7×4 | 12.368 | 62.674 | 1.103 | 0.057 | 64.466 | 76.834 | 7,319,212 | 3.358× |
| 7×8 | 12.122 | 49.029 | 1.242 | 0.080 | 50.934 | 63.056 | 9,263,795 | 4.092× |

- 最快已测 7×8：Audit 2.79×、Encoding 4.56×、Dataset 4.40×、Audit+Dataset 4.09×；合计耗时 258.024s → 63.056s（减少75.56%）。Dataset 吞吐 2.105M → 9.264M tokens/s（包括 train+val，CPU 数据处理，非模型训练吞吐）。Ordered Merge 1.242s，Index 0.080s，非当前主要瓶颈。
- 四份 profile 的输入记录、15个产物文件 SHA256（bin、offsets、meta、indices、_SUCCESS）、dataset 与 audit 哈希记录完全一致。Dataset SHA256 `033fe8b4d38604c47a4ed839c09033ee3773a13a5e427b695faff21f386672b6`；Audit SHA256 `b7597a1b52580241120a1474adc99b14d5c652b27ee5add7d5fc8bb7488594bf`。这是归档哈希记录一致性及云端 benchmark 的逐字节比较结果，不是本次重新读取所有 bin 文件计算哈希。
- 机器实测：2× Intel Xeon E5-2680 v4 @2.40GHz，28物理核 / 56逻辑 CPU，2 NUMA nodes，251 GiB RAM / 230 GiB available，数据盘197G、36G已用、161G可用（benchmark 前）。CPU cgroup 配额未验证，56逻辑核不等于56物理核。资源字段以报告实际定义为准，父进程 RSS / 子进程最大 RSS 不是同时刻进程树峰值；不声称已测 CPU 饱和度。7×8 父峰值640,659,456 bytes、子峰值634,621,952 bytes（报告字段）。

### DP05 完成时验收清单（历史快照）

- [x] DP01–DP04：9项云端专项通过，221项回归通过（2项原生 BF16 skip 保留待正式 GPU 验收）。
- [x] DP05：8片真实语料四组性能对照及串并行哈希一致性通过；7×8 为已测最快，作为候选。
- [ ] 可选：32片扩展性、多次重复、随机化执行顺序及 I/O 缓存/NUMA/CPU 配额控制；不阻塞 EXP003。
- [ ] DP06：BPE 性能优化按证据决定，暂不实施。
- [ ] M01：实现 Workflow10，验证旧 policy 与源版本、accepted schema、证据文件、实际 Dataset/Tokenizer 指纹、raw manifest 及清理后的 heldout 身份；失败关闭，不绕过验证。
- [ ] M02：迁移测试覆盖损坏/缺失 marker、源/评估文本/Tokenizer/索引改变、旧 run 不变、已完成实验跳过、重复运行及失败不发布 final_summary；明确哪些证据不足需重扫，不能仅凭归档路径声称可复用。
- [ ] M03：新 run formal_v002 记录继承关系、源路径及策略；只生成 EXP003 独立 tokenizer 与 Dataset，分片缓存实际恢复验收；不修改或重建已接受的 EXP001/002。
- [ ] M04：三组最终完整验收、静态 plan、final_summary、完整数据备份及源码冻结；释放实例前确认数据备份（数据盘不随镜像保存，释放实例丢失）。
- [ ] B07-B / B08：正式 GPU 选型、真实规模 FP32/BF16、四卡或最终确定的 DP 规模、跨 torchrun resume、NCCL、吞吐、显存与评估协议；未通过不正式训练。

## 2026-11-26 — B07-A.3 三组正式数据统一验收（历史快照，归档结果见文末）

### 1. 最终验收结论与证据边界

- 2026-11-26 UTC 14:46（北京时间/新加坡时间 22:46，日本时间 23:46），用户贴出的真实云端终端日志显示 `PASS: all three accepted; no GPT training.`，并返回 Bash 提示符。B07-A.3 执行及三组统一数据验收通过；归档、源码冻结和目标 GPU 迁移仍未完成。不是 B08 正式训练成功。
- 原 `formal_v001` UTC 13:13:26 在 EXP002 后安全暂停；P0/P1 优化、DP05 性能测试之后，使用 Workflow10 创建 `formal_v002`，验证并引用 EXP001/002 的旧产物及完整 FineWeb Split，仅准备 EXP003。旧目录不改、不删；旧半成品 `EXP003_lfuayo_u` 不作为验收产物。
- 新增交付 `B07_Workflow10_Resume_Formal_Preparation.zip`：`Workflows/Phase_B_Base_Model_Scaling/workflow10_resume_formal_preparation.py`、`Test/test_phase_B/test_phaseb12_formal_resume.py`、`README_Workflow10.md`。不新增依赖，不替换已验收的 Workflow05/08/09，不改变模型 YAML 或训练核心。当前合并版本以文首组合基准记录，尚无最新完整源码包或 commit 可复核。
- 此次更新依据用户贴出的 Workflow10 测试、只读验收、实际续跑及最终 PASS 日志，并沿用上一轮已读取的 `cloud_sync_from_gpuhome_20261126_214043.zip` 证据（该归档止于 v001/DP05）。尚未取得 v002 最终 JSON、报告 ZIP、全部数据文件或最新合并源码；本次不连接服务器、不独立复算远端 SHA256、不重跑测试。最终 PASS 是实际云端日志证据，不是本地报告内容已验收或 GPU 已可正式训练的证明。

### 2. Workflow10 云端测试与真实迁移

| 项目 | 实际结果 |
|---|---|
| Workflow10 专项 | 8 passed，0 failed，0 skipped；7.75s |
| 全量回归 | 229 passed，0 failed，2 skipped，2 warnings；101.57s（231项） |
| 与 P0/P1 版本比较 | 221 → 229 passed；原两项 skip、两项 warning 保持；专项8项已包含于全量，不重复累计 |
| 原生 CUDA BF16 | 两项 skip：test_phaseb04_mixed_precision.py:141/150；2080 Ti 不支持原生 BF16，目标 GPU 补验 |
| DataLoader fork | 原 Phase A test_multiprocess_dataloader 两条 DeprecationWarning；保留跟踪，不归因于 Workflow10 |
| `--check-only` | 244 raw 文件 SHA256、EXP001/002 实际产物、split 身份校验通过；未启动建库 |
| 正式续跑 | `[RESUME] prepare EXP003 only; reuse verified FineWeb split`；无重复准备 EXP001/002，无重复执行完整污染扫描 |
| 统一验收 | 最后一次 raw 244/244 SHA256、EXP001/002/003 `[VERIFIED]`、最终 PASS；final_summary 路径已打印 |

专项8项覆盖：只读检查/重复执行，旧信任锚变化、raw 变化、heldout 变化、Dataset fingerprint 损坏、新 policy 不符、失败不发布 summary、继承 marker 变化。真实长任务中断再恢复未在本轮执行，不把专项测试等同正式长任务重启验收。

实际执行命令（历史证据，已完成，不必重跑）：

```bash
cd /workspace/LLM_From_Scratch_to_Chat
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb12_formal_resume.py -v -ra
uv run --no-sync python -m pytest Test -q -ra
set -o pipefail
uv run --no-sync python -u -m Workflows.Phase_B_Base_Model_Scaling.workflow10_resume_formal_preparation \
  --run-id formal_v002 --check-only 2>&1 | tee workflow10_check_only.log
# 在 tmux formal_resume 中执行：
uv run --no-sync python -u -m Workflows.Phase_B_Base_Model_Scaling.workflow10_resume_formal_preparation \
  --run-id formal_v002 2>&1 | tee -a formal_v002_resume.log
```

### 3. EXP003 正式规模实测与三组数据汇总

- UTC 14:08 创建 `formal_v002/EXP003_sfq4owl0`；14:11 已报告240/240抽样完成、首个10M字符 BPE 候选 vocab=65536、B/token=4.8437、10.80s；最终入选候选和20M试验详情待读取 `tokenizer_trials.json`，不能从第一候选推断最终选中结果。
- UTC 14:40 241/241 编码文件 ready（240 train shards + 1 clean validation），建库完成；UTC 14:46 全局 PASS。自创建 EXP003 工作目录至建库约32分钟，至全局验收约38分钟（分钟级终端时间，不是精确分阶段计时；包含最终验证，不包含此前只读检查和初次迁移校验）。
- Workflow10 默认参数 audit_workers=7、encoding_workers=7、encoding_threads=8、sampling_workers=8、resume_shards=True；本次命令未覆盖这些默认值。7×8 是8片 benchmark 已测最快，未证明全局最优。正式240片没有同规模串行对照，不能宣称全量4.09×，不由38分钟反推 encoding-only 吞吐。
- DP05 实测仍以此前8片 + clean val、471,838,636 tokens 为准：Audit+Dataset 258.024→63.056s，4.092×，减少75.56%；Encoding 223.643→49.029s，4.56×；15个文件哈希一致。DP06 BPE 核心优化暂缓，32片扩展测试可选。

| 指标 | EXP001 | EXP002 | EXP003 |
|---|---:|---:|---:|
| 参数量 | 104,030,976 | 184,830,720 | 560,712,960 |
| Vocab | 6,400 | 65,536 | 65,536 |
| Context | 512 | 2,048 | 2,048 |
| Train docs | 1,398,764 | 4,269,056 | 12,789,760 |
| Train tokens | 350,781,894 | 4,244,519,648 | 12,731,199,336 |
| Usable train tokens | 350,781,440 | 4,244,518,912 | 12,731,197,440 |
| Val docs | 7,254 | 47,700 | 47,700 |
| Val tokens | 1,809,181 | 47,470,115 | 47,460,676 |
| Global batch（候选） | 128 | 256 | 256 |
| Tokens/step | 65,536 | 524,288 | 524,288 |
| Target / planned tokens | 701,562,880 | 3,711,959,040 | 11,219,763,200 |
| Max steps | 10,705 | 7,080 | 21,400 |
| Warmup steps | 535 | 354 | 1,070 |
| Effective epochs（约） | 2.000 | 0.875 | 0.881281 |
| 数据准备 | 串行 | 串行 | 并行 7×8 |
| 最终统一验收 | PASS | PASS | PASS |

实际 train tokens 合计 17,326,500,878（含共享原始文本、独立词表编码，非全局去重规模）；候选累计训练预算 15,633,285,120 tokens。EXP001 预算为可用语料约两遍，EXP002/003 为约20 tokens/parameter 的既定候选预算，均不要求恰好一遍。训练预算尚未冻结；参考模型训练量/许可及严格对标仍需核对。数据准备 PASS 不代表已训练或已达到模型质量目标。

EXP003 日志中的 tokenizer SHA256：`3f7839f3aaf9b793bb59419db918fe73ffdef1bdab0cdf642905f1d8eb3e0a83`。Dataset SHA256、最终 tokenizer 候选、各 split audit 详细值待读取最终报告，不编造。候选静态计划 checkpoint 峰值估算 26,914,222,080 bytes（约25.07 GiB），检查时可用磁盘 120,749,404,160 bytes（约112.46 GiB），`disk_estimate_ok=True`；不代表最终训练节点磁盘/显存已通过。污染检测范围为 reader-filtered 文档的精确 UTF-8 全文哈希，不含近似重复、子串或语义检测。

### 4. 当时归档与迁移门槛（历史快照）

正式运行根目录 `/root/rivermind-data/llm_experiments/formal_preparation/`。`formal_v001` 内实际保留 EXP001 `EXP001_eix_di_l/prepared`、EXP002 `EXP002_4r1qb1d0/prepared`、MiniMind split、`fineweb_split_zsd7fnpd`；`formal_v002` 内 EXP003 `EXP003_sfq4owl0/prepared`、继承 markers、policy、migration_report、shard_cache、final_summary 和轻量 reports ZIP。Workflow10 `finish()` 源码先发布 migration_report、轻量 ZIP，再发布 final_summary；最终日志证明成功分支已返回，但仍须实际检查文件及归档 CRC/内容。

```bash
BASE=/root/rivermind-data/llm_experiments
RUN=$BASE/formal_preparation/formal_v002
ls -lh "$RUN"/*accepted.json "$RUN"/policy.json \
  "$RUN"/migration_report.json "$RUN"/final_summary.json "$RUN"/tokenizers_and_reports.zip
cat "$RUN/final_summary.json"
unzip -t "$RUN/tokenizers_and_reports.zip"
du -sh "$BASE"/* "$BASE"/formal_preparation/formal_v001 "$RUN"
df -h /root/rivermind-data
```

- 归档证据：完整 `formal_v002_resume.log`、`workflow10_check_only.log`、专项与全量测试原始日志（若未持久化则保留用户贴出的记录）、三份 accepted、policy、migration_report、final_summary、tokenizers_and_reports.zip、三组 tokenizer/trials/input/prepared YAML/stats/audit/source_manifest、split_report、raw manifest、既有 DP05 四组 profile 与 CSV/JSON。核对 marker 引用证据的 bytes/SHA256，复核 EXP003 新 Dataset 指纹及选中候选；归档不等于完整数据备份。
- 备份或迁移完整三套 `prepared/dataset`（bin、offsets、meta、全局 indices、_SUCCESS）及 tokenizer、配置、必要 raw 和全部 clean heldout/mini split、旧新 policy 和来源证据；优先保留目录关系与原始证据。旧 `formal_v001` 是新 run 的真实数据依赖，不可仅备份 v002；轻量 `tokenizers_and_reports.zip` 不含大型 Dataset、raw 或 clean 文本。
- 若目标路径变更，保留原始报告与身份，制定明确的路径重绑与 provenance 方案，不能直接篡改旧 policy/marker/sha 或复制后假定通过；在新服务器用现有 Workflow07 等核验实际来源、Tokenizer、Dataset、模型词表/Context 与预算。Workflow10 的历史绝对路径及信任锚约束不是自动跨机器迁移工具。
- 最新合并完整源码 ZIP/commit、证据归档及备份可恢复性确认后再冻结当前源码/数据基准。不要释放当前实例直到备份及迁移可用性验证通过；云平台明确 `/root/rivermind-data` 不随镜像保存，释放实例数据丢失。Shard cache/benchmark 临时目录是否清理需另行核查依赖并确认备份，不盲目删除。

### 5. 下一阶段 B07-B / B08：未开始

先确定正式 GPU（此前讨论 RTX PRO 6000 Blackwell 96GB ×4、A800 80GB ×2/×4；具体型号、数量与价格未冻结）。在目标节点完成环境/驱动/NCCL/拓扑、数据迁移、真实模型 FP32 对照、BF16 原生正确性、SDPA/GQA 实际后端、Micro Batch/显存、DDP 扩展、必要的 compile/通信/优化器对照、独立 torchrun 恢复及真实规模短 Pilot。记录吞吐、显存峰值、数值误差、估算总训练时间及费用，再确定 global batch/accumulation、训练预算、LR/评估/Checkpoint 策略。正式四卡或经确认的替代 DP 规模必须实际验收；不把候选 GPU 性能估算当跑分，不把当前 2080 Ti 的测试替代目标环境。B08 仍 No-Go，Phase C/D/E 未开始。

### 当时验收清单（历史快照，已由文末更新）

- [x] B07-A.1/A.2 环境、真实小语料 Pilot。
- [x] D01–D09 执行层：244 raw、完整 split、三组正式 Tokenizer/Dataset 及实际云端校验（最终报告细节待归档）。
- [x] DP01–DP04 专项正确性（9/9），DP05 真实8片性能及一致性（4.09×），正式 EXP003 应用成功。
- [x] M01 Workflow10 实现与交付；M02 云端专项8/8、全量229 PASS/2 SKIP；M03 真实旧产物校验与继承、只准备 EXP003。
- [x] M04 执行层：三组全局验收 PASS，final_summary 路径已报告（2026-11-26 UTC14:46）。
- [ ] M04 归档层：实际读取 final_summary、migration_report、EXP003 marker/trials、轻量 ZIP 并核对证据与哈希；收集完整日志。
- [ ] 完整源码/数据基准冻结、外部备份、恢复验证、目标节点路径重绑及复验；旧 run 仍需保留。
- [ ] DP04 正式长任务实际中断/恢复专项（可选工程研究）；DP05 32片扩展/重复实验（可选）；DP06 BPE 优化暂缓，均不阻塞当前归档。
- [ ] 许可及参考模型版本/训练预算准确对照；近似污染评估如需要另做，不扩大已有验收声明。
- [ ] B07-B 目标 GPU 全部必要门槛及计划启用的优化通过；2个 native BF16 skip 补验；独立 torchrun 严格恢复/NCCL/真实模型资源与吞吐。
- [ ] B08 正式配置、预算及质量评估协议确认并冻结后才启动 GPT 预训练。

## 2026-11-26 — B07-A.3 证据审查、源码冻结与 B07-B.0（最新）

### 1. 当前唯一基准与证据边界

- 冻结源码：`LLM_From_Scratch_to_Chat_20261126_230626.zip`，5,081,521 bytes，385 ZIP 条目（293 文件），CRC PASS；SHA256 `1107c7794b94809333e6d8daf38e579947bc8ef066b6ab027786da5f49f5f7a4`。取代 203925 + P0/P1 + Workflow10 等分散补丁，不重复应用旧补丁。前次源码审查：126 个 Python AST 通过，P0/P1、Workflow10、专项测试、两个验收脚本、四份笔记均与交付一致，原模型、训练、推理和锁文件未改变。落地 Commit ID `64da3e9` 已记录；源码冻结不等于训练配置冻结。
- 最终证据：`B07_A3_final_evidence_20261126T145820Z.zip`，4,414,230 bytes，70 个文件，CRC PASS；SHA256 `b02025cf424ba1fdebc97996dc1ddac3e0bc277b70440cd5cfca288793356ae4`。已从云端下载并上传审查。建议独立保留原 ZIP，或放入 `Verification_Evidence/B07_A3_Final_Acceptance/`；230626 ZIP 未内嵌原始 Evidence ZIP（已有部分报告），无需为此改变冻结源码。若需 Git 跟踪，注意 `.gitignore` 的 `*.zip`。不要将完整 Dataset 放入源码 ZIP。
- 实际云端 `collect_b07_final_evidence.py` 报告三组 Dataset SHA256 与 tokenizer 均通过，归档 PASS。此次笔记更新重新读取两个 ZIP 并复核内部证据；未重跑 pytest，未读取未上传的大型 bin/raw 文件。229 passed、2 native BF16 skipped、2 既有 fork warnings 来自用户终端日志；Workflow10 8/8 同样来自实际日志。DP 专项9/9、221 回归有归档 XML；不将不同轮次测试相加。
- Final Summary 与三份 v002 Accepted 内容完全相等；v001/v002 EXP001/002 marker 逐字节相同；21 项引用证据与三个正式 tokenizer SHA256、5 项迁移锚点均匹配；内部 `tokenizers_and_reports.zip` CRC PASS；迁移清单中 52 个实际归档文件复算 bytes/SHA256 均一致。244 raw 的实际内容验收依据云端记录，非本次本地读取。
- 前次 Policy 对照 97 项记录中96项匹配；唯一缺失 `Workflows/Phase_B_Base_Model_Scaling/._workflow10_resume_formal_preparation.py` 为 macOS AppleDouble 元数据，不是真实源码。历史 policy 保持原样，不恢复元数据；未来新 policy 过滤 `._*`，旧 Workflow10 严格重跑可能因此拒绝。已完成产物不受影响，不要求重建数据。

### 2. 最终 Tokenizer、Dataset 与污染检测细节

| 实验 | 最终 BPE 字符数 | BPE 耗时(s) | Calibration bytes/token | Train 内重复 | Dataset SHA256 |
|---|---:|---:|---:|---:|---|
| EXP001 | 10,000,000 | 223.003 | 4.528151 | 816 | `830566ea3b97f5f555644735c93e3f1e044336d1f01bed4d74558277f9c1a1a3` |
| EXP002 | 20,000,000 | 19.753 | 4.870639 | 81,905 | `83b47e9592fbb0c568ccec621658ff422029c25d1e8f5b2b56d64ac69af738b6` |
| EXP003 | 20,000,000 | 19.272 | 4.870190 | 700,856 | `f3ec0f2dd43da9e134350179fa52b0e7135e90259a425adb2c07f11d3220197f` |

EXP003 的 10M 候选为 10.803s、4.843726 bytes/token；20M 候选为 19.272s、4.870190 bytes/token，精确 vocab=65536、round-trip 通过，依据校准压缩率选20M。三组 train/val、train/benchmark、val/benchmark 精确全文重合均为0，val/benchmark 内部重复均为0；训练内部重复按既定策略保留。不外推为近似/语义/子串零污染。原三组 token、step 与预算表继续有效，`formal_training_frozen=false`。

### 3. 迁移清单与实际备份边界

清单 `migration_inventory.json` 在最终 Evidence ZIP 根目录，`source_root=/root/rivermind-data/llm_experiments`，333个不同相对路径，共62,157,003,149 bytes（57.89 GiB）。清单不是备份；raw/split 哈希继承已验收报告并检查大小，Dataset/Tokenizer 重新计算哈希。目标端必须实际逐文件重算哈希。

| 类别 | 文件数 | Bytes | GiB（约） |
|---|---:|---:|---:|
| raw | 244 | 24,471,528,657 | 22.7909 |
| dataset | 42 | 35,360,023,685 | 32.9316 |
| split | 7 | 2,313,553,078 | 2.1547 |
| tokenizer | 3 | 8,637,105 | 0.0080 |
| report | 26 | 2,911,509 | 0.0027 |
| accepted | 5 | 349,115 | 0.0003 |
| marker | 6 | 0 | 0.0000 |

同时保留原始 Evidence ZIP 和冻结源码 ZIP（不属于333个数据文件的容量统计）。`formal_v002` 引用 `formal_v001` 的 EXP001/002、split 及信任锚；必须保持相对目录结构及原始 JSON/YAML 内容。迁移清单不含失败尝试、Shard Cache、Benchmark 临时 Dataset；不因此自动删除源端任何数据。目标路径优先保持原路径；若不同，生成独立运行配置和重绑报告，不能就地修改历史报告/指纹。完整持久备份和恢复均未完成，禁止释放当前源实例。

### 4. B07-B.0 当前任务：正式数据备份、断点迁移和完整性验收

用户已确认优先实施此任务，本轮先更新笔记，尚未交付迁移代码。设计原则：独立 Workflow，复用现有指纹函数、标准库及成熟文件传输工具（候选 rsync/SSH），不自研网络协议，不改变核心 Dataset/Trainer，不重新编码。以最终 Evidence 内清单作为可信输入，固定清单哈希；目标端校验路径约束、文件数、总大小及逐文件 SHA256；复制时保留部分文件用于续传，完成校验才发布成功记录。支持重复执行、只读验证、损坏/缺失文件拒绝、断点恢复、目标容量预检；无自动删除源端和无校验覆盖。持久备份优先于 GPU 租用；建议预留至少70 GiB 备份空间（工程余量建议，不含训练 checkpoint）。

候选文件：`Workflows/Phase_B_Base_Model_Scaling/workflow11_migrate_formal_data.py`、`Test/test_phase_B/test_phaseb13_data_migration.py`；最终接口及实现待源码审查后决定。验收要求：合成样例验证中断/重复执行/损坏/缺失/越界路径拒绝；实际333项备份后逐项验证；目标服务器同样验收，验证 Dataset 指纹、Tokenizer、Prepared YAML 路径、读取真实 batch，形成独立迁移报告；任何失败均不得标记迁移 PASS。保留至少一份独立可恢复持久备份，目标节点恢复及验收完成后才考虑释放源实例。

### 5. B07-B 正式实施路线（候选，未实施）

| 阶段 | 工作 | 状态 |
|---|---|---|
| B07-B.0 | 数据备份、迁移及验收工具 | 当前，待实现/实测 |
| B07-B.1 | 230626 训练性能专项 Code Review | 待执行 |
| B07-B.2 | FP32 baseline、BF16 AMP、SDPA/Flash/GQA、优化器及 compile 组合验证 | 待执行 |
| B07-B.3 | Micro Batch/Accumulation/VRAM 调优 | 待执行 |
| B07-B.4 | 1/2/4卡 DDP strong/weak scaling、通信性能 | 待执行 |
| B07-B.5 | 真实 Dataset 短 Pilot、监控、独立 torchrun checkpoint resume 与推理 | 待执行 |
| B07-B.6 | 正式硬件、吞吐/显存、成本、训练与评估配置冻结 | 待执行 |
| B08/B09 | 正式预训练及 Base Model Evaluation | No-Go，依赖前置门槛 |

现有 2080 Ti 适合提前做基础功能测试，native CUDA BF16 两项仍需目标硬件补验。GPU 型号/数量未冻结；现有原生 DDP 优先，不先引入 FSDP/TP/PP、自定义 kernel。保留全 FP32 对照并明确 TF32 状态；训练性能收益以实际测量为准。三组候选训练预算不变。Phase C/D/E 未开始。

### 当前验收清单（唯一最新状态）

- [x] B07-A.1/A.2 环境与真实小语料 Pilot；B07-A.3 三组正式数据统一验收。
- [x] DP01–05 阶段验收、8片4.09×实测及一致性；Workflow10 云端实际续跑；229 PASS/2 SKIP。
- [x] M04 最终 Evidence 云端生成、本地同步及实际报告/归档核验；三组最终 tokenizer/数据指纹已记录。
- [x] 230626 完整源码基准冻结；落地 Commit ID `64da3e9`（`64da3e9907b4525fc76f6d4fea04dffe76c2cd73`），附带打包 `LLM_From_Scratch_to_Chat_20261126_232455.zip`；最终数据身份已确定，正式训练配置未冻结。
- [ ] B07-B.0 迁移工具实现及专项测试（包括中断恢复、损坏拒绝）。
- [ ] 333个文件实际持久备份、逐项大小/SHA256 校验及恢复验证；目标节点迁移、路径绑定、真实 batch 验收；不提前释放源实例。
- [ ] B07-B.1 性能专项审查及必要修复；B07-B.2–B07-B.6 目标 GPU/NCCL/BF16/性能/续训全部必要门槛通过。
- [ ] 许可、参考模型精确版本和训练预算对照、评估协议及正式配置冻结，B08 才 Go。
- [ ] 可选工程研究：DP04 正式长任务中断、DP05 32片复测、DP06 BPE 优化（暂缓）；不阻塞迁移。

## B07-B All-in-One — 当前候选实施（取代此前 B07-B.0–B.6 的独立开发里程碑）

基于 232455：统一 Workflow11 + 验收 YAML + 专项 Test，复用 Workflow01/02/03/04/07；迁移传输用 rsync，保留冻结清单及历史报告原字节。一次性交付，不新增核心训练模块，不要求重复正式数据准备。EXP003 优先有限性能组合，其他模型独立短程验收；实际显存、吞吐、续训、推理和预算/配置均需目标 GPU 实测。详见根目录 `README_Final_Training_Readiness.md`。当前代码为待验收候选，尚未执行持久备份/目标迁移、GPU 验收与人工配置冻结；B08 仍 No-Go。旧阶段记录作为历史证据保留。正式训练预算和 Global Batch 不变；模型架构与数据身份不变。

合并入库记录：Commit `51400d2`（`51400d2a4e8305647fb3e68ba28d171a4f95093b`）；打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。代码已入库，不等于 GPU/迁移验收通过。

## Cleanup & Final Hardening（当前候选，待实际验收）

基于 `LLM_From_Scratch_to_Chat_20261127_000358.zip`，只调整 Workflow02/11、验收 YAML、专项测试及维护文档。历史脚本归档，重复日志仅在校验同字节副本后清理；原 Step00–05、正式预算、依赖锁及冻结证据不变。EXP003 最多两个候选延长复测；真实 Pilot 8 步、暂停 4 步，独立测量预热 2 步。当前仍须执行本地回归、独立备份、目标迁移与 GPU 验收，人工冻结后 B08 才 Go。此前分阶段路线及测试记录为历史，不代表本次验收结果。

本地落地（增量，未执行执行包一键清理）：已手工替换 `workflow02_benchmark_precision.py`、`workflow11_final_training_readiness.py`、`final_training_readiness.yaml`、`test_phaseb13_final_training_readiness.py` 为 Cleanup 加强版。未运行 `01_apply_cleanup.py`（无根目录删重/Archive 归档/整份笔记覆盖）；未改 `.gitignore`。保留既有入库记录：Commit `51400d2` / 记录提交 `82ab9f8` / 打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。B08 仍 No-Go。


## 002240 MacBook 单源维护与 Cleanup（本轮实施范围）

MacBook 是唯一源码维护与发布端；Windows/Linux 同步同一 Git commit 或冻结源码 ZIP，独立建立环境。基于 `20261127_002240`，保留已经手工合入的 Workflow02/11、验收 YAML、25 项专项 Test，不重复旧补丁。根目录重复文件仅在原始 Evidence 同字节校验后删除；历史脚本、README、交付报告按 Archive/Verification_Evidence 归档。`.gitignore` 为 Workflow11 冻结 ZIP 设置例外，`.gitattributes` 保护历史证据字节。旧段落保留历史含义。源码更新不等于验收：本地全量回归、独立持久备份、目标迁移、GPU 集中验收、人工配置冻结均需实际执行，B08 仍 No-Go。


## 2026-11-27 — MacBook Cleanup 回归修正

用户报告：Cleanup PASS，重复执行 ALREADY APPLIED；锁定环境全量 pytest 12 failed / 242 passed / 2 skipped（256 项），其中 Workflow11 25/25 通过。4 项 Workflow10 失败源于下载脚本归档破坏有效依赖；将 `download_formal_corpus.sh` 原样恢复至项目根目录（Workflow08/10 依赖），其他归档保持不变。8 项 DDP/torchrun 超时的根因尚待 macOS 本地通信诊断，不修改训练核心、不跳过失败测试、不宣称验收通过。重新执行完整本地验收前禁止发布，B08 仍 No-Go。

## 2026-11-27：Single-Experiment Readiness（最新决策，优先于旧记录）

- 用户报告 MacBook Cleanup/Repair 后 254 passed、0 failed、2 skipped，002240_repaired 发布成功；011502 内容审查与发布清单一致。本补丁尚需重新执行 MacBook 全量验收与发布。
- MacBook 唯一源码维护发布，Linux 云端唯一 GPU 验收训练端；Windows 不再是验收门槛。
- EXP001（104M）采用方案 A 系统级对比，保持自主模型、Tokenizer、Packing、Muon+AdamW、Global Batch 128、Seed 42、原候选预算。仅实测调整计算效率配置。
- 完整备份和迁移 333 项冻结数据。Workflow11 每次显式指定单一 EXP001/002/003，独立搜索、Pilot、Resume、候选配置及报告；取消 EXP003 优先搜索及三组统一放行。
- 先 EXP001 在 2×RTX 4090 48GB 候选环境验收、人工冻结配置、正式训练、质量和产物验收；用户确认通过才启动 EXP002，之后 EXP003。GPU 环境和改装显存稳定性待验证。
- `PASS_PENDING_MANUAL_FREEZE` 只覆盖当前 selected_experiment，非正式授权；`formal_training_authorized=false`。旧三组执行示例及 Windows 验收要求仅为历史。详见 README_Final_Training_Readiness.md 与本轮执行手册。


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

旧发布版本云端265项测试、333项数据校验及28GiB显存读写通过；确定性短程带追踪诊断通过。本轮为新源码候选，待 MacBook 全量回归发布、Linux 新发布无追踪确定性 A/A2/B、性能/显存/推理、独立备份及人工冻结。`GPU_PASS_BACKUP_REQUIRED` 不放行 B08；保持串行 EXP001→002→003。

## 2026-11-27 — B06.14 / EXP001 云端技术验收通过（历史快照：独立备份前）

- MacBook：`outputs/mac_b0614_20261127T051504Z_78273/local_report.json`；用户终端显示 `LOCAL PASS` 与 `SOURCE RELEASE PASS`，25 个替换、2 个新增文件已应用。新版 pytest 的精确通过/跳过数量尚未提供，不沿用旧版265项作为新版实测数量。
- 正式发布：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip` 及同名 `.release.json`；云端实际部署 `/root/rivermind-data/source_releases/B0614_e79e352a247664b6/LLM_From_Scratch_to_Chat`，发布身份检查 PASS。完整发布 SHA256 和原始 ZIP/receipt 尚未提供本次独立复核；目录名中的哈希前缀不是完整哈希。
- 云端报告：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/readiness_report.json`；用户上传终端日志显示 `GPU_PASS_BACKUP_REQUIRED (B08 NO-GO)`、`strict_repeat=PASS`、`strict_resume=PASS`、`backup_verified=false`、`formal_training_authorized=false`。
- 候选配置：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/EXP001_formal_candidate.yaml`；报告记录 SHA256 `dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710`。候选文件本身尚未提供，正式冻结前须按实际文件及报告核对。

### 历史待验证清单（EXP001，独立备份前）

- [x] B06.14 本地源码更新、锁定环境回归与发布（用户实测终端 PASS）。
- [x] 目标 Linux 发布身份及依赖检查，Workflow11 规定回归与必需 DDP/BF16 验证。
- [x] 333项冻结资产（62157003149 bytes）目标身份复核；此前双卡各28 GiB显存读写 PASS。未证明全部显存或长时间满载绝对稳定。
- [x] EXP001 确定性模式正常训练入口 A/A2/B、原容差严格比较、优化前后短程 Loss、显存余量、推理及候选生成（Workflow11 完整 GPU-only 成功）。
- [ ] 独立持久化备份及恢复/身份验证；不能用同实例数据盘内副本冒充独立备份。不得提前释放实例。
- [ ] 核对真实候选 YAML、发布与完整验收报告、数据/参考版本、评估协议；人工冻结并明确授权后才使用正式训练入口。
- [ ] B08：EXP001 10,705 steps 正式预训练；保存 Checkpoint、日志与训练状态；正式训练尚未启动。
- [ ] B09：模型质量评估与产物验收；用户确认通过才启动 EXP002，再 EXP003。

不要求 Windows 验收，不重复普通模式性能搜索或已经通过的同版本 GPU 技术验收。若配置/源码/环境/硬件拓扑发生影响训练的变化，按影响范围重新验证。GPU-only 状态不可解释为正式放行；不手工篡改原始验收报告。

## 2026-11-27 — 独立备份通过与 EXP001 正式训练启动（历史状态）

证据边界：本节依据用户在本次对话提供的云端终端日志、此前验收笔记及 B08/OpenList 工具源码整理；未连接云服务器独立重跑。最后可见的训练状态为 Step 10，不代表此后实际进度。保留历史 GPU-only 报告及其 `formal_training_authorized=false`，不改写为正式许可。此次仅更新 MacBook 维护侧文档，不修改冻结源码、配置、数据或旧证据。

### 当前验收清单（以最后提供的终端状态为准）

- [x] 三组冻结 Tokenizer / Dataset / 语料准备及 333 项独立归档备份、SHA256 全量回验。
- [x] EXP001 B06.14 原容差 strict_repeat / strict_resume GPU 技术验收（短程）。
- [x] EXP001 正式候选冻结、归档凭证人工接受、正式授权及启动身份检查。
- [x] EXP001 首次训练指标落盘（Step 10，有限 loss、吞吐非零）。
- [ ] Step 500 首次 Validation Loss/PPL；Step 1000 首次 checkpoint；记录真实曲线、两卡利用率、LR、gradient norm、吞吐、显存及异常。
- [ ] EXP001 10705 steps / 701562880 tokens，末步 validation + checkpoint；worker `COMPLETED`、manifest `completed`，最终 `collect` 成功。
- [ ] 最终 checkpoint、Tokenizer、resolved config、manifest、CSV、日志、授权及备份证据独立持久化；检查恢复能力。旧备份仅覆盖冻结数据，不覆盖训练后权重。
- [ ] B09：固定评估文本/任务、参考权重及版本、生成协议、完整评估与系统效率报告；不同 tokenizer 的 token-level PPL 不直接比较；最终质量尚未验收。
- [ ] 用户确认 EXP001 结果后，EXP002 单独进行目标 GPU/配置/严格重复与续训验收、冻结、授权、训练及评估，随后 EXP003。不得继承 EXP001 授权。

详细备份和运行证据见 B07/B08 笔记。当前 RUNNING 不能标记为 B08 完成；不得把短程确定性验收或归档回验替代最终训练质量验收。

合并入库记录：Commit `1991959`（`1991959fce938cc37d3d780e36efda8427068ed6`）；打包 `LLM_From_Scratch_to_Chat_20261127_193546.zip`（SHA256 `65d77bc5f53671d9e8b630291f69d7c62107c844710ba9bf1b4864109a928679`）。笔记已入库，不等于 B08 训练完成。

## 2026-11-27 — D++ Phase C/D 新增验收门槛

| 项目 | 状态 |
|---|---|
| B08 最终 checkpoint / loss / 产物收集 / 独立备份 | 用户报告训练完成；证据待确认 |
| B09 Base Model 质量评估和人工授权 | 待完成 |
| C00–C07 源码候选 | 已交付，用户合并待确认 |
| CPU 合成 SFT mask、身份、梯度、resume | 专项 9 passed，2 skipped |
| 原 Step03/04 回归 | 63 passed |
| 真实 tiktoken 端到端与模板测试 | 容器依赖缺失，2 skipped；目标环境必测 |
| uv lock --check、sync、全量 pytest | 待目标环境执行 |
| NCCL 双卡 BF16/FP32、compile（如启用）、目标拓扑 strict resume | 待云端短程专项测试 |
| 实际 EXP001 Base 加载、数据审计/许可、训练预算 | 待 B09 后确认 |
| D00 Chat 真实 SFT checkpoint / EOS / UTF-8 / 多轮 | CPU 替身初测通过，真实产物待测 |
| 正式 SFT 授权及规模训练 | No-Go，尚未放行 |

不得以本次 CPU 局部回归替代 CUDA 正式验收。建议先运行 `Test/test_phase_C` 再执行原全量测试，真实词表测试不可继续 skip；随后真实小规模 pilot、双卡梯度与断点续训验收，最后才冻结 SFT 正式配置。

合并入库记录：Commit `a080339`（`a080339750f0179ed8ad7894ad3c040a0b0743f0`）；打包 `LLM_From_Scratch_to_Chat_20261127_215433.zip`（SHA256 `e72c6825ba4d31bc53dfcf2386c3edd434aa1f659fa29d17ee2b76e7e09de0f6`）。MacBook 已合并并本地验证（Phase C 11 passed；全量 288 passed、2 skipped）。不等于正式 SFT 授权。

## 2026-11-27 — C01–C07 完整技术验收（当前）

### B08/B09 前置状态（221030 内的归档）

- `Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar` 内含 B09_report.md、native_validation.json、final_checkpoint_backup_receipt.json。记录 EXP001 10705 steps、701562880 tokens、最终 Val Loss 2.3211049747467043 / PPL 10.186924383593347；native validation replay 2.321105341911316 / 10.186928123872168；最终权重备份凭证 `EXP001_FINAL_BACKUP_READBACK_PASS`，本次没有访问远端重新回验。
- B09 状态 `B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`；blind_review.csv 仍需人工评审，不能把自动诊断或合成 SFT pilot 当作质量门槛。不同 tokenizer 的 PPL 不直接比较。正式 SFT 仍未授权。
### 已通过项

MacBook 与 Linux 专项 11/11、全量 CPU 回归 288 passed / 2 skipped，Tiny Overfit PASS；真实 EXP001 Base SHA256 OK，单 GPU FP32、双卡 BF16 DDP、A/B 重复与 A/C 续训、独立评估及 Chat/Streaming 接口均通过。详见 [验收笔记](../Phase_C_SFT/C01_C07_pre_c08_verification.md)。全量中两个 CUDA 专项 skip 仍不是 passed；GPU Pilot 证明当前训练路径可运行，不等于单独补验所有 CUDA 专项。

### 当前 C08 Go / No-Go 清单

- [x] D++ 合并、锁定环境、真实 tokenizer、CPU 专项/回归与 Tiny Overfit（macOS/Linux）。
- [x] EXP001 parent 身份校验、单 GPU FP32、双 GPU BF16 短程 DDP、Repeat/Resume 比较、Assistant 评估、Chat/Streaming 接口（终端日志 PASS）。
- [ ] 归档本次原始报告/配置/日志/生成结果及必要 checkpoint，记录 SHA256，复核实际配置、源码身份及比较证据；完成维护侧阶段性源码冻结及 Git 记录。
- [ ] 完成 B09 盲评和人工 Base 质量确认（既有 B08 最终备份凭证已记录，不误列为完全缺失）。
- [ ] 正式 SFT 语料选型、固定来源/revision、许可证、语言与任务分布、训练/验证划分与污染审计、实际 Token/Mask/Padding 统计；评估大语料 RAM 与长样本过滤。
- [ ] 使用正式数据/目标配置作规模 Pilot，确认显存、吞吐、长程稳定性与预算；确认 LR、batch、steps/epochs、评估与 checkpoint 策略，冻结数据/配置/运行身份。若变更精度、compile、通信或拓扑，重新验收相关数值正确性与恢复。
- [ ] 审查生成质量、明确训练目标、人工签署 C08 授权；正式 SFT 尚未启动，`formal_training_authorized=false`（脚本设计）。
- [ ] C08 完整正式训练与产物独立备份，C09 正式模型评估（后续建议编号）；Phase D 正式 Chat 验收、Phase E 综合评价、Phase F 部署按路线推进。

**决策：技术验收 PASS；进入语料设计/准备 GO；启动正式 C08 NO-GO。** EXP002/003 独立验收，不继承 EXP001 训练许可。本次短程合成数据指标不作为正式训练质量或吞吐结论。
### 证据与归档边界

- 维护源码基准：`LLM_From_Scratch_to_Chat_20261127_221030.zip`，SHA256 `99ecf008c3416c69853de067b4ff0fe51888a2bfec9bf3006687e4adeb3f3a9a`；随后合并 `C01_C07_workflow_221030_patch.zip`，用户已执行模块入口。尚无包含后续笔记与脚本的完整新快照或新 Git commit，不编造发布身份。
- MacBook：`Verification_Evidence/C_PreC08/20261127T141818_827379Z/report.json`。
- Linux local：`/root/LLM_From_Scratch_to_Chat/Verification_Evidence/C_PreC08/20261127T142458_787278Z/report.json`。
- Linux full：`/root/rivermind-data/sft_verification/C_PreC08/20261127T143411_077434Z/report.json`，同目录保存阶段日志、JUnit XML、tiny、real/assets、pilot.yaml、训练 CSV、checkpoint、assistant_eval.json 和 chat_generation.json 等。验收脚本最终状态已从用户终端日志确认；原始报告、配置、Checkpoint、生成内容尚未独立取得并复核，证据包下载和独立归档未确认。
- 本次文档更新不执行新训练、不修改冻结 B0614 发布、模型资产、历史验收报告或任何 Python/YAML；仅基于已上传的 221030 归档、工作流补丁源码与用户终端日志整理。

## 2026-11-27 — C08 精简正式训练准备（当前执行方案）

用户明确要求尽快进入单组正式 SFT，不再展开多个独立实验或重复已完成的技术验收。以 [C08 正式训练实施说明](../Phase_C_SFT/C08_formal_sft_training.md) 为当前执行依据，原规模 Pilot 计划仅作为历史记录。采用固定 revision 的 MiniMind2 `sft_mini_512.jsonl`；保留 D++ 与真实 EXP001 Base/Tokenizer，默认 BF16+DDP+compile+deterministic、AdamW、LR 5e-5、global batch 64、约 1 遍数据。实际 max_steps 由有效训练样本计算。正式训练首 20 步即计入同一任务，正常则严格续训，无独立 Performance Pilot。

- [x] 用户报告已合并 C01–C07 GPU PASS 更新笔记；既往技术验收保持有效。
- [x] 新增正式数据准备/配置生成/前置检查 workflow、策略模板、专项测试；方案 C 已合并同步。
- [x] 云端 `prepare` 与操作者 `check --reviewed` → `C08_READY_FOR_FIRST20`。
- [x] 正式首 20 步完成；**决策：不重做数据，从 step 20 续训**。
- [ ] 续训至 18262；异常时针对性修复，不跨配置恢复。
- [ ] 最终 SFT checkpoint 独立备份及 C09；Phase D/E/F 后续执行。

详见文末「C08 云端落地与方案 C 决策」；EXP002/003 不自动继承授权。


## C08 方案 C — 首20步阶段验收（历史）

- [x] 交付侧测试替身单次编码、旧新 Dataset 字节一致、失败不发布；Phase C 17 passed / 3 skipped。
- [x] MacBook 合并方案 C 补丁并同步云端；本地 `test_phasec02_formal_sft` 9 passed（锁定环境）。
- [x] 云端正式 `prepare` + `check --reviewed`（操作者确认）；`C08_READY_FOR_FIRST20`。
- [x] 正式首 20 步运行确认，`checkpoint_step_20.pt` 已保存。
- [ ] 从 step 20 严格续训至 `max_steps=18262`；完成后独立备份并进入 C09。
- [ ] （可选旁路）另开目录用方案 C 重出准备证据/吞吐记录；**不覆盖** formal_001 已用 Dataset。C01–C07 历史 GPU 技术验收不需整套重跑。

## 2026-11-27 — C08 云端落地与方案 C 决策（最新）

- 正式数据与授权已完成；首 20 步 PASS 后空闲。
- **决策：不重做当前数据；续训 formal_001。** 方案 C 供以后新数据准备使用，对当前续训无破坏性影响。
- EXP002/003 仍独立验收，不自动继承本次授权。

## 2026-11-28 — Phase D C-Lite 候选验收清单（历史）

- [x] D01 独立 Chat 分层、共享模板/加载/生成接口，Step00–06 不变。
- [x] D02 CLI Messages、System、Reset、失败轮次不提交。
- [x] D03 完整轮次裁剪、system 保留、边界/非法历史拒绝。
- [x] D04 请求级采样、固定 seed 一致性、UTF-8 与流关闭。
- [x] D05 21 项新增 CPU 测试及 Phase C 回归，38 passed / 3 skipped；一键验收入口本次真实执行。
- [ ] MacBook 已锁环境运行一键验收，补齐真实 tokenizer 测试；记录新 commit/源码快照（当前未合并确认）。
- [ ] C08 正式续训完成至 18262、最终权重身份及独立备份。
- [ ] D06/C09 联合验收：独立评估目录加载最终 SFT checkpoint；固定历史及连续多轮生成、人工质量审核；C09 Assistant Loss/PPL 与模型对照独立完成。
- [ ] Phase E 综合能力与性能评估、Phase F API/Web 部署。

决策：本地功能候选 GO；真实正式模型验收 PENDING。不要将本次 Step07 更新覆盖到冻结的 formal_001 训练工作树；旧 C08 source_digest 会变化。

## 2026-11-28 — 唯一当前执行清单（EXP001）

- [x] B08 正式 Base 训练、B09 自动评估及 Base 权重异地备份；操作者已批准进入 C08（历史盲评评分证据仍不齐全）。
- [x] C01–C07 技术验收、C08 正式数据和配置、人工 `check --reviewed`。
- [x] 首20步检查后同一 `formal_001` 续训至18262；不重做正式 Dataset。
- [x] 最终 SFT 云端本地副本六项 SHA256 回验及独立 TAR 本地归档凭证（九项内容）。
- [x] D01–D05 C-Lite MacBook 41/41、Tiny 模型三案例接口 smoke。
- [x] OpenList 已恢复；旧归档333项/63分卷及 Base 最终 TAR 的历史回读记录复用成功。
- [ ] 夸克增量备份最终 `EXP001_INCREMENTAL_READBACK_PASS`，检查 `receipt.json`、`remote_audit.json`、`restore_catalog.json`、`backup_plan.json` 范围/排除；确认最终权重、Tokenizer、配置、数据和源码均有可恢复映射。默认复用旧回读证据，不是全部旧分卷重新下载。
- [ ] 检查 `source_identity.json` 的 `matches_training_plan`；若不匹配，保留当前快照，另找并核验真实 C08 源码版本，不能回填计划指纹。归档至持久磁盘并独立保存；确认备份后才更新原云端目录。
- [ ] C09.02：最终 18262 checkpoint、全量5668条验证样本、FP32 Assistant NLL/PPL，核对权重/Tokenizer/数据/模板身份。
- [ ] D06：正式权重加载、真实固定历史和连续多轮、Streaming/Reset/上下文边界；归档运行结果（接口 PASS 不等于质量 PASS）。
- [ ] C09.03/D06：共用固定生成评估，人工审核基础对话、指令、知识/推理、多轮、重复/乱码/空响应及局限性；记录操作者结论。
- [ ] Phase E 综合评估；Phase F 部署；EXP002/003 独立验收及授权。

**当前决策：** C08 训练已结束；C09/D06 未通过，当前先完成异地备份。历史授权不要求重跑，不允许用新 Step07 的源码指纹冒充旧 plan。证据及命令详见 [C09](../Phase_C_SFT/C09_sft_evaluation.md)。


## 最新本地准备与云端待验收

- [x] C09/D06 24案例协议、联合入口和本地候选专项6/6。
- [ ] MacBook 合并后47项回归（预期，不是实测）。
- [ ] 夸克增量回验、C08真实训练源码身份、冻结归档。
- [ ] C09.02 全量 FP32 Assistant 定量结果（可在冻结云端目录使用 /tmp 并行执行）。
- [ ] 同步最新云端源码并运行 workflow02 一次，保存全部生成与技术报告。
- [ ] C09/D06 逐轮人工评分与放行。
- [x] E00、F00 设计交付；E01–E06 / F01–F04 实施及验收仍待执行。


## Phase F — C-Lite+ 最新验收清单

- [x] F00 选定 C-Lite+；架构、模块、协议、安全边界与实施契约设计已交付。
- [ ] F01：独立环境及依赖锁、真实 token/finish 元数据与取消扩展、旧接口回归。
- [ ] F01：CPU N=1/2 模拟队列与取消/超时/异常/关闭、Tiny GPT；等待容量与 lease 释放验证。
- [ ] F01：真实单卡正式模型加载/预热/生成、再双卡副本独立及并发验证；不等同于已证明加速。
- [ ] F02：OpenAI 风格子集的 JSON/SSE/认证/错误/断连/慢客户端与 readiness 验收。
- [ ] F03：同源 Web UI 单/多轮、UTF-8、Reset/Stop、错误回滚和 HTML 注入防护。
- [ ] F04：C09/D06 与 E06 质量结论、单/双卡私有部署、并发与性能、重启及完整证据；E05 与 F04 指标分开，性能测试不与备份/训练并行。

详细 ID 与证据见 [F01–F04 实施契约](../Phase_F_Deployment/F01_F04_implementation_contract.md)。以上为新设计待办，不将历史测试或候选方案视作新功能通过。

## 2026-11-28 C-Lite+ 实施候选最新待办（替代上方 F 设计期清单）

- [x] F01–F04 代码候选、接口与独立依赖版本清单交付；25/25 新增 CPU 测试。
- [x] 联合 CPU 实测124通过、15跳过；HTTP socket FakeWorker 断连、benchmark 功能验证、JS 语法。
- [ ] MacBook 独立 Serving 环境安装及实际 `uv pip check`、139项完整 CPU 回归；检查 tiktoken skip 消除。
- [ ] 浏览器实际 UI 交互（交付容器 Chromium 被管理员策略阻止）。
- [ ] 夸克最终回验、历史训练源码身份/归档、最新维护源码同步；C09/D06 与 E06 放行。
- [ ] 正式 GPU 单/双 Worker smoke、实际 HTTP 并发/取消/重启、长期资源稳定、F04 性能及私有服务验收。

合并入库记录：Commit `6185b65`（`6185b650d1192079dc277d6a1e46e9273f5508de`）；打包 `LLM_From_Scratch_to_Chat_20261128_143923.zip`（13,078,515 bytes，620 条目，CRC PASS；SHA256 `b92a76615659aed98cc83d8296b9aacaa7afc43ec1d9b57353a9fea00353786e`）。含 D-Lite-V Universal 评估候选、本地验收笔记与 CPU 证据；不含 1.2G SFT 最终备份 tar；不等于正式 GPU/外部依赖接口/质量放行或夸克增量备份 PASS。
