# LLM From Scratch to Chat — Project Roadmap

## 2026-12-01 — Stage00–07 Cloud Technical Acceptance Closeout

**状态：`CLOUD_TECHNICAL_ACCEPTANCE_PASS` / `CLOUD_FINAL_INDEPENDENT_EVIDENCE_PASS`**

- 云端验收基准 `LLM_From_Scratch_to_Chat_20261130_182413.zip`，commit `e134f42c611e69ebb89d93e981450927c48d5dab`。
- GPU00–11 完成；666 passed / 0 failed / 0 skipped；两轮35个最终子任务 PASS。
- Native DDP FP32/BF16、NCCL、真实预训练/Resume、SFT、EXP001 历史正式权重兼容及单/双卡 Serving 通过。
- E01 原网络失败保留，使用历史离线缓存恢复，E00–E06 完整通过。四模型784道题记录、960次推理测量。
- 两轮归档内部证据113/113及46/46校验通过；19项资产哈希记录一致。
- 详细报告：[Final Acceptance Report](../../Verification_Evidence/Stage07_Cloud_Acceptance_20261201/Final_Acceptance_Report.md)。
- 本轮只归档证据与文档；原生产源码、测试、依赖及配置保持不变。
- 技术验收不等于质量门槛或生产 SLA；正式训练和生产 Serving 均未授权。
- 后续：最终归档快照回读，EXP002 独立准备与授权，不启动 EXP003。

---

## 2026-11-30 — Stage07 Minimal Refactor / Cache Only

**状态：`STAGE07_LOCAL_PASS_GPU_PENDING`**

- Stage00–06 已完成本地冻结。
- Stage07 最终选择 Cache Only。
- 保留 functools.cache 与 codecs.iterdecode。
- 在线 Chat 不使用 encode_batch，不引入自适应阈值。
- 离线数据准备的批量编码不变。
- 最终全量回归：664 passed / 0 failed / 2 CUDA skipped。
- 最终跨版本精确比较：53/53 PASS。
- 真实 Evaluation JSON 报告字节一致。
- 五组性能测试语义一致，在线批量编码调用为0。
- 10、50、100轮历史分别加速2.2331x、3.8841x、4.4046x。
- 最终生产源码329行，无新增模块或依赖。
- 源码审计完成：6个预期修改，560个不变。
- 冻结资产14/14、历史证据46/46 PASS。
- Stage07 保留13份验收日志。
- 待 Git Commit 与独立 Snapshot 核验。
- Stage00–07 全部本地冻结后进入云端技术验收。
- EXP001 历史资产不变，EXP002/003 不自动授权。

---


## 2026-11-30 — Stage06 Minimal Refactor A–H

**状态：`STAGE06_LOCAL_PASS_GPU_PENDING`**

- Stage00–05 已完成本地冻结。
- Stage06 已完成实施、全量回归、真实权重跨版本验证及最终源码审计。
- Stage06 专项测试 74/74 PASS。
- 全项目 625 collected / 623 passed / 0 failed / 2 CUDA skipped。
- 数据文件逐字节比较 20/20 PASS。
- 训练及 Resume 精确比较 8/8 PASS。
- 真实 Assistant Evaluation 精确一致。
- 历史冻结资产 14/14 PASS，历史证据 40/40 PASS。
- 当前仅待文档归档、Git Commit 和独立 Snapshot 核验。
- 通过后进入 Stage07 Chat Engine 最小化重构审查。
- 云端 GPU 验收及历史正式权重兼容性仍待完成。
- EXP001 历史成果保持冻结，EXP002/003 不自动授权。

---


## 2026-11-30 — Stage05 Minimal Refactor A–G

**状态：`STAGE05_LOCAL_PASS_GPU_PENDING`**

### 1. 实施基准

- Snapshot: LLM_From_Scratch_to_Chat_20261130_140659.zip
- Commit: 6332fbd068f8c703fd2e4896d04b92e75a0449ee
- Tree: 3714a2f634a0e42f48e10960425b29dee865d7d6
- Patch: Stage05_Minimal_Refactor_20261130.zip
- MacBook 为唯一源码维护端。
- 本次记录编制时，Git Commit 和新 Snapshot 尚待完成。

### 2. 设计原则

- Minimal Refactor + Correctness Hardening。
- 保留六文件 Inference Engine 架构。
- 保留唯一自回归 Generation Loop。
- 保留自研 Prefill、Decode、Static KV Cache。
- 保留 Single Prefill、Cache Replication、Batch Generation。
- 保留 Python codecs UTF-8 增量解码。
- 不引入 Transformers Generation、vLLM 或新依赖。
- Step01 仅允许增加 tiktoken 原生 decode_batch 薄封装。

### 3. A–G 实施内容

| 项目 | 实施内容 |
|---|---|
| A | Sampling 数值正确性、索引及参数校验 |
| B | Generation、Prefill、Decode 输入保护 |
| C | Checkpoint Tokenizer Identity 和 Weight Tying 校验 |
| D | 单样本与批量文本生成逻辑复用 |
| E | 五个真实推理 Workflow 路径及身份适配 |
| F | 回归测试、跨版本验证及验收证据 |
| G | tiktoken 原生 Batch Decode |

### 4. 修改范围

- 生产源码：4 个文件。
- 测试源码：2 个文件。
- Verification Workflow：5 个文件。
- 共修改 11 个文件，新增 317 行、删除 89 行。
- 生产源码净增加 51 行，其中 Step01 增加 4 行。
- Step05 从 665 行增加至 712 行。
- 新增 41 个测试用例。
- 新增模块、删除模块、新增依赖均为 0。
- Tokenizer 词表、BPE 算法、序列化及指纹保持不变。
- Checkpoint Schema 和正式实验配置保持不变。

### 5. MacBook 本地验收

| 验收内容 | 结果 |
|---|---|
| Tokenizer / Inference 专项 | 93/93 PASS |
| Phase A/B/C | 472 passed, 2 CUDA skipped |
| Phase D/E | 74 passed |
| Phase F | 26 passed |
| 全阶段回归 | 574 collected, 572 passed, 0 failed, 2 skipped |
| 容器 Token 跨版本比较 | 40/40 EXACT PASS |
| MacBook 跨版本推理 | 113/113 EXACT PASS |
| 真实 Checkpoint 身份 | 4/4 PASS |
| Workflow01 Loading | 19/19 PASS |
| Workflow02 Generation / Cache | 15/15 PASS |
| Workflow03 Streaming | 13/13 PASS |
| Workflow04 Batch Generation / Decode | 19/19 PASS |
| Workflow05 Quality Evaluation | 10/10 PASS |
| 真实 Workflow 合计 | 76/76 PASS |

### 6. 真实模型复验

- PyTorch 2.15.0，CPU，FP32。
- Model Parameters: 139584。
- Vocabulary Size: 1024。
- Context Length: 128。
- Checkpoint: step 50 / 100 / 150 / 200。
- 复用 outputs/verification/step04/v20261130140118。
- 复用 outputs/verification/step02/v20261130。
- 评估版本: v20261130153415。

| Step | Validation Loss | PPL |
|---:|---:|---:|
| 50 | 5.597824 | 269.838638 |
| 100 | 5.065862 | 158.517015 |
| 150 | 4.870821 | 130.428010 |
| 200 | 4.797224 | 121.173536 |

- 96 组生成结果完整，验证指标与训练历史一致。
- Cache / Full Forward 的最大 Logits 绝对误差为 2.3841858e-06。
- 原生 Batch Decode 与逐行解码文本完全一致。
- Streaming、提前关闭、独立 EOS 和窗口溢出均通过。
- 原始 Tokenizer、Dataset、Checkpoint 和训练历史未改变。

### 7. CPU 性能诊断

- No Cache: 2216.91 tokens/s。
- KV Cache: 4130.88 tokens/s。
- KV Cache 端到端加速: 1.863x。
- Batch Size=8, Batch / Cache: 25031.68 aggregate tokens/s。
- 相对 Serial / Cache 加速: 5.996x。
- 以上仅为本地小模型推理诊断，不代表 GPU 正式模型性能。
- tiktoken 原生 Batch Decode 独立性能收益尚未测量。

### 8. 源码与证据保护

- 最终源码身份: 11/11 PASS。
- 历史冻结资产: 14/14 PASS。
- Stage04 历史证据: 16/16 PASS。
- Post-Freeze 历史证据: 9/9 PASS。
- Stage05 验收日志: 10/10 PASS。
- 新评估报告: 4/4 PASS。
- 意外源码修改: 0。
- 证据目录: Verification_Evidence/Stage05/。
- Stage05 不再主动修改生产源码。

### 9. 后续边界

- CUDA/NCCL 验收仍待云端完成。
- EXP001 历史正式权重兼容性仍待独立验证。
- EXP001 历史正式成果保持冻结。
- EXP002 / EXP003 尚未授权启动正式训练。
- Stage05 完成本地冻结后进入 Stage06 独立设计审查。

---


## 2026-11-30 — Stage02/04 Post-Freeze Correctness

**状态：`POST_FREEZE_LOCAL_PASS_GPU_PENDING`**

本节记录 113923 冻结版本之后的局部正确性修复，
不重新开启 Stage00–04 架构重构。

### 实施基准

- Snapshot：LLM_From_Scratch_to_Chat_20261130_113923.zip
- Base Commit：54ceea9149030fc91b6ff761a94cc8dc719040b2
- Patch：Stage02_Stage04_Post_Freeze_Correctness_Patch_v2_20261130
- 仅修改四个项目文件：两个生产源码、两个测试文件。
- 149 insertions，25 deletions。
- 无新增依赖，保留原有文件权限。

### 正确性修复

- Step02：拒绝非法 Shuffle Sample ID、
  非法 Sample Index 文档位置和反向文档范围；
  增加整数 dtype 与数组维度检查。
- 保留 Memmap、索引格式、Dataset Fingerprint、
  Cyclic Sampler 和 data08 并行编码。
- Step04：复用 run_on_main 传播 Rank 0 验证
  Loader 初始化异常；Loader 仍只保留在 Rank 0。
- 保留 build_dataloaders 原有调用接口。
- 不修改 BaseTrainer、Checkpoint Schema、
  模型架构、优化器算法及正式实验配置。
- SFT 入口类似的初始化风险留待 Stage06 独立审查。

### MacBook 最终技术验收

| 项目 | 结果 |
|---|---|
| 专项测试 | 55/55 PASS |
| 新增测试 | 18/18 PASS |
| Phase A/B/C | 431 passed, 2 CUDA skipped |
| Phase D/E | 74 passed |
| Phase F | 26 passed |
| 全阶段回归 | 531 passed, 0 failed, 2 skipped |
| Trainer/SFT 跨版本 | 6/6 EXACT PASS |
| Pretraining Entry 跨版本 | 6/6 EXACT PASS |
| 真实语料 Workflow | 10/10 PASS |
| 最终源码身份 | 4/4 PASS |
| 历史冻结资产 | 14/14 PASS |
| Checkpoint SHA256 回验 | 4/4 PASS |
| 意外文件变更 | 0 |

Python 3.12.13，PyTorch 2.15.0。
Training、Evaluation、Serving 三套独立环境验收。

### 真实 WikiText 复验

- CPU FP32，139584 参数，词表 1024，上下文 128。
- Effective Batch 8，200/200 steps，204800 tokens。
- Validation Loss：6.932615 → 4.797224。
- Final PPL：121.173536。
- Final Train Loss：4.7184。
- Final Grad Norm：0.7607。
- 与 113923 基准在日志显示精度下完全一致。
- 四个 Checkpoint 成功重新加载。
- 原始 Dataset 和 Tokenizer 指纹保持不变。
- Workflow 10/10 PASS，耗时 4.74s。

验证输出：
`outputs/verification/step04/v20261130140118`

最终 Checkpoint SHA256：
`766b1b9230ab9716e2f024bf7b54b672b8920a8bc8ef545119f0dc7231d467e7`

### 验收边界

- MacBook 本地技术验收通过。
- 本记录编制时 Git Commit 与新快照待完成。
- CPU 精确一致性不替代 CUDA/NCCL 验收。
- 历史正式 Base/SFT 权重兼容性仍待独立验收。
- EXP001 历史正式结果及冻结资产保持不变。
- 不构成 EXP002/EXP003 正式训练授权。
- 不将验证权重本体纳入 Git。

证据目录：
`Verification_Evidence/Post_Freeze_Correctness/`

---


## 2026-11-30 — Stage04 最终本地技术验收
**状态：`STAGE04_LOCAL_PASS_GPU_PENDING`**

本节为 Stage04 最新技术验收结论，优先于下方历史候选状态。
历史正式实验及其冻结验收记录保持不变。

### 最终实施

- Stage04 Unified Minimal Refactor v2（A–J）。
- DDP Only：移除 DeviceMesh 和三维并行规划。
- Pretraining/SFT 共享 BaseTrainer 及训练基础设施。
- 保留各自 Loss 语义和优化器算法。
- Rank 0 故障注入测试适配完成。
- 恢复三个历史 YAML 的 use_manifest: false；
  Config Loader 仅接受并移除该废弃字段，不恢复旧功能。
- 三个 Evaluation Profile 原始身份保持不变。
- 不新增依赖，不改变模型架构或训练超参数。

### MacBook 最终验收

| 项目 | 结果 |
|---|---|
| Phase A/B/C | 413 passed, 2 CUDA skipped |
| Phase D/E | 74 passed |
| Phase F | 26 passed |
| 全阶段合计 | 513 passed, 0 failed, 2 skipped |
| 历史配置专项 | 17/17 PASS（已包含在全量测试中） |
| 跨版本 CPU Checkpoint | 6/6 EXACT PASS |
| 真实语料预训练 | 10/10 PASS |
| 最终源码身份 | 38/38 PASS |
| 意外源码变更 | 0 |

Python 3.12.13；PyTorch 2.15.0。
Training、Evaluation、Serving 三套独立虚拟环境验收。

### 验收边界

- MacBook 本地技术验收通过。
- Git Commit 和源码快照冻结待完成。
- 云端 CUDA/NCCL 及历史正式 Base/SFT 权重兼容性待验收。
- CPU 小模型跨版本结果不替代真实多 GPU 验证。
- EXP001 历史正式结果不变。
- 不构成 EXP002/EXP003 正式训练授权。

证据目录：`Verification_Evidence/Stage04/`。

---


> **2026-11-30 Stage04 候选设计更新：** 现行维护路径改为 DDP Only，移除 DeviceMesh 与三维并行规划。旧拓扑字段仅保留在历史配置/Checkpoint 兼容协议，TP/PP/FSDP/ZeRO 不可执行。验证入口改为 `python -m Workflows.Phase_B_Base_Model_Scaling.workflow00_verify_ddp_runtime --device cpu`（多进程使用 torchrun）。引入共享 BaseTrainer，保留 Pretraining/SFT 独立 train_step。以下历史设计与验收结论不覆盖、不重跑；新候选仍待 MacBook/GPU 验收。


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

详见 [最终结项记录](../EXP001_Closeout.md) 与 [正式实验报告](../EXP001_Final_Report.md)。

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

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> **2026-11-28 — C-Lite+ 实现候选已交付：** F01–F04 部署代码、兼容生成接口、单/多设备 WorkerPool、JSON/SSE API、静态 Web UI、独立依赖版本清单、3个 Workflow 已实现。交付侧 F 专项25/25；联合 CPU 124 passed / 15 skipped（均缺 tiktoken），实际 HTTP FakeWorker smoke/benchmark 功能通过，浏览器受容器策略阻止、真实 GPU/正式权重/质量/性能尚待验收。`F_CPU_CANDIDATE_SKIPS_PENDING`。Step05/07 两文件扩展，Step00–04/06、正式配置、协议和原训练 lock 不变。夸克最终回验与历史训练源码身份确认前不覆盖云端训练目录。详见 [F01–F04 实际实现记录](../Phase_F_Deployment/F01_F04_implementation_and_verification.md)。


> **历史设计决策（2026-11-28，以下为设计交付时状态）：** 用户已确认合并 `EXP001_C09_D06_Phase_E_F_All_In_One_111133.zip`，并选定 **C-Lite+ Serving**（单 ASGI 进程、每设备一个完整模型副本、可配置单/多 GPU WorkerPool、有界 FIFO、OpenAI 风格 API）。Phase D C-Lite 不改名；F00 设计已定，F01–F04 尚未实施/验收。C09/D06 及 E01–E06 当前验收口径不变；未获得新的实际测试或夸克最终回验证据。见 [F00](../Phase_F_Deployment/F00_overview.md) 与 [F01–F04 实施契约](../Phase_F_Deployment/F01_F04_implementation_contract.md)。

> **2026-11-28 联合准备更新：** 已交付 C09/D06 固定24案例（29计划回答轮次）与一次性 `workflow02_c09_d06_joint`、Phase E/F 设计。CPU 新专项6/6，合并 Phase C+D 44 passed / 3 skipped（交付环境无 tiktoken；MacBook 预期47/47，尚未实际运行）。本地准备不等于正式模型验收；夸克增量备份、历史源码身份、C09.02、D06/C09人工审核继续待实测。正式入口及评分见 [D06/C09 联合验收](../Phase_D_Chat_Pipeline/D06_C09_joint_acceptance.md)。


> **最新状态（2026-11-28，基于 `LLM_From_Scratch_to_Chat_20261128_111133.zip` 及最新云端终端报告）：** EXP001 Base 10705/10705、SFT `formal_001` 18262/18262 均已完成训练；SFT 最终权重云端本地归档及复制校验通过，夸克增量备份正在执行（旧333项冻结数据、63个分卷及 Base 归档已复用历史回读证据，新增资产尚未确认 PASS）。MacBook D01–D05 已通过 Phase C+D 41/41，Tiny Model 接口 smoke 通过；C09 全量 Assistant 评估、D06 正式模型集成及联合人工质量审核待执行。当前维护快照 SHA256 `83c11490a3a4f1c00de480ebadda539442c6d55a1f43167401da15e83c2d9c14`，记录 Git HEAD `fafe6a7`、工作树14条未提交状态，非干净 Git 发布。历史 B0614 训练版本、formal_001 数据/配置/权重不变。先完成外部备份与源码身份核对，再归档历史训练版本并在原工作目录继续开发；不永久维护两套目录，不重跑旧 run 的 prepare/check 或训练。EXP002/003 不自动继承授权。以下旧记录为历史快照，以本段及最新追加记录为准。

> **历史版本记录（保留原文；不得作为当前待办）：**

> **最新状态（2026-11-28，Phase D C-Lite 候选交付）：** 维护基准为 `LLM_From_Scratch_to_Chat_20261128_101351.zip`（SHA256 `1199d6b2730447f6466fd083ecc1fe357b0d3de0ea036267a0c3d6cb68d2a12b`）。EXP001-SFT 最近确认 20/18262 步、首段通过并获操作者授权；尚无后续训练完成证据。Phase D 在本地并行开发，D01–D05 CPU 功能候选已验收（38 passed / 3 skipped，含 Phase C 回归）；MacBook 实际合并/真实 tokenizer 验收、D06 正式模型集成与 C09 质量审核待执行。**保持云端训练源码冻结**：C08 `source_digest()` 包含全部 Step 目录，Step07 更新也会改变旧 Training Plan 的源码身份。不要覆盖正在使用的训练目录，不重跑旧 run 的 prepare/check，不改变正式数据、YAML 或 resume 配置。旧记录均为历史快照。


> **当前执行方案（2026-11-27，最新）：** EXP001-SFT `formal_001` 已完成正式数据准备与 `check --reviewed`；正式训练已跑完首 20/18262 步并保存 checkpoint。方案 C（单次并行编码）补丁已合并并同步云端，**决定不重做当前数据**，从 step 20 严格续训。以后新数据准备用方案 C；EXP002/003 不自动继承授权。无独立 Performance Pilot；不修改冻结 B0614。

> **当前状态（2026-11-27，以最新证据为准）：** EXP001 B08 完成；B09 自动评估与最终权重备份有归档，操作者已对 C08 授权确认。Phase C 技术验收与 C08 首 20 步通过；全量 SFT 续训待执行。方案 C 不影响当前续训，供后续数据准备使用。以下旧状态与待办保留为历史快照。

> **下列旧状态说明为历史记录，不是当前执行门槛。**

> **2026-11-27 最新补充（D++ 候选交付）：** 用户报告 EXP001 正式预训练已完成；此前 RUNNING/Step10 是历史最后日志。B08 最终产物、备份、B09 质量评估和人工确认仍待证据。Phase C/D 最小代码候选已交付，非正式 SFT 授权；EXP002/003 仍需独立验收。

> **当前状态（2026-11-27）：** EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式预训练已完成（用户报告；原 Step 10/10705 为历史最后日志，最终证据待确认）；EXP002/003 尚未单独验收放行。 历史段落及旧待办仅为当时快照，以本文件末尾最新记录为准。

> 历史 B07-A.3 冻结基准：`LLM_From_Scratch_to_Chat_20261126_230626.zip`。B07-A.3 落地 Commit `64da3e9` 仍有效；B07-B All-in-One 落地提交 Commit ID `51400d2`（`51400d2a4e8305647fb3e68ba28d171a4f95093b`）；附带打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（含合并后笔记与证据目录；SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。（历史记录）
> 当前正式运行发布基准：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip`；EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式预训练已完成（用户报告；原 Step 10/10705 为历史最后日志，最终证据待确认）；EXP002/003 尚未单独验收放行。
> 历史记录保留为当时快照；最新状态以文首及文末 C01–C07 技术验收记录为准，旧待办和硬件计划不再是当前执行要求。
> 更新日期：2026-11-28
> 文档定位：项目级开发总纲，记录最终目标、Phase A–E 的职责、设计逻辑、阶段之间的因果关系及验收条件。
> 路线参考：Stanford CS336、MiniMind2、sh-lee/nanochat-d12-base；以独立实现、理解原理和可验证的实验为主，而非追求复刻生产级系统。

## 1. 项目的最终目标

### 1.1 总体目标

从原始文本语料出发，独立设计和实现一套模块化、可训练、可评估、可复现、可进行多轮对话的 decoder-only GPT 系统，完整理解从 Raw Corpus 到 Chat Model 的生命周期。

项目不仅要回答“如何写出一个 GPT”，还要回答：

1. 文本如何转换为模型可以处理的训练数据？
2. Transformer 如何计算下一 Token 的概率，并通过预训练学习语言规律？
3. 如何在有限硬件上训练出具备实际语言能力的 Base Model？
4. 如何将文本续写能力转化为指令遵循与对话能力？
5. 如何把训练完成的模型组织成可使用的对话系统，并客观判断其能力与局限？

### 1.2 最终交付物

- 一套共享、可扩展的核心实现：语料、Tokenizer、Data Pipeline、GPT、训练、推理、SFT 和 Chat Pipeline。
- 可复现的 Base Model 与 Chat Model 训练实验：明确语料、词表、配置、训练预算、版本及 Checkpoint 身份。
- 一个可进行单轮和多轮文本对话的最小 Chat 系统，支持流式输出与基本上下文管理。
- 一套覆盖模块、端到端功能和模型能力的测试与评估体系。
- 完整的开发笔记、实验记录、质量报告和 Git 里程碑。

这里的目标是独立实现、训练和评估可实际运行的小型 Chat Model。Phase B 以 MiniMind2（104M）、sh-lee Nanochat d12（185.60M）与经典 Nanochat d20（561M）为系统级对照，评估自研系统的能力差距，不预设一定达到或超过参考模型，取消经典 d32（1.879B）及更大规模的正式训练计划。

### 1.3 设计原则

- 小白友好：计算过程、数据流和模块边界清晰，优先使用直接、易理解的实现。
- 模块化：核心功能独立，跨阶段复用；避免复制实现或无必要抽象层。
- 渐进式开发：先验证正确性，再扩大训练规模，最后扩展对话能力。
- 保留必要的正确性检查：尤其是数据身份、模型配置、Checkpoint、随机状态及断点续训。
- 实验可复现：固定或明确记录 Seed、数据版本、Tokenizer、配置、代码版本、硬件及结果。
- 以实测驱动优化：显存不足、吞吐瓶颈或能力不足时再做针对性修改，不预先引入复杂框架。

## 2. 为什么划分为 Phase A–E？

一个 LLM 项目存在五种不同层面的问题：工程系统能不能运行、模型有没有学到语言、模型能不能遵循指令、用户能不能与模型交互、能力究竟是否达到目标。它们不能由同一个 PASS 或同一项 Loss 指标代替。

| 阶段 | 核心问题 | 主要产出 | 状态 |
|---|---|---|---|
| Phase A — Base Pipeline Implementation | 如何正确实现 LLM 基础流水线？ | 已验证的 Step00–05、微型 Base Model | 已完成 |
| Phase B — Base Model Scaling | 如何训练具备实际语言能力的模型，并与公开项目对照？ | 三组 Base Model 实验、对比报告及 SFT 候选模型 | EXP001 B08/B09 自动评估完成、操作者接受进入 C08；EXP002/003 待独立验收 |
| Phase C — Supervised Fine-Tuning | 如何让模型学习指令与对话响应？ | SFT / Instruction-tuned Model | C01–C08 完成；C09.02 定量完成；联合生成及人工审核待验收 |
| Phase D — Chat Pipeline | 如何将训练好的模型变成可交互的对话系统？ | Chat Engine、上下文管理、交互入口 | D01–D05 历史41/41、Tiny 接口通过；新联合回归139/139；D06 正式模型及质量待验收 |
| Phase E — Model Evaluation | 如何证明 Chat Model 与系统达到预期目标？ | 综合能力评估、系统验收、迭代建议 | 待执行 |
| Phase F — Deployment | 如何提供可用的服务？ | C-Lite+：单/多 GPU WorkerPool、OpenAI 风格 API/Web、部署验收 | F00设计、F01–F04代码、本地CPU及FakeWorker浏览器通过；正式GPU及性能待验 |

### 2.1 总体因果关系

```mermaid
flowchart TD
    R[Raw Corpus] --> A[Phase A: Base Pipeline Implementation]
    A --> A1[核心代码 + 功能验收基线]
    A1 --> B[Phase B: Base Model Scaling]
    B --> B1{Base Model 能力达标?}
    B1 -->|否| B2[调整数据、模型或训练预算]
    B2 --> B
    B1 -->|是| C[Phase C: Supervised Fine-Tuning]
    C --> C1{目标指令能力初步达标?}
    C1 -->|否| C2[调整 SFT 数据、模板或训练策略]
    C2 --> C
    C1 -->|是| D[Phase D: Chat Pipeline]
    D --> D1[Chat Engine + 多轮上下文 + 交互入口]
    D1 --> E[Phase E: Model Evaluation]
    E --> F{综合目标达标?}
    F -->|是| G[可使用、可验证的小型 Chat Model]
    F -->|基础语言能力不足| B
    F -->|指令行为不足| C
    F -->|对话组织或推理问题| D
    F -->|核心实现缺陷| A1
```

这是一条主开发路线，而不是绝对单向的瀑布流程。各阶段都有自身验证；Phase E 负责综合验收和问题归因，并可能反馈到前面任何阶段。Phase D 的接口与模板约定可以提前在 Phase C 中制定。

## 3. Phase A — Base Pipeline Implementation

### 3.1 目的：先解决工程正确性

在正式训练模型之前，必须首先确保数据编码正确、模型前向及反向传播正确、训练能够更新参数、保存与恢复状态一致、推理能正确读取训练产物。如果基础流水线存在缺陷，扩大模型只会放大成本，且无法区分是实现错误还是模型能力不足。

因此 Phase A 使用小型人工数据和真实 WikiText-2 子集，以尽量低的计算成本完成完整功能实现及验收，不以生成高质量文本作为本阶段的通过条件。

### 3.2 设计逻辑：Step00–05

| 核心模块 | 为什么需要它 | 输入 | 输出 |
|---|---|---|---|
| Step00 — Corpus | 统一管理原始语料，解除 Tokenizer 和 Data Pipeline 的双向依赖 | 原始数据来源 | 可读取、可划分的文档 |
| Step01 — Tokenizer | 神经网络处理数值而非原始字符串；需要建立编码规则 | Tokenizer 训练语料 | BPE 词表、合并规则及编解码器 |
| Step02 — Data Pipeline | 将编码结果组织为可高效读取的 Next-Token 训练样本 | 文档、Tokenizer、Context Length | Memmap、Index、Dataset、X/Y Batch |
| Step03 — GPT Model | 定义 Token 如何经过 Transformer 计算得到 Logits | Model Config、Token IDs | Logits、可训练的模型参数 |
| Step04 — Training Pipeline | 根据预测误差更新模型权重，并支持评估、保存及恢复 | GPT、训练批次、训练配置 | Base Model Checkpoint、Loss/PPL |
| Step05 — Inference Pipeline | 将训练后的概率预测能力转化为连续文本生成 | Checkpoint、Tokenizer、Prompt | Token 序列、生成文本、Streaming、同 Prompt 多候选生成 |

```mermaid
flowchart TD
    A[Step00: Corpus] --> B[Step01: BPE Training]
    A --> C[Step02: Data Preparation]
    B -->|Tokenizer| C
    B -->|Vocabulary Size| D[Step03: GPT Model]
    C -->|Training Batch X/Y| E[Step04: Pretraining]
    D -->|Initialized Model| E
    E -->|Checkpoint| F[Step05: Inference]
    B -->|Tokenizer| F
    F --> G[Base Model Text Generation]
```

重要设计：独立 Corpus；教学型 BPE 与 tiktoken 编解码；不可变 Dataset 及 SHA-256 身份绑定；RMSNorm、RoPE、GQA、SDPA、MLP；Muon + AdamW、梯度累积、无状态 Scheduler、严格续训；KV Cache、Prefill/Decode、Streaming、同 Prompt 的 Batch Generation。

### 3.3 验收与当前结果

| 验收项 | 实际结果 |
|---|---|
| Step00–05 历史阶段检查 | 595/595 通过 |
| 整体 pytest 回归 | 140/140 通过 |
| CUDA 真实语料 E2E | 12/12 通过，7.10 s |
| CPU 真实语料 E2E | 12/12 通过，18.14 s |
| 产物一致性 | 两次 E2E 各自通过 |
| 严格断点续训 | CPU / CUDA 各自验证通过 |
| 生成质量评估流程 | 已完成，实际模型语言能力仍较弱 |

以上统计口径存在覆盖重合，不应加总为独立测试用例。当前验收模型为 139,584 参数，词表 1,024，Context Length 128，累计训练 204,800 Token 位置，CUDA 验证 Loss 从 6.932615 降至 4.797223，PPL 从 1025.17 降至 121.17。生成仍有明显重复和拼写、语义问题。

版本记录：根据最新项目进度记录，Phase A 的 Git Freeze 已完成，冻结版本 Tag 为 `v0.1.0-base-pipeline`，记录的内容提交为 `b43fa7b`（Tag 所指提交可包含后续冻结记录）。本 Roadmap 不重新读取 Git 引用，也不确认远程推送状态；以本地 Git 和最终验收文档为准。

### 3.4 为什么下一步是 Phase B？

Phase A 证明的是系统能够学习、保存、恢复并生成文本，而不是已经学习到足够的语言知识。当前小模型的语言能力不足，不能仅靠调节 Sampling 解决。下一步应使用已经验收的系统扩大有效训练规模，在合理语料上真正建立语言能力，而非直接进入 SFT。

## 4. Phase B — Base Model Scaling

### 4.1 目的：让正确的系统学到语言

复用 Step00–05，保持自研 GQA、SwiGLU、Weight Tying 等核心架构与推理实现不变；训练流水线按 B06 接入 PyTorch Native DDP，在真实语料上进行三组系统级对照实验。硬件与计算预算用于确定实施可行性，不作为本次选择模型规模的首要依据。

| 实验 | 自研模型规模 | 参考对象 | 预训练语料 | 状态 |
|---|---:|---|---|---|
| EXP000 | 0.14M | 自身工程基线 | WikiText-2 子集 | 已完成 |
| EXP001 | 104.03M | MiniMind2（104M） | MiniMind `pretrain_hq.jsonl` | 待训练 |
| EXP002 | 184.83M | sh-lee Nanochat d12（185.60M） | FineWeb-Edu | 待训练 |
| EXP003 | 560.71M | 经典 Nanochat d20（561M） | FineWeb-Edu（历史分片待锁定） | 待训练 |

三个新模型各自随机初始化，使用各自训练的 BPE（词表目标分别为 6,400 / 65,536 / 65,536）。不增加其他必选模型规模，不复刻 Nanochat 的 MHA、ReLU² 与非共享权重，也不开展额外消融实验。EXP002 采用 FFN 4096 匹配总参数预算，训练目标 3.712B Tokens（可行性待验证）。EXP001 采用 MiniMind2 的 16 层、768 hidden size、8 Q / 2 KV heads 与经典 SwiGLU FFN 2048（8/3 倍），Context Length 512 为候选，实际训练 Token 预算待核实；EXP002 维持 2048 上下文。具体配置、参考版本及待核实事项见 [B00_overview.md](../Phase_B_Base_Model_Scaling/B00_overview.md) 与 [B01_model_capability_target.md](../Phase_B_Base_Model_Scaling/B01_model_capability_target.md)。

此前 5M/15M/30M、26M/64M、84M/546M 及 MiniMind3 64M 对照等候选路线均由本方案替代。经典 d20 已正式纳入 EXP003，自研候选参数 560,712,960；经典 d32 取消。

EXP003 候选预算 11,219,763,200 Tokens（经典 d20 公开历史记录），T=2048，独立 BPE 65536；正式配置、参考 Base 权重身份和成本待核实。用户最新决定：正式训练计划为单节点 4 × RTX 6000（具体代际、显存及 BF16 支持待确认），DP=4、PP=TP=1；正式候选 BF16 AMP，保留 FP32 对照与 Muon + AdamW。高级并行技术暂缓，不为每个后端重新全量训练；仅在 Pilot 证实瓶颈后另行评估。详见 [B06 并行训练路线](../Phase_B_Base_Model_Scaling/B06_training_configuration.md)。

### 4.2 设计逻辑与实施步骤

| 编号 | 任务 | 为什么在此时做 | 主要产出 |
|---|---|---|---|
| B.1 | Model Capability Target | 已选参考规模后，明确目标语言、参考模型与评估口径 | 能力边界、Benchmark 协议 |
| B.2 | Hardware & Compute Budget | 显存、吞吐及可接受训练时间限定可行实验 | 资源预算及候选配置范围 |
| B.3 | Corpus Selection | 模型学习的知识和语言模式来自训练数据 | 语料选择、Train/Val/Calibration/Test 划分与版本 |
| B.4 | Tokenizer Design | 词表改变编码效率、序列长度、Embedding 参数和输出空间 | 词表及 Tokenizer 训练方案 |
| B.5 | Model Scaling | 落实三组已选架构配置，核对冻结源码及实际词表 | 三份 Model Config、精确参数量 |
| B.6 | Distributed Training Architecture & Configuration | 参数初始化后需要充分且稳定的有效训练 | Native DDP、分布式保存与恢复、优化器正确性、监控与验证；FP32/BF16 AMP、Batch、LR、Token Budget；高级并行暂缓 |
| B.7 | Pilot Training | 功能正确性与真实规模资源可行性需分别验证 | B07-A.1 环境及回归、B07-A.2 真实小语料 Pilot、B07-A.3 正式语料准备、Cloud Readiness、B07-B 正式云端验收 |
| B.8 | Base Model Pretraining | 用确认的配置进行正式预训练 | 独立运行目录、Checkpoint、指标 |
| B.9 | Base Model Quality Evaluation | Loss 降低并不必然意味着生成质量达标 | 定量与定性评估、能力结论 |

```mermaid
flowchart TD
    A[三组 Benchmark 能力目标] --> B[硬件与计算预算]
    A --> C[选择训练语料]
    C --> D[Tokenizer 设计]
    D --> E[Dataset 与 Context Length]
    B --> F[落实 104M / 185M / 561M 候选模型配置]
    D --> F
    E --> G[训练配置与 Token Budget]
    F --> G
    G --> H[Pilot Training]
    H --> I{显存、吞吐、稳定性可接受?}
    I -->|否| J[分析资源瓶颈、调整 Batch 或训练配置]
    J --> G
    I -->|是| K[正式预训练]
    K --> L[Base Model Quality Evaluation]
    L --> M{语言能力达到目标?}
    M -->|否| N[分析数据、训练预算与能力差距]
    N --> C
    M -->|是| O[选定 Base Model 进入 SFT]
```

### 4.2.1 本地与云端实施分工

本地负责设计、源码维护、配置与版本管理；B07-A 是功能验收阶段，不限定物理执行位置。Windows torchrun/libuv 受阻后，已使用 Ubuntu 22.04.5、2 × RTX 2080 Ti（每卡可见 21.66 GiB）完成 B07-A.1 Linux 双卡 FP32 验收。B07-A.2 已使用该服务器完成真实 WikiText-2 的 CPU 单设备和单卡 FP32 Pilot（4 steps、512 tokens/次），下载/审计/暂停恢复/推理及数据指纹核对通过。B07-A.3.1 候选来源与版本已确定；A.3.2 远端清单已确认；A.3.3 首批下载与初审完成。完整语料下载、扫描、划分、正式 BPE 与 Dataset Preparation 在合适的云端资源上进行；再做 Cloud Readiness 与 B07-B 正式四卡容量、吞吐、稳定性和 B01 阈值校准，冻结配置后执行 B08/B09。数据处理优先 CPU/RAM/磁盘资源；当前双卡通过不替代正式四卡 BF16 验收。

### 4.3 实验设计原则

- 保持已验收核心架构不变，调整实验配置与 Workflow，并适配原生分布式框架；不重写核心架构。若真实规模暴露实现问题，单独提出改进方案并经回归验收。
- 本次三组正式实验各自训练独立 Tokenizer 并准备独立 Dataset；不同 Context Length 或其他影响索引的数据配置须重新准备相应版本。
- 独立训练不同规模模型时可以重新初始化，不默认继承较小模型权重。
- 三组实验分别对标各自参考模型，而非三组之间的严格 Scaling 实验。记录 Token 预算、原始文本字节量、FLOPs 及数据分布；不将系统级差距归因于单个组件。
- Loss/PPL 只在相同 Tokenizer 与可比评估数据上直接比较；跨词表采用相同原始文本及评分口径的 BPB，并比较固定 Prompt 的生成质量。Nanochat 组优先对齐 CORE 评估协议。
- 若继续原训练任务，严格 Resume Training 应恢复原有训练状态；若启动新的训练阶段，则应记录继承权重、新数据、优化器和调度等策略，不将两者混同。

### 4.4 阶段验收条件（Base Model Quality Gate）

1. 训练稳定、Checkpoint 可恢复、身份一致且实验可追溯。
2. 在固定验证集上 Next-Token 预测能力改善，评估未出现明显异常。
3. 在未用于训练的目标领域 Prompt 上，生成具有基本语法、语义相关性和短程连贯性，明显减少无意义重复。
4. 预先定义评估样本、采样协议和判定规则；Pilot 后确定合理的定量阈值，不从原 WikiText-2 PPL 直接套用阈值。
5. 三组实验分别形成参考模型对照报告；参考权重缺失或评估集无法对齐时，明确结论限制。
6. 至少一个 Base Model 的能力范围与下一阶段 SFT 目标匹配；不预设必须超过参考模型。

### 4.5 为什么下一步是 Phase C？

Base Model 的主要训练目标是预测下一 Token，因此它自然具备文本续写能力，但不会必然理解 User/Assistant 角色，也不保证按要求回答问题。需要专门的指令数据和监督信号，将已有语言能力转化为更可控的响应行为。

## 5. Phase C — Supervised Fine-Tuning（SFT）

### 5.1 目的：从文本续写转向指令遵循

使用 Phase B 选定的 Base Model 作为初始化，利用结构化指令和对话数据进行监督微调，得到 Instruction-tuned / SFT Model。

示意：Base Model 对 `Explain why plants need water.` 可能继续生成相关文本；SFT 的目标是让模型以回答用户请求的形式直接输出解释。这个例子仅说明训练目标变化，并非当前模型实际输出。

### 5.2 为什么 SFT 不等同于重新预训练？

Pretraining 从大量普通文本学习语言统计规律与知识；SFT 通常继承已有模型权重，利用明确的输入—目标响应样本强化指定行为。二者仍可使用自回归 Cross-Entropy，但训练样本组织和监督位置不同。SFT 不能保证弥补基础模型严重缺失的语言能力，也不能自动保证真实性、安全性或通用推理能力。

### 5.3 设计逻辑

| 任务 | 前因 | 设计产出 |
|---|---|---|
| 明确 SFT 能力范围 | 基础模型决定可行任务边界 | 指令任务定义、目标回答风格 |
| 选择及整理 SFT 数据 | 监督信号来自示范响应 | 指令、输入、回答及多轮样本；独立评估集 |
| 设计 Chat Template | 角色和轮次需要稳定的序列表示 | User / Assistant / 可选 System 格式与终止标记 |
| 构建 SFT Dataset | 需要将对话结构变为模型训练序列 | Input IDs、Labels、Loss Mask 等 |
| 继承 Base Model 权重 | 利用已学到的语言规律 | 可训练的 SFT 初始化模型 |
| 执行 SFT Training | 通过目标回答监督调整参数 | SFT Checkpoint、训练和验证指标 |
| 初步行为评估 | 确认训练是否真的改变了指令行为 | Base vs SFT 对比、候选 Chat 权重 |

```mermaid
flowchart TD
    A[Phase B: Base Model Checkpoint] --> E[SFT Training]
    B[Instruction / Conversation Data] --> C[Chat Template + Tokenizer]
    C --> D[Token IDs + Labels + Loss Mask]
    D --> E
    E --> F[SFT Checkpoint]
    F --> G[Instruction-following Evaluation]
    G --> H{目标指令行为初步达标?}
    H -->|否| I[分析数据、模板、训练策略或基础能力]
    I --> E
    H -->|是| J[Phase D: Chat Pipeline]
```

建议优先复用 Step01、Step03、Step04 的通用能力，必要时新增 `Step06_sft/` 负责对话数据、监督 Mask、SFT 训练组织等专属逻辑。Chat Template 必须与后续推理一致；若现有 Tokenizer 缺少必要角色或终止标记，应制定兼容方案，不能直接替换词表而继续沿用原模型权重。初期可采用 Assistant 响应位置计算 Loss 的明确方案，具体 Mask 策略需经实验验证。

### 5.4 阶段验收条件

- SFT 数据格式、角色边界、终止标记和 Labels/Mask 正确；不存在训练与评估样本泄漏。
- 预训练权重正确加载，训练可完成、保存并恢复，模型产物具有清晰版本身份。
- 与 Base Model 在同协议下比较，目标范围内指令遵循、回答相关性或格式遵循有所改善。
- 不仅观察 SFT Loss，还检查实际输出与基础语言能力是否出现明显退化。
- 固定 Chat Template、Tokenizer 和终止规则，形成 Phase D 可调用的模型产物及接口约定。

### 5.5 为什么下一步是 Phase D？

SFT 得到的是具有目标响应行为的模型权重。权重不会自动管理历史消息、构建下一轮 Prompt、处理上下文窗口或提供用户界面。需要将训练约定落实为可重复调用的 Chat 系统。

## 6. Phase D — Chat Pipeline

### 6.1 目的：从模型权重到可交互系统

将 Phase C 的模型、Tokenizer 和 Chat Template 连接至既有推理引擎，实现单轮及多轮交互、流式响应、上下文控制和会话管理，形成可使用的最小 Chat 系统。

### 6.2 设计逻辑

| 模块 | 为什么需要 | 职责 |
|---|---|---|
| Model Loading | 模型、词表和配置必须匹配 | 加载 SFT Checkpoint，并验证身份 |
| Conversation History | Transformer 需要显式输入历史上下文 | 管理 User/Assistant 消息列表 |
| Chat Template | 训练与推理序列格式必须一致 | 将消息组织为模型可理解的 Prompt |
| Context Management | 模型存在最大 Context Length | 管理输入、输出预算与历史裁剪，保持角色边界 |
| Generation Engine | Chat 仍是自回归生成任务 | 复用 Step05 的 Sampling、KV Cache、Streaming |
| Response Processing | 模型输出包含 Token 和可能的终止标记 | 解码、处理结束条件、返回响应文本 |
| Chat Engine / CLI | 用户需要明确的交互入口 | 组织单轮、多轮和会话重置等行为 |

```mermaid
flowchart TD
    A[用户输入] --> B[Conversation History]
    B --> C[Context Management]
    C --> D[与 SFT 一致的 Chat Template]
    D --> E[Tokenizer Encoding]
    E --> F[Step05 Inference Engine]
    G[SFT Checkpoint + Model Config] --> F
    F --> H[Prefill / Decode / Sampling]
    H --> I[Stop Condition + UTF-8 Decoding]
    I --> J[Assistant Response / Streaming]
    J --> K[将完成的响应写入历史]
    K --> B
```

已新增 `Step07_chat/` 承载 Chat 专属逻辑，复用 Step05 通用生成能力。训练与推理共享 `Step06_post_training/post02_chat_template.py`；最小接口已通过技术验收，正式 Chat 系统待验收。

当前 Step05 的 Batch Generation 支持同一 Prompt 的多个候选结果，并不等同于独立多用户请求并发。多请求服务、Continuous Batching、Web API 和生产部署均不是本阶段的必要条件；可在最小 Chat 系统验收后单独扩展。

### 6.3 阶段验收条件

- SFT Checkpoint 与 Tokenizer 能正确加载，训练/推理 Chat Template 一致。
- 单轮问答、多轮历史组织、终止规则、会话重置及 Context Length 边界行为正确。
- Streaming 拼接结果与对应非流式生成一致（相同模型、输入及确定性采样条件）。
- 用户中断生成后的资源和会话状态处理明确，不污染下一轮交互。
- 具有一个可实际操作的最小 CLI 或等效交互入口；可重复运行测试。

### 6.4 为什么下一步是 Phase E？

能够打开对话框并生成回答，只说明交互流程可运行，不代表模型理解了指令、回答事实正确、能保持多轮一致性或具有足够性能。需要在独立评估协议下验证整个 Chat 系统。

## 7. Phase E — Model Evaluation

### 7.1 目的：证明能力边界并完成综合验收

对 Phase B 的 Base Model、Phase C 的 SFT Model 及 Phase D 的 Chat 系统开展统一、可追溯的评估。重点区分模型能力、采样策略、对话组织和系统性能，避免仅凭几个优秀输出或低 Loss 判断成功。

Phase B 和 Phase C 已经有阶段性评估；Phase E 不替代它们，而是在模型与交互系统整合后进行最终综合评估。

### 7.2 评估维度

| 维度 | 主要问题 | 建议指标或方法 |
|---|---|---|
| Base Language Ability | 语言是否通顺、是否具备基本续写能力 | 同文本 BPB、可比 Loss/PPL、未见 Prompt、CORE 等匹配任务 |
| Instruction Following | 是否完成明确要求、遵守格式或长度约束 | 固定指令任务、任务通过率、规则校验 |
| Conversation Quality | 是否理解历史消息、保持人物和话题一致 | 单轮/多轮评估集、上下文依赖任务 |
| Reliability & Limitations | 是否存在明显编造、无关回答、异常重复或越界行为 | 目标领域事实检查、不确定性样例及边界测试 |
| Inference Performance | 是否可以在目标硬件上稳定交互 | TTFT、Decode Tokens/s、峰值显存、延迟 |
| Engineering Correctness | 系统是否因功能升级而回归 | 完整 pytest、CPU/CUDA E2E、产物身份检查 |
| Reproducibility | 评估结果能否重新获得 | 固定模型身份、评估集、协议、Seed、硬件及代码版本 |

具体方案已整理在 [E00](../Phase_E_Model_Evaluation/E00_overview.md)，仍需 E01 冻结；部署方案见 [F00](../Phase_F_Deployment/F00_overview.md)。具体测试任务、通过阈值和评估集规模在能力目标明确后确定；评估应保留独立样本，不使用最终测试集反复调参。需要区分人工判断与自动指标，单一指标不能充分证明语言质量。

### 7.3 因果诊断与反馈闭环

```mermaid
flowchart TD
    A[Base Model + SFT Model + Chat System] --> B[固定评估集与评估协议]
    B --> C[定量指标 + 生成质量 + 系统测试]
    C --> D{是否达到目标?}
    D -->|是| E[最终验收报告 + 版本冻结]
    D -->|否| F{主要问题归因}
    F -->|语言能力不足| G[Phase B: 数据、模型、训练预算]
    F -->|指令响应不足| H[Phase C: SFT 数据与监督方式]
    F -->|多轮上下文或格式错误| I[Phase D: Template、History、Context]
    F -->|数值或功能错误| J[核心模块修复 + 回归测试]
    F -->|采样导致重复或不稳定| K[对照实验调整推理配置]
    G --> B
    H --> B
    I --> B
    J --> B
    K --> B
```

具体问题可能同时存在多个原因。应通过对照实验定位，例如固定 Checkpoint 比较 Sampling，固定 Template 比较 Base/SFT，或直接核对模型 Forward 与缓存路径，而不是只根据表象归因。

### 7.4 最终验收条件

- Phase A–D 的必要功能及新增功能通过回归与端到端验证。
- Base Model 和 SFT Model 具有明确的能力边界和对照实验记录。
- Chat 系统在目标任务、硬件资源及预先定义的质量要求内达到可接受表现。
- 交付可复现的训练配置、模型身份、评估报告、使用说明及版本里程碑。
- 明确尚未解决的能力和工程限制，不将领域型小模型宣称为通用助手。

Phase E 结束后，From Scratch to Chat 的模型与评估主目标完成；按当前路线继续 Phase F — Deployment，完成受控的 API/Web 实验部署。Phase F 不混入模型能力评分，采用 C-Lite+ 单/多 GPU 模型副本并行，设计见 [F00](../Phase_F_Deployment/F00_overview.md) 与 [实施契约](../Phase_F_Deployment/F01_F04_implementation_contract.md)。E05 单卡引擎级对照与 F04 服务并发性能分别报告；正式放行需要 C09/D06 与 E06 的结论。

## 8. 核心代码、实验与阶段记录的关系

Phase 表示项目开发生命周期；Step 表示共享的功能模块。Phase A 首次开发 Step00–05，不意味着这些代码只供 Phase A 使用。Phase B 复用它们进行正式训练，Phase C/D 在其基础上增加专属功能。

| 阶段 | 核心代码的演进 |
|---|---|
| Phase A | 完成 Step00–05 并冻结经过验收的基线 |
| Phase B | 复用 Step00–05；三组实验配置、训练及评估 Workflow；必要改进另行验收 |
| Phase C | 复用基础训练能力，已新增 Step06_post_training |
| Phase D | 复用 GPT、Tokenizer、Inference，已新增 Step07_chat |
| Phase E | 复用各阶段评估能力，必要时新增综合评估 Workflow；不预设必须新增 Step08 |

以下为建议的目标目录结构，不表示当前已经完成目录迁移或创建全部文件：

```text
LLM_From_Scratch_to_Chat/
├── Step00_corpus/
├── Step01_tokenizer/
├── Step02_data/
├── Step03_model/
├── Step04_training_pipeline/
├── Step05_inference_pipeline/
├── Step06_sft/                         # 未来
├── Step07_chat_pipeline/               # 未来
├── Experiment_Settings/
│   ├── config_loader/
│   │   └── config_loader.py
│   └── pretraining_configures/        # YAML 正式实验候选配置
│       ├── exp001_minimind_104m.yaml
│       ├── exp002_nanochat_185m.yaml
│       └── exp003_nanochat_d20_561m.yaml
├── Workflows/
│   ├── Phase_A_Base_Pipeline/         # 原阶段性验证与 E2E
│   └── Phase_B_Base_Model_Scaling/    # 正式模型训练任务
├── Test/
│   ├── test_phase_A/                 # 原有功能回归
│   └── test_phase_B/                 # Phase B 专项测试
├── Development_Notes/
│   ├── Project_Roadmap.md
│   ├── Phase_A_Base_Pipeline/         # 原有七份验收与开发文档
│   └── Phase_B_Base_Model_Scaling/
│       ├── B00_overview.md
│       ├── B01_model_capability_target.md
│       ├── ...
│       └── Experiments/
│           ├── EXP000_verification_baseline.md
│           ├── EXP001_minimind_104m.md
│           ├── EXP002_nanochat_185m.md
│           └── EXP003_nanochat_d20_561m.md
├── datasets/                          # 原始语料与缓存
├── outputs/                           # 独立的验证与实验产物
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
└── .gitignore
```

- `Experiment_Settings` 定义本次实验使用什么参数，核心模块内部 Config 类定义参数规则。
- `Workflows` 负责如何执行实验或验证任务，不重复实现核心算法。
- `Test` 按 Phase 组织，Phase A 功能测试只迁移、不复制；从 `Test/` 执行可覆盖所有阶段。
- `Development_Notes` 负责为什么这样设计、每阶段如何推进、实验结果与后续决策。
- `outputs` 隔离验收与正式训练产物；同名实验的不同 Run 使用独立版本，保存配置和身份信息。

如果调整 Phase A Workflow 的目录层级，需要核对模块导入、`Path(__file__).parents`、README 和文档命令路径，重新运行必要回归与 E2E；不能把原目录结构的验收直接视为迁移后验收。保留原 Git Tag，不覆盖既有冻结基线。

## 9. 早期进度与下一步（历史快照；当前清单见文末）

| 里程碑 | 状态 | 说明 |
|---|---|---|
| Phase A — 核心实现及验收 | 完成 | Step00–05，历史 595/595，回归 140/140，双设备 E2E 各 12/12 |
| Phase A — Git Freeze | 已完成（最新进度记录） | `v0.1.0-base-pipeline`；本文件不重新核验 Git 引用 |
| Phase A 目录重组后复验 | 已完成 | 用户运行日志：Readiness 61/61、Regression 140/140、Strict Resume 18/18、CUDA v003 与 CPU v004 E2E 各 12/12；累计 243 项检查，非独立用例 |
| Phase 目录重组 / Roadmap / B00 入库 | 已完成 | Commit `0a5bb9d`；保留原 Tag，不覆盖冻结基线 |
| Phase B — B00 总体设计 | 路线已确定 | MiniMind2、sh-lee Nanochat d12、经典 d20 三组系统级对照；B00_overview.md |
| Phase B — B.1 能力目标 | 设计已整理 | 能力边界与评估协议见 B01；权重下载复评及具体阈值待落实 |
| Phase B — B02–B04 | 设计完成 | 完整语料、Tokenizer、Dataset 与资源实测留到云端 |
| Phase B — B05 | 候选配置回归通过 | Commit `1e1bd92`；最新 Linux 全量回归通过；正式词表待核对 |
| Phase B — B06.1–B06.4 + 结构整理 | Linux 双卡 FP32 范围通过 | 历史 Commit `8f66e38`；DeviceMesh、Native DDP、bucket view、resume 专项通过；原生 BF16 与四卡待验 |
| Phase B — B06.10 | Linux 双卡 FP32 专项通过 | 历史 Commit `ba1c0d8`；Distributed optimizer semantics verification passed；四卡/BF16 待验 |
| Phase B — B06.11 | Linux 回归通过 | CSV、固定范围验证、续训日志已回归；真实 WandB 服务及正式规模监控待验 |
| Phase B — B06.12 / B06.13 | Linux 回归通过 | Experiment Runner、收尾修复、Local Pilot 集成测试 16/16；NCCL 故障传播待验 |
| Phase B — B07 数据优化 | 已合并，回归通过 | HF SDK 已锁定，向量化专项纳入回归；WikiText-2 真实下载及离线路径复用已通过；正式规模 IO 待验 |
| Phase B — B07-A.1 | 已验收（Linux 双卡 FP32） | 环境 24 PASS/0 FAIL/3 SKIP；完整脚本 29 PASS/0 FAIL/2 SKIP；全量 pytest 212 passed/2 skipped |
| Phase B — B07-A.2 | 已验收（真实小语料 CPU/单卡 FP32） | 91,968 参数，280 vocab，Step 2 暂停/Step 4 完成；来源、Tokenizer、Dataset 指纹一致，HF 离线复用通过 |
| Phase B — B07-A.3.1 | 候选方案确定 | MiniMind HQ；FineWeb-Edu 前80/240训练分片及3个共享评估分片；许可与历史参考精确对应待核实 |
| Phase B — B07-A.3.2 | 元数据预检通过 | 244个不同文件，24,471,528,657 bytes（22.791 GiB）；非本地文件验收 |
| Phase B — B07-A.3.3.1 | 首批下载通过 | 首批8/8通过；后续244/244全量SHA256最终验收通过 |
| Phase B — B07-A.3.3.2 | 已完成 | MiniMind 四组精确全文跨集合重合为0；FineWeb 全240片清理及复用验收通过 |
| Phase B — B07-A.3.3–A.3.6 | 3/3 accepted（云端最终 PASS） | raw/split 完成，Workflow10 继承 v001，v002 完成 EXP003；最终报告已归档并核验 |
| Phase B — Evidence / Source Freeze | 已完成 | 最终证据审查通过，230626 ZIP 冻结；Git commit 尚未确认 |
| Phase B — B07-B.0 | 当前任务 | 333项/57.89 GiB 持久备份、迁移工具及验收待实施 |
| Phase B — B07-B / B08 / B09 | 待实施 | 云端 Pilot、正式配置冻结、训练及评估 |
| Phase C / D / E | 未开始 | 依赖前置阶段的实际能力与验收结果 |

近期行动顺序：

1. [x] 将本 Roadmap 放入 `Development_Notes/Project_Roadmap.md`（Commit `0a5bb9d`）。
2. [x] 按已讨论方案规划文档与 Workflow 归档；保留 Step00–05，迁移后完成必要验证。
3. [x] 将已整理的 `B00_overview.md` 放入 Phase B 文档目录，确立三组实验路线。
4. [x] 整理 `B01_model_capability_target.md`，确定新参考对象、目标语言、能力边界及评估设计；具体版本与阈值仍待核验。
5. [x] 整理 B02–B04 设计；建立 B05 YAML 候选配置，不在本地准备完整语料（Commit `1e1bd92`）。
6. [x] 完成 B06.3 Native DDP + FP32/BF16 AMP、B06.4 分布式 Checkpoint，以及 092134 结构整理（Commit `8f66e38`）。下一步 B06.10 → B06.11 → B06.12；B06.5–B06.9 保留编号但暂缓。
7. [x] B06.10 专项验证实现与交付（基准 `094344.zip`，CPU 专项通过，用户 Windows 本地回归通过，云端待验收）。
8. [x] 合并入库 B06.10–B07-A（监控、Experiment Runner、Local Pilot / Cloud Readiness；Commit `ba1c0d8`，源码包 `132413.zip`）。
9. [x] B07 数据下载与 Dataset 向量化已合并；依赖同步至 `162254.zip`。
10. [x] B07-A.1 Linux 双卡 FP32 环境与功能回归（2026-11-26，证据见 [完整云端日志](../../cloud_full_verification.txt)）。
11. [x] B07-A.2：真实小语料 CPU/单卡 FP32 Pilot 已通过（2026-11-26，见 Development Log）；脚本及日志建议归档。
12. [x] B07-A.3.1 候选来源确定；B07-A.3.2 远端元数据预检通过。
13. [x] B07-A.3.3.1 首批下载 8/8；A.3.3.2 MiniMind 四组审计及 FineWeb 首批初审（非最终清理）。
14. [x] Workflow10 继承 v001 产物，完成 v002 EXP003 和三组统一验收；最终报告本地归档及审查完成。
15. [x] 最终证据归档与独立审查，冻结 230626 完整源码。
16. [ ] B07-B.0：实现备份/迁移工具，完成333项持久备份、恢复与目标节点验收。
17. [ ] B07-B.1–B07-B.6：性能审查、目标 GPU 实测与训练/评估配置冻结，再执行 B08/B09。

## 10. Roadmap 维护原则

本文件是总纲而非流水账。只在阶段完成、关键技术路线调整、重要实验结论或 Git 版本里程碑发生时更新；具体代码、测试日志和训练参数记录在对应 Step、Phase 或 Experiment 文档中。

最终主线始终保持清晰：

**Phase A 建立正确的系统 → Phase B 建立语言能力 → Phase C 建立指令响应能力 → Phase D 建立对话交互能力 → Phase E 验证能力与系统边界。**


## 2026-11-26 — 早期实施路线（历史快照）

B06 Final Hardening（已实现）→ B07-A.1 Linux 双卡 FP32 环境与功能验收（已通过）→ B07-A.2 真实小语料端到端 Pilot（已通过） → B07-A.3.1 候选选择 / A.3.2 远端预检 / A.3.3.1 首批下载（通过） → A.3.3.2 初审（MiniMind 通过、FineWeb 待清理） → **All-in-One 正式数据准备（当前，已交付未验收）** → Cloud Readiness / Git Freeze → B07-B 四卡容量、正确性、性能与真实数据验证 → B08 正式训练 → B09 统一评分、BPB 和标准 Benchmark → Phase C SFT → Phase D Chat → Phase E 综合评价。

验收边界：双卡 FP32 不代表原生 BF16、四卡、正式规模吞吐、正式大语料下载、真实 WandB 或 NCCL 故障传播已经通过。Windows launcher 兼容性未修复；Linux 替代验收已通过。本轮只更新文档，不修改训练算法、实验 YAML 或重新运行测试。参考 [B06 收尾](../Phase_B_Base_Model_Scaling/B06_Training_System/B06_13_final_hardening.md) 和 [B07 手册](../Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)。


B07-A.2 证据：`real_corpus_local_pilot.log`，实验 `b07a2_20261126T083337Z_wOshCw`；原始语料固定 revision，CPU/GPU 训练均完成，HF 离线复用通过。完整实测数值及哈希见 [Development Log](../Development_Log.md)。正式候选来源见 [B03](../Phase_B_Base_Model_Scaling/B03_corpus_selection.md)；现已通过远端元数据、首批下载及初步审计，完整正式语料尚未冻结。

## 2026-11-26 — 早期资源与数据准备决策（历史快照）

- 当前服务器用于 CPU 数据准备及功能验证，最新预算日志可见 56 个逻辑 CPU、MemTotal 263977672 kB、MemAvailable 253115800 kB、项目盘 19.49 GiB、数据盘 196.26 GiB。历史容量不再作为实验规模限制；内存和硬盘按需扩容，实际耗尽仍属于运行故障。正式训练计划 4 × RTX 6000，具体型号及配置待实测。覆盖历史硬件候选及容量约束描述。
- EXP001 完整 MiniMind HQ 已下载并四划分；EXP002/003 的 FineWeb-Edu 原始分片共享，分别使用前80/240片；共用按完整240片 Train 清理后的评估文本，独立训练 BPE 和编码 Dataset。保留 Train 内部重复，评估集精确去重；许可、近似/子串污染及历史参考完全对应尚未验收。
- 当前优先在数据准备服务器完成三个 Tokenizer、Dataset 和候选预算，再迁移到四卡服务器；`tokenizers_and_reports.zip` 只是轻量备份，不包含完整 Dataset 或源文件。迁移需保持指纹及配套来源、评估证据、重新绑定路径并复验。
- All-in-One 已交付，新增 workflow08、启动脚本并替换 workflow05（支持 `existing_tokenizer`）；用户是否已合并/运行尚无证据。最新完整源码 ZIP 仍为 162254；不能把补丁交付等同合并验收。详见 B07 手册和 Pending Verification。

### DP01–DP05 数据准备并行优化（历史候选设计；最新结果见文末）
独立于正在执行的 `formal_v001`，不阻塞本轮正式训练准备。P0 并行审计、并行编码、有序合并；P1 分片缓存和 Benchmark；DP06 BPE 不改。保留原始串行模式。若本轮正式数据已验收，不为性能优化重复正式建库，先使用固定子集测试，再决定是否全量运行。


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

## 2026-11-26 — DP05 实测验收与 Workflow10 接续（历史快照，已由文末最终验收更新）

### 当前决策与证据边界

- 最新证据归档：`cloud_sync_from_gpuhome_20261126_214043.zip`，CRC 检查通过；建议将其原目录 `Verification_Evidence/B07_A3_formal_v001_20261126/from_cloud/` 原样归档入项目。归档包含日志、marker、报告、配置与正式 tokenizer，不包含完整 raw、clean heldout 文本或 Dataset 二进制文件。此次未连接云端、未重跑 benchmark/pytest；实际远端文件仍须在迁移前校验。
- 原串行 `formal_v001` 已在 EXP002 accepted 后暂停（`pause_after_exp002.log`: `PAUSED_AFTER_EXP002 2026-11-26T13:13:26Z`）。保留旧 run、旧 policy 与两个正式产物；`EXP003_lfuayo_u` 半成品不得当作完成产物。未见 EXP003 accepted 或 final_summary，B07-A.3 尚未关闭。
- DP01–04：云端 9/9 专项、全量 221 passed / 2 skipped / 2 warnings；真实 tiktoken、Parquet、失败传播、缓存复用与有序合并已通过测试范围内的验收。DP05：8 train shards + clean val 实测与指纹验收已完成。DP06 自研 BPE 优化未实施，不是当前阻塞项。
- 推荐结束本轮 CPU 并行性能探索，采用 `audit_workers=7, encoding_workers=7, encoding_threads=8, sampling_workers=8, resume_shards=True` 作为 EXP003 的候选运行参数（不是模型 YAML 参数）。7×8 为本轮四组中最快；sampling_workers=8 未单独跑性能对照，审计规模与正式240片不同。32片扩展测试可选，不作前置门槛；没有证据证明全局最优或正式全量任务必然获得同样加速。
- 下一项开发任务：`Workflows/Phase_B_Base_Model_Scaling/workflow10_resume_formal_preparation.py`，尚未实现、交付、同步或测试。新 run 候选 `formal_v002`；旧 policy 不修改、不删除，不直接用新源码恢复旧 run。完整迁移验收后只处理 EXP003；不得无验证复制 accepted marker。保留跨版本 provenance，最终统一校验三组数据、静态训练计划和产物并生成 final_summary。正式 GPU 验收与训练仍 No-Go。

### 当前主线（取代此前待执行 DP05 的路线）

```mermaid
flowchart TD
    A[formal_v001: EXP001/002 accepted] --> B[DP01–04 correctness PASS]
    B --> C[DP05: 8 shards, 4.09x PASS]
    C --> D[Workflow10: implement and test]
    D --> E[Verify and inherit old artifacts]
    E --> F[formal_v002: EXP003 only]
    F --> G[All three accepted + final_summary]
    G --> H[Archive and freeze source/data]
    H --> I[B07-B GPU readiness]
    I --> J[B08 formal pretraining]
```

当前决策：优先完成三组正式数据准备；32片性能扩展研究可选。暂不更改模型 YAML、训练预算或核心算法，不假定正式 GPU 型号已冻结。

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

### 当时项目主线（历史快照）

```mermaid
flowchart TD
  A[Phase A / B07-A.1 / A.2 PASS] --> B[B07-A.3: 3 of 3 accepted]
  B --> C[Archive evidence and freeze source]
  C --> D[Backup and migrate datasets]
  D --> E[B07-B: target GPU readiness and benchmarks]
  E --> F{Training Go / No-Go}
  F -->|Go| G[B08: formal pretraining]
  F -->|No-Go| E
  G --> H[B09: base model evaluation]
  H --> I[Phase C: SFT]
  I --> J[Phase D: Chat]
  J --> K[Phase E: Evaluation]
```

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

## 2026-11-27：Single-Experiment Readiness（最新决策，优先于旧记录）

- 用户报告 MacBook Cleanup/Repair 后 254 passed、0 failed、2 skipped，002240_repaired 发布成功；011502 内容审查与发布清单一致。本补丁尚需重新执行 MacBook 全量验收与发布。
- MacBook 唯一源码维护发布，Linux 云端唯一 GPU 验收训练端；Windows 不再是验收门槛。
- EXP001（104M）采用方案 A 系统级对比，保持自主模型、Tokenizer、Packing、Muon+AdamW、Global Batch 128、Seed 42、原候选预算。仅实测调整计算效率配置。
- 完整备份和迁移 333 项冻结数据。Workflow11 每次显式指定单一 EXP001/002/003，独立搜索、Pilot、Resume、候选配置及报告；取消 EXP003 优先搜索及三组统一放行。
- 先 EXP001 在 2×RTX 4090 48GB 候选环境验收、人工冻结配置、正式训练、质量和产物验收；用户确认通过才启动 EXP002，之后 EXP003。GPU 环境和改装显存稳定性待验证。
- `PASS_PENDING_MANUAL_FREEZE` 只覆盖当前 selected_experiment，非正式授权；`formal_training_authorized=false`。旧三组执行示例及 Windows 验收要求仅为历史。详见 README_Final_Training_Readiness.md 与本轮执行手册。


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

B06 新增 [B06.14](../Phase_B_Base_Model_Scaling/B06_Training_System/B06_14_training_reproducibility.md)；B07-B 新源码验收后再 B08。目标双卡；Windows 不再验收。先完成 EXP001 质量验收，再开展 EXP002/003。旧记录保留为历史。

## 2026-11-27 — B06.14 / EXP001 云端技术验收通过（历史快照：独立备份前）

- MacBook：`outputs/mac_b0614_20261127T051504Z_78273/local_report.json`；用户终端显示 `LOCAL PASS` 与 `SOURCE RELEASE PASS`，25 个替换、2 个新增文件已应用。新版 pytest 的精确通过/跳过数量尚未提供，不沿用旧版265项作为新版实测数量。
- 正式发布：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip` 及同名 `.release.json`；云端实际部署 `/root/rivermind-data/source_releases/B0614_e79e352a247664b6/LLM_From_Scratch_to_Chat`，发布身份检查 PASS。完整发布 SHA256 和原始 ZIP/receipt 尚未提供本次独立复核；目录名中的哈希前缀不是完整哈希。
- 云端报告：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/readiness_report.json`；用户上传终端日志显示 `GPU_PASS_BACKUP_REQUIRED (B08 NO-GO)`、`strict_repeat=PASS`、`strict_resume=PASS`、`backup_verified=false`、`formal_training_authorized=false`。
- 候选配置：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/EXP001_formal_candidate.yaml`；报告记录 SHA256 `dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710`。候选文件本身尚未提供，正式冻结前须按实际文件及报告核对。

### 当前路线（取代历史三组并行、四卡或 Windows 验收计划）

```mermaid
flowchart TD
    A[Phase A / B00-B06 已完成] --> B[B07-A 正式数据验收完成]
    B --> C[B06.14 确定性实现及发布完成]
    C --> D[EXP001 B07-B GPU 技术验收 PASS]
    D --> E[独立持久化备份及恢复验证]
    E --> F[候选和证据核对 / 人工冻结授权]
    F --> G[B08 EXP001 正式预训练]
    G --> H[B09 EXP001 模型质量和产物验收]
    H --> I[用户确认后 EXP002]
    I --> J[EXP002 验收后 EXP003]
```

- [x] B06.14 本地源码更新、锁定环境回归与发布（用户实测终端 PASS）。
- [x] 目标 Linux 发布身份及依赖检查，Workflow11 规定回归与必需 DDP/BF16 验证。
- [x] 333项冻结资产（62157003149 bytes）目标身份复核；此前双卡各28 GiB显存读写 PASS。未证明全部显存或长时间满载绝对稳定。
- [x] EXP001 确定性模式正常训练入口 A/A2/B、原容差严格比较、优化前后短程 Loss、显存余量、推理及候选生成（Workflow11 完整 GPU-only 成功）。
- [ ] 独立持久化备份及恢复/身份验证；不能用同实例数据盘内副本冒充独立备份。不得提前释放实例。
- [ ] 核对真实候选 YAML、发布与完整验收报告、数据/参考版本、评估协议；人工冻结并明确授权后才使用正式训练入口。
- [ ] B08：EXP001 10,705 steps 正式预训练；保存 Checkpoint、日志与训练状态；正式训练尚未启动。
- [ ] B09：模型质量评估与产物验收；用户确认通过才启动 EXP002，再 EXP003。

EXP001 采用方案 A 系统级对比（非严格复现 MiniMind2）。已验收候选为 BF16+Native DDP 双卡+deterministic+Compile，micro16/accum4/global128，seed42；原701562880 token预算保持不变。吞吐和费用详见 B06.14/B07。后续实验仍需各自验收、冻结、训练及评估，不能继承 EXP001 的 GPU 放行结论。

## 2026-11-27 — 独立备份通过与 EXP001 正式训练启动（历史状态）

证据边界：本节依据用户在本次对话提供的云端终端日志、此前验收笔记及 B08/OpenList 工具源码整理；未连接云服务器独立重跑。最后可见的训练状态为 Step 10，不代表此后实际进度。保留历史 GPU-only 报告及其 `formal_training_authorized=false`，不改写为正式许可。此次仅更新 MacBook 维护侧文档，不修改冻结源码、配置、数据或旧证据。

### 三组正式实验状态

| 实验 | 自研模型规模 / 参考 | Tokenizer 与 Dataset | 独立冻结数据备份 | GPU 验收及授权 | 正式训练 / 评估 |
|---|---|---|---|---|---|
| EXP001 | 104.03M / MiniMind2 104M | 已完成 | PASS | PASS / AUTHORIZED_BY_OPERATOR | RUNNING / 待 B09 |
| EXP002 | 约184.83M / sh-lee Nanochat d12 185.60M | 已完成 | PASS | 待独立验收、冻结与授权 | 待执行 |
| EXP003 | 约560.7M / 经典 Nanochat d20 561M | 已完成 | PASS | 待独立验收、冻结与授权 | 待执行 |

当前路线：B07 三组数据准备 → EXP001 GPU 验收 → 独立归档备份 → EXP001 授权 → **EXP001 正式训练（当前）** → EXP001 产物验收及独立保存 → B09 对照评估 → 用户确认 → EXP002 独立验收/训练/评估 → EXP003 独立验收/训练/评估。数据与配置不变时不重复数据准备；三组数据已备份不等于三组模型权重已备份。参考权重实际版本及评估协议仍待 B09 确认。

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

合并入库记录：Commit `1991959`（`1991959fce938cc37d3d780e36efda8427068ed6`）；打包 `LLM_From_Scratch_to_Chat_20261127_193546.zip`（11,637,148 bytes，395 条目，CRC PASS；SHA256 `65d77bc5f53671d9e8b630291f69d7c62107c844710ba9bf1b4864109a928679`）。笔记已入库，不等于 B08 训练完成。

## 2026-11-27 — D++ Phase C/D 候选代码交付（历史）

EXP001 B08 已完成训练（用户报告），最终验证、收集与独立备份仍待确认；B09 尚未通过。新增 C00/C01–C07 SFT 及最小 D00 Chat Engine；独立任务 Loop、Global Token Mean、公共 Checkpoint、共享模板及通用推理引擎。当前仅允许开发和小规模功能 pilot，正式 SFT 数据、训练预算、Base 质量门槛及授权未确定。冻结 B0614 不被本维护补丁覆盖；三组实验依原独立验收顺序推进。见 [C00](../Phase_C_SFT/C00_overview.md) 与 [D00](../Phase_D_Chat_Pipeline/D00_chat_engine.md)。

合并入库记录：Commit `a080339`（`a080339750f0179ed8ad7894ad3c040a0b0743f0`）；打包 `LLM_From_Scratch_to_Chat_20261127_215433.zip`（11,696,787 bytes，424 条目，CRC PASS；SHA256 `e72c6825ba4d31bc53dfcf2386c3edd434aa1f659fa29d17ee2b76e7e09de0f6`）。MacBook 已合并并本地验证（Phase C 11 passed；全量 288 passed、2 skipped）。不等于正式 SFT 授权。

## 2026-11-27 — C01–C07 完整技术验收（当前）

### B08/B09 前置状态（221030 内的归档）

- `Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar` 内含 B09_report.md、native_validation.json、final_checkpoint_backup_receipt.json。记录 EXP001 10705 steps、701562880 tokens、最终 Val Loss 2.3211049747467043 / PPL 10.186924383593347；native validation replay 2.321105341911316 / 10.186928123872168；最终权重备份凭证 `EXP001_FINAL_BACKUP_READBACK_PASS`，本次没有访问远端重新回验。
- B09 状态 `B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`；blind_review.csv 仍需人工评审，不能把自动诊断或合成 SFT pilot 当作质量门槛。不同 tokenizer 的 PPL 不直接比较。正式 SFT 仍未授权。
### 当前路线

C00–C07 核心实现与短程技术验收完成；统一项目环境、独立实验输出、保持冻结预训练 release 不变。C08 前先进行证据归档、B09 人工审核、SFT 语料及预算设计；C08 正式训练与 C09 评估为后续工作（建议编号）。最小 Chat 接口通过，不等于完整 Phase D/E/F。详见 [C00](../Phase_C_SFT/C00_overview.md)、[C01–C07 验收](../Phase_C_SFT/C01_C07_pre_c08_verification.md)、[待验收清单](../Pending_Verification.md)。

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
- [x] 新增正式数据准备/配置生成/前置检查 workflow、策略模板、专项测试；方案 C 补丁已合并并同步云端。
- [x] 云端 `prepare`：真实语料（`--raw-file`）、SHA256、审计/去重/split、离线编码、预算与正式 YAML。
- [x] 操作者 `check --reviewed` → `C08_READY_FOR_FIRST20`；正式首 20 步完成（`checkpoint_step_20.pt`）。
- [x] **决策记录：不重做 formal_001 数据；从 step 20 续训。** 方案 C 用于以后新数据准备。
- [ ] 续训至 `max_steps=18262`；异常时针对性修复，不跨配置恢复。
- [ ] 最终 SFT checkpoint 独立备份及 C09 正式质量评估；Phase D/E/F 后续执行。

EXP002/003 不自动继承授权。详见 [C08](../Phase_C_SFT/C08_formal_sft_training.md) 与 Development_Log 最新条目。

## 2026-11-28 — Phase C / Phase D 并行执行（C-Lite，历史候选交付）

- 云端：保留 EXP001-SFT formal_001 的冻结源码/数据/config；从最近有效 checkpoint 恢复至 18262（如果尚未完成）。最终 checkpoint 独立校验备份、C09 Assistant Loss/PPL 与质量评估。
- 本地：C-Lite 四个 Chat 文件，复用 Step01/03/05/06；无独立 ConversationManager。D01 架构、D02 会话、D03 上下文、D04 生成/Streaming、D05 CPU 功能验收可独立推进。
- 汇合：正式 SFT 完成后，在独立维护/评估目录加载最终权重，D06 与 C09 生成评估共用输出；随后 Phase E 综合评估、Phase F 部署。
- 证据边界：本次 38 passed / 3 skipped（Phase D 21/21，Phase C 17/20）；真实词表/GPU/最终模型质量尚未复核。
- 见 [D00](../Phase_D_Chat_Pipeline/D00_chat_engine.md) 与 [D01–D06](../Phase_D_Chat_Pipeline/D01_D06_chat_implementation.md)。

## 2026-11-28 — EXP001 正式 SFT 完成、D01–D05 实测通过与异地备份（最新）

### 已完成与证据口径

| 项目 | 当前状态 | 证据 |
|---|---|---|
| EXP001 Base / B08 | 10705/10705；701,562,880 tokens；Val Loss 2.321105 / PPL 10.186924 | B09 原归档及用户云端报告 |
| B09 | 自动评估、Base 独立备份完成；操作者已接受 Base 进入 C08 | 既有 B09 归档、用户授权及已完成的 C08；不补造盲评评分或 G3 阈值 |
| C01–C07 | 技术验收 PASS | 历史 MacBook/Linux CPU、真实双 GPU 短程报告 |
| C08 | 正式 SFT 18262/18262，训练进程已退出 | 用户云端报告；本地归档凭证 final_step=18262 |
| C09.01 | 云端本地副本及 TAR 归档 PASS；异地增量备份进行中 | SFT_BACKUP_PASS、C08 最终备份凭证及最新 OpenList 日志 |
| D01–D05 | MacBook 41 passed、0 failed/errors/skipped；Tiny 接口 smoke 3 cases PASS | `Verification_Evidence/Phase_D_Chat/` 两份成功报告及一次超长拒绝记录 |
| C09.02 / C09.03 / D06 | PENDING | 尚无正式全量 Assistant 评估、真实最终模型集成及人工质量报告 |
| Phase E / F | 待执行 | 不将技术 smoke 或训练 Loss 视为综合模型能力验收 |

**当前唯一工作主线（EXP001）：** 完成夸克增量备份与训练源码身份核对 → 持久化冻结源码版本（不要求永久第二套工作目录）→ 原目录同步最新维护源码 → C09.02 全量定量评估与 D06 正式模型接口验收 → C09.03/D06 共用生成样例及人工审核 → Phase E 综合评估 → Phase F 部署。EXP002/003 仍需独立目标 GPU 验收、冻结、授权与训练。

详细资产、云端路径、证据和实际命令见 [C08](../Phase_C_SFT/C08_formal_sft_training.md)、[C09](../Phase_C_SFT/C09_sft_evaluation.md)、[D01–D06](../Phase_D_Chat_Pipeline/D01_D06_chat_implementation.md)。本次仅更新 Markdown；不修改历史验收 JSON、Python、YAML、依赖、模型或数据，不声称完成新的测试、Git 提交或异地备份。


## 2026-11-28 — F00 C-Lite+ 架构冻结（最新决策）

- C-Lite+ 取代 F00 固定单 GPU 方案：单卡 N=1 与多卡 N>1 使用相同 WorkerPool；每 worker 完整模型副本、有界请求等待、独立生成状态。
- F01 `config/worker/worker_pool/service`（兼容旧 ChatEngine 的实际生成元数据与取消接口）→ F02 `schemas/api` → F03 静态 Web UI → F04 私有部署与单/双卡验收。
- 不引入 DDP/TP/PP/vLLM/continuous batching；不改历史训练资产，不扩大 C09/D06 生成协议。当前只是 F00 设计冻结，不表示 F01–F04 已完成。

合并入库记录：Commit `6185b65`（`6185b650d1192079dc277d6a1e46e9273f5508de`）；打包 `LLM_From_Scratch_to_Chat_20261128_143923.zip`（13,078,515 bytes，620 条目，CRC PASS；SHA256 `b92a76615659aed98cc83d8296b9aacaa7afc43ec1d9b57353a9fea00353786e`）。含 D-Lite-V Universal 评估候选、本地验收笔记与 CPU 证据；不含 1.2G SFT 最终备份 tar；不等于正式 GPU/外部依赖接口/质量放行或夸克增量备份 PASS。
