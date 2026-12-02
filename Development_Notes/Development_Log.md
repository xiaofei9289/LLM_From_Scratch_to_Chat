# Development Log — 项目开发过程记录

## 历史归档

- [原项目 README](History/Project_README_before_20261202.md) 保留早期架构和使用示例。
- [原项目路线图](History/Project_Roadmap_before_20261202.md) 和 [原验收清单](History/Pending_Verification_before_20261202.md) 保留各轮决策与历史状态。
- [训练前验收交付说明](History/Training_Readiness_20261127.md) 和 [SFT D++ 交付说明](History/SFT_DPP/README_SFT_DPP.md) 保留当时的步骤与文件清单。

当前运行命令见 [运行指南](Runbook.md)。

## 2026-12-01 — Stage00–07 Cloud Technical Acceptance Closeout

**状态：`CLOUD_TECHNICAL_ACCEPTANCE_PASS` / `CLOUD_FINAL_INDEPENDENT_EVIDENCE_PASS`**

- 云端验收基准 `LLM_From_Scratch_to_Chat_20261130_182413.zip`，commit `e134f42c611e69ebb89d93e981450927c48d5dab`。
- GPU00–11 完成；666 passed / 0 failed / 0 skipped；两轮35个最终子任务 PASS。
- Native DDP FP32/BF16、NCCL、真实预训练/Resume、SFT、EXP001 历史正式权重兼容及单/双卡 Serving 通过。
- E01 原网络失败保留，使用历史离线缓存恢复，E00–E06 完整通过。四模型784道题记录、960次推理测量。
- 两轮归档内部证据113/113及46/46校验通过；19项资产哈希记录一致。
- 详细报告：[Final Acceptance Report](../Verification_Evidence/Stage07_Cloud_Acceptance_20261201/Final_Acceptance_Report.md)。
- 本轮只归档证据与文档；原生产源码、测试、依赖及配置保持不变。
- 技术验收不等于质量门槛或生产 SLA；正式训练和生产 Serving 均未授权。
- 后续：最终归档快照回读，EXP002 独立准备与授权，不启动 EXP003。

---

## 2026-11-30 — Stage07 Minimal Refactor / Cache Only

**状态：`STAGE07_LOCAL_PASS_GPU_PENDING`**

### 1. 实施基准及交付

- 基准：LLM_From_Scratch_to_Chat_20261130_171141.zip。
- Snapshot SHA256: e766ebdbe09c4c0506c767aae3ece37da3e9568f014c8402f725e014d8bdbedf。
- Base Commit: aa7956843dbd397c6367ccc79a0583864e5996d3。
- Base Tree: dd815229b2dc77f0bdbe2bd1477544794b39cb89。
- 原始补丁：Stage07_Minimal_Refactor_20261130.zip。
- SHA256: ad7d5d96e5192fa05fa765a5568a4a273bc9e973c0dd7e17ebfd5e0e1d8e7347。
- 增量补丁：Stage07_Cache_Only_20261130.zip。
- SHA256: 14095e642d79c0ffc4e78839383d525418917b83c945ad81e4742d72973f041e。
- MacBook 为唯一源码维护端。
- 当前 Git Commit 与新 Snapshot 独立核验尚待完成。

### 2. 最终设计决策

采用 Correctness Hardening + Minimal Refactor。
原 A–I 版本已完成正确性验证。
真实性能测试发现在线批量编码不适合当前短文本 Chat 场景。
用户最终选择方案 B：Cache Only。

| 项目 | 最终决定 |
|---|---|
| ChatEngine 公共接口 | 保留 |
| PreparedChat / GenerationMetadata | 保留 |
| CLI 历史及失败回滚 | 保留 |
| Generation 参数检查 | 加固 |
| Evaluation 资产身份 | 加固 |
| Prompts SHA256 | 与实际解析字节绑定 |
| Context Budget | 保留 |
| 完整轮次裁剪 | 保留 |
| functools.cache | 请求级普通正文编码缓存 |
| codecs.iterdecode | 标准库 UTF-8 流式解码 |
| 在线 encode_batch | 移除 |
| 离线 encode_batch | 保留 |
| 自适应编码阈值 | 不引入 |
| Stage00–06 | 不修改 |
| 新生产模块 / 新依赖 | 0 / 0 |

### 3. 最终源码变更

| 文件 | 新增行 | 删除行 |
|---|---:|---:|
| Step07_chat/chat01_engine.py | 41 | 25 |
| Step07_chat/chat02_cli.py | 7 | 2 |
| Step07_chat/chat03_evaluate.py | 39 | 17 |
| Step07_chat/chat04_context.py | 15 | 2 |
| Test/test_phase_D/test_phased01_chat.py | 150 | 0 |
| Test/test_phase_F/test_phasef01_generation_metadata.py | 18 | 0 |
| 合计 | 270 | 46 |

生产源码净增加56行，273行增至329行。
相比原 A–I 版本346行，减少17行。
最终仅修改6个跟踪文件，无生产模块新增或删除。

### 4. 最终运行验收

- 原 A–I 专项：94/94 PASS。
- 最终 Cache Only 全量：666 collected / 664 passed /
  0 failed / 2 CUDA skipped。
- Phase A/B/C：523 passed / 2 skipped。
- Phase D/E：113 passed。
- Phase F：28 passed。
- 最终跨版本精确比较：53/53 PASS。
- Synthetic Chat 20、Real Chat 20。
- Controlled Streaming 7、Evaluation Cases 6。
- Prompt IDs、Dropped Turns、生成结果及 Streaming Chunks EXACT。
- Generation Metadata 除耗时外 EXACT。
- 真实 Evaluation JSON 报告逐字节一致。
- SFT 验收权重与 Tokenizer 前后身份一致。
- 最终跨版本验证复用原 SFT 权重，无重新训练。

### 5. 最终 Context Benchmark

macOS arm64，Python 3.12.13，tiktoken 0.14.0。
每组预热3次，正式测量21次，采用中位数。

| 历史轮次 | 原版 ms | Cache Only ms | Cache + Batch ms |
|---:|---:|---:|---:|
| 0 | 0.006167 | 0.007209 | 0.047750 |
| 4 | 0.036209 | 0.037500 | 0.210417 |
| 10 | 0.411916 | 0.184459 | 0.606000 |
| 50 | 8.588458 | 2.211167 | 3.225458 |
| 100 | 33.030625 | 7.499166 | 8.955041 |

- 最终版相对原版：0.8555x、0.9656x、2.2331x、
  3.8841x、4.4046x。
- 最终版相对 Cache + Batch：6.6237x、5.6111x、
  3.2853x、1.4587x、1.1941x。
- 100轮编码次数由10200下降至300。
- 五组在线批量编码调用均为0。
- 五组 Prompt IDs 与历史裁剪结果精确一致。
- 性能结论仅限 Context Preparation。
- 不代表端到端模型生成速度。
- 缓存减少重复正文编码，但最坏情况下模板重复组装
  仍具有二次复杂度。

### 6. 真实验收资产

- Base：checkpoint_step_200.pt，139584参数，
  vocabulary 1024，context 128。
- Base SHA256:
  766b1b9230ab9716e2f024bf7b54b672b8920a8bc8ef545119f0dc7231d467e7。
- Tokenizer SHA256:
  cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e。
- SFT：CPU FP32，3步技术验证。
- SFT 路径：
  outputs/verification/step07/stage07_sft_fixture_20261130/checkpoints/checkpoint_step_3.pt。
- SFT SHA256:
  dfebc7081de7b2c1754e807386b51a8ee8652abbbacfe45737c7accf0c303750。
- SFT validation loss: 6.040370273590088。
- SFT validation perplexity: 420.0485389759071。
- 验收资产保存在 outputs，不进入源码快照。
- 小模型技术验证不代表模型质量达标，
  也不代表可移植的 Resume 训练包。

### 7. 最终源码审计

- 566个基准跟踪文件中，6个预期修改，
  560个完全不变。
- 原始补丁14/14、增量补丁9/9完整性通过。
- 历史冻结资产14/14 PASS。
- 历史验收证据46/46 PASS。
- Stage07 原 A–I 证据7份、最终方案证据5份、
  最终源码审计1份。
- 审计 SHA256: 6f9f887ee61048ba82498e0cf51d7bb5d2deea5580dbc6bdfc2c594f16f1d8cb。
- Git Diff Check PASS。
- 无意外变更或文件删除。

### 8. 验收限制及后续

本地运行时验收已完成。
待完成 Git Commit、完整快照及独立核验后，
Stage00–07 基础流水线全部进入本地冻结状态。

CUDA/NCCL、正式规模性能、长文档、高并发、
千轮历史及32K上下文性能尚未验收。
Checkpoint 前后身份检查不能证明检测所有瞬时文件替换。
仍要求使用不可变正式资产。

EXP001 历史正式成果与原冻结发布保持不变。
不推定 EXP001 历史正式权重兼容性已经完成验收。
EXP002/003 不自动获得正式训练授权。
下一阶段单独开展云端技术验收。

---


## 2026-11-30 — Stage06 Minimal Refactor A–H

**状态：`STAGE06_LOCAL_PASS_GPU_PENDING`**

### 1. 实施基准

- Snapshot: LLM_From_Scratch_to_Chat_20261130_154327.zip
- Commit: 05586e7cf7a95e02bbd2230e38e678fa06d5245f
- Tree: 8eec8fdc09af7bf4c5907f176140c1433086ab1d
- Patch: Stage06_Minimal_Refactor_20261130.zip
- Patch SHA256: 5df6d43f3c6b76b6936cf307f739e9e7a93d44964c7562390a359f6a0402f1d4
- MacBook 为唯一源码维护端。
- 当前 Git Commit 和新 Snapshot 尚待完成。

### 2. A–H 实施方案

| 项目 | 实施结果 |
|---|---|
| A | Conversation Protocol 保留，增加边界测试 |
| B | Chat Template 批量编码结果数量检查 |
| C | SFT Data / Manifest / Metadata 完整性加固 |
| D | Dataset Index、Padding、Token、Mask 校验 |
| E | SFTTrainer 核心训练算法原样保留 |
| F | Rank 0 异常传播、父权重冲突及入口检查 |
| G | Assistant Evaluation 参数及身份校验 |
| H | 回归测试、跨版本比较及真实权重验证 |

### 3. 修改范围

- 保留 Step06 七文件架构。
- 修改生产源码 5 个文件，测试源码 2 个文件。
- 新增 313 行，删除 22 行。
- 生产源码新增 99 行、删除 22 行，净增加 77 行。
- Stage06 生产源码从 497 行增加至 574 行。
- 测试源码增加 214 行，新增 51 项测试。
- 不增加生产模块，不删除模块，不增加依赖。
- post01_conversation.py 和 post05_sft_trainer.py 保持不变。
- Stage00–05 和 Stage07 生产源码保持冻结。

### 4. 训练语义

- 继续使用 Assistant-only Global Token Mean。
- 保留梯度累积、DDP 梯度平均及全局监督 Token 归一化。
- 继续复用 Stage04 BaseTrainer、AdamW、Scheduler 和 Checkpoint。
- 不改变 Template Version、sft_v1 数据格式及 Checkpoint Schema。
- 不引入 TRL、Accelerate 或其他训练框架。

### 5. MacBook 本地验收

| 验收内容 | 结果 |
|---|---|
| Phase C 专项 | 74/74 PASS |
| 新增测试 | 51/51 PASS |
| Phase A/B/C | 523 passed, 2 CUDA skipped |
| Phase D/E | 74 passed |
| Phase F | 26 passed |
| 全阶段回归 | 625 collected, 623 passed, 0 failed, 2 skipped |
| 合成数据文件比较 | 10/10 EXACT PASS |
| 真实数据文件比较 | 10/10 EXACT PASS |
| 合成训练及 Resume | 4/4 EXACT PASS |
| 真实训练及 Resume | 4/4 EXACT PASS |
| 独立 Assistant Evaluation | EXACT PASS |
| 两进程 Gloo DDP | PASS |
| Rank 0 初始化异常传播 | PASS |
| 父 Checkpoint tied-weight 冲突拒绝 | PASS |

### 6. 真实权重复验

- 使用 Stage04 checkpoint_step_200.pt。
- Model Parameters: 139584。
- Vocabulary Size: 1024。
- Context Length: 128。
- CPU / FP32，3 个 SFT Steps。
- 4 条训练对话、2 条验证对话。
- 跨版本精确比较：rtol=0, atol=0。

| SFT Step | Train Loss | Supervised Tokens |
|---:|---:|---:|
| 1 | 7.4763 | 9 |
| 2 | 6.4608 | 6 |
| 3 | 5.8873 | 9 |

- Step 3 训练期间 Validation Loss: 6.040370273590088。
- Step 3 训练期间 PPL: 420.0485389759071。
- 独立 Assistant Loss: 6.040369987487793。
- 独立 Assistant PPL: 420.0484187990734。
- 重构前后独立评估指标完全一致。
- 比较的是训练状态及指标，不要求序列化文件 SHA256 相同。
- 本轮为小规模技术验证，不评价正式模型对话质量。

### 7. 最终源码审计

- 修改文件身份: 7/7 PASS。
- 未改变的跟踪文件: 552。
- 意外源码变更: 0。
- 历史冻结资产: 14/14 PASS。
- 历史验收证据: 40/40 PASS。
- 原始 Base Checkpoint / Tokenizer 身份: 2/2 PASS。
- 五份验证日志及最终审计报告完整。
- 证据目录: Verification_Evidence/Stage06/。
- 旧审计日志因重复执行产生目录冲突，已移至项目外备份。
- 修正版最终审计全部通过。

### 8. 后续边界

- CUDA/NCCL 和正式规模性能验收仍待完成。
- EXP001 历史正式权重保持冻结。
- EXP001 历史正式权重兼容性仍待独立验收。
- 不覆盖历史 C08 训练计划及源码身份。
- 当前 Resume 比较不等同于直接跨版本恢复中间 Checkpoint。
- Stage04 公共 Resume Loader 的 tied-weight 检查未越界修改。
- EXP002 / EXP003 正式训练仍需独立授权。
- Stage06 完成本地冻结后进入 Stage07 设计审查。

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

### 真实 WikiText 语料验收

- Dataset：`outputs/verification/step02/v20261130`
- Tokenizer SHA256：
  `cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e`
- CPU FP32，139584 参数，词表 1024，上下文 128。
- Effective Batch 8，1024 tokens/step。
- 200/200 steps，累计 204800 tokens。
- Validation Loss：6.932615 → 4.797224。
- Validation PPL：1025.171641 → 121.173536。
- 四个 Checkpoint 全部成功重新加载。
- 原始 Dataset 与 Tokenizer 指纹保持不变。
- Workflow 10/10 PASS，耗时 5.00s。

最终验证权重：
`outputs/verification/step04/v20261130112144/checkpoint_step_200.pt`

SHA256：
`b49460bcb120d3d0a1cee648612bddb77c12899e4effd75eb8a8127583278e53`

模型权重不纳入 Git；仅归档验收日志与文件指纹。

---


## 2026-11-29 — Stage00 Minimal 极简重构候选（最新）

- 用户明确：小白化、易理解、无冗余、不过度防御，成熟库优先，不保留无意义的历史接口。语料下载保留在 Stage00。
- Sources 287 → 436 → 201 → 129 行。只支持本地语料及结构化 HF 输入，统一调用 snapshot_download；删除 HTTP 下载、自定义 HF URL 解析、单文件兼容接口，保留必要的镜像回退与身份验证。
- 现行 Phase A/B/C 调用方和测试同步迁移；WikiText 复验固定到既有 B07 语料身份，正式 REMOTE 清单、模型参数及训练预算不变，历史数据、报告及冻结源码不修改。
- 交付侧实测 76 passed / 4 skipped（缺 tiktoken）/ 1 deselected（缺 PyArrow），含模拟下载、语料选择、历史恢复和 SFT 回归。MacBook 完整回归、国内真实网络下载待验证，未正式发布。详见 [Stage00 Minimal](Phase_A_Base_Pipeline/Stage00_HF_Download_Policy.md)。

## 2026-11-29 — Stage00 Slim 精简重构候选（历史交付，未确认安装）

- 用户明确 Simplicity First：以实际实验需求为准，删除冗余实现，不保留无价值的历史接口。下载仍属于 Stage00。
- 中间 HF Mirror 版（未提交）MacBook 操作者报告：49 passed / 306 passed, 2 CUDA skipped；原始整体回归日志保留在 `Verification_Evidence/Stage00_HF_Mirror_20261129/macbook_regression.log`，不作为 Slim 的新测试证据。
- `corpus01_sources.py` 从 436 行降至 201 行（091953 原版 287 行）；删除自研 HTTP 重试/并行分片下载器、默认 Manifest 覆盖机制；HF 单/批量下载、四种模式、固定 Revision、正式大小/SHA256、完整批次核验与原子发布、Reader/Split/Audit 保留。
- 当前四份预训练候选 YAML 仅删除 `use_manifest: false`；模型参数、训练预算和冻结原始语料清单未变。旧证据及历史源码不修改。现行调用方和测试已迁移，旧配置要在新副本中删除 `use_manifest` 后再用于新准备流程。
- 交付侧专项：50 passed / 1 deselected（容器无 PyArrow）；MacBook Slim 回归、云端真实镜像及后续实验授权待验收。详见 [Stage00 下载策略与 Slim](Phase_A_Base_Pipeline/Stage00_HF_Download_Policy.md)。

## 2026-11-29 — Stage00 下载策略维护候选

- 基于091953 / `950bc0f`，语料下载继续属于 Stage00；正式 HF 下载采用官方库单文件/批量接口、官方源优先与镜像回退、四种模式、冻结文件身份校验及临时目录发布。旧 HTTP 兼容接口保留。
- 交付侧离线专项：48 passed / 1 deselected（缺 PyArrow），真实镜像、MacBook 回归及正式 EXP002/003 准入仍待验证。EXP001 历史冻结记录不改。
- 详见 [Stage00 下载策略](Phase_A_Base_Pipeline/Stage00_HF_Download_Policy.md)。下文保留历史状态，不作为本次更新的验收证据。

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

> **2026-11-28 — C-Lite+ 实现候选已交付：** F01–F04 部署代码、兼容生成接口、单/多设备 WorkerPool、JSON/SSE API、静态 Web UI、独立依赖版本清单、3个 Workflow 已实现。交付侧 F 专项25/25；联合 CPU 124 passed / 15 skipped（均缺 tiktoken），实际 HTTP FakeWorker smoke/benchmark 功能通过，浏览器受容器策略阻止、真实 GPU/正式权重/质量/性能尚待验收。`F_CPU_CANDIDATE_SKIPS_PENDING`。Step05/07 两文件扩展，Step00–04/06、正式配置、协议和原训练 lock 不变。夸克最终回验与历史训练源码身份确认前不覆盖云端训练目录。详见 [F01–F04 实际实现记录](Phase_F_Deployment/F01_F04_implementation_and_verification.md)。


> **历史设计决策（2026-11-28，以下为设计交付时状态）：** 用户已确认合并 `EXP001_C09_D06_Phase_E_F_All_In_One_111133.zip`，并选定 **C-Lite+ Serving**（单 ASGI 进程、每设备一个完整模型副本、可配置单/多 GPU WorkerPool、有界 FIFO、OpenAI 风格 API）。Phase D C-Lite 不改名；F00 设计已定，F01–F04 尚未实施/验收。C09/D06 及 E01–E06 当前验收口径不变；未获得新的实际测试或夸克最终回验证据。见 [F00](Phase_F_Deployment/F00_overview.md) 与 [F01–F04 实施契约](Phase_F_Deployment/F01_F04_implementation_contract.md)。

> **2026-11-28 联合准备更新：** 已交付 C09/D06 固定24案例（29计划回答轮次）与一次性 `workflow02_c09_d06_joint`、Phase E/F 设计。CPU 新专项6/6，合并 Phase C+D 44 passed / 3 skipped（交付环境无 tiktoken；MacBook 预期47/47，尚未实际运行）。本地准备不等于正式模型验收；夸克增量备份、历史源码身份、C09.02、D06/C09人工审核继续待实测。正式入口及评分见 [D06/C09 联合验收](Phase_D_Chat_Pipeline/D06_C09_joint_acceptance.md)。


> **最新状态（2026-11-28，基于 `LLM_From_Scratch_to_Chat_20261128_111133.zip` 及最新云端终端报告）：** EXP001 Base 10705/10705、SFT `formal_001` 18262/18262 均已完成训练；SFT 最终权重云端本地归档及复制校验通过，夸克增量备份正在执行（旧333项冻结数据、63个分卷及 Base 归档已复用历史回读证据，新增资产尚未确认 PASS）。MacBook D01–D05 已通过 Phase C+D 41/41，Tiny Model 接口 smoke 通过；C09 全量 Assistant 评估、D06 正式模型集成及联合人工质量审核待执行。当前维护快照 SHA256 `83c11490a3a4f1c00de480ebadda539442c6d55a1f43167401da15e83c2d9c14`，记录 Git HEAD `fafe6a7`、工作树14条未提交状态，非干净 Git 发布。历史 B0614 训练版本、formal_001 数据/配置/权重不变。先完成外部备份与源码身份核对，再归档历史训练版本并在原工作目录继续开发；不永久维护两套目录，不重跑旧 run 的 prepare/check 或训练。EXP002/003 不自动继承授权。以下旧记录为历史快照，以本段及最新追加记录为准。

> **历史版本记录（保留原文；不得作为当前待办）：**

> **最新状态（2026-11-28，Phase D C-Lite 候选交付）：** 维护基准为 `LLM_From_Scratch_to_Chat_20261128_101351.zip`（SHA256 `1199d6b2730447f6466fd083ecc1fe357b0d3de0ea036267a0c3d6cb68d2a12b`）。EXP001-SFT 最近确认 20/18262 步、首段通过并获操作者授权；尚无后续训练完成证据。Phase D 在本地并行开发，D01–D05 CPU 功能候选已验收（38 passed / 3 skipped，含 Phase C 回归）；MacBook 实际合并/真实 tokenizer 验收、D06 正式模型集成与 C09 质量审核待执行。**保持云端训练源码冻结**：C08 `source_digest()` 包含全部 Step 目录，Step07 更新也会改变旧 Training Plan 的源码身份。不要覆盖正在使用的训练目录，不重跑旧 run 的 prepare/check，不改变正式数据、YAML 或 resume 配置。旧记录均为历史快照。


> **当前执行方案（2026-11-27）：** C01–C07 短程技术验收通过，用户已更新本地笔记；C08 改为单组 EXP001-SFT 精简路线（正式数据准备 → 配置生成/人工确认 → 正式训练首20步检查后继续）。准备工具已交付但未在云端实测；正式数据、实际预算、B09 人工审核及 C08 授权仍待完成。无独立性能 Pilot、无额外对照实验，不修改核心算法或冻结 B0614。

> **当前状态（2026-11-27，以最新证据为准）：** EXP001 B08 已完成，B09 自动评估与最终权重独立备份回验有归档；B09 人工质量门槛尚未通过。Phase C D++ 已完成 macOS/Linux CPU 及真实 EXP001 双 GPU 短程技术验收，状态 `C01_C07_PILOT_TECHNICAL_PASS_C08_REVIEW_PENDING`。建议阶段性冻结核心实现，C08 正式 SFT 未授权；EXP002/003 不继承本次验收。以下旧状态、待办和提交记录保留为历史快照。详见最新验收记录与 Phase C 一键验收笔记。

> **下列旧状态说明为历史记录，不是当前执行门槛。**

> **2026-11-27 最新补充（D++ 候选交付）：** 用户报告 EXP001 正式预训练已完成；此前 RUNNING/Step10 是历史最后日志。B08 最终产物、备份、B09 质量评估和人工确认仍待证据。Phase C/D 最小代码候选已交付，非正式 SFT 授权；EXP002/003 仍需独立验收。

> **当前状态（2026-11-27）：** EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式预训练已完成（用户报告；原 Step 10/10705 为历史最后日志，最终证据待确认）；EXP002/003 尚未单独验收放行。 历史段落及旧待办仅为当时快照，以本文件末尾最新记录为准。

> 历史 B07-A.3 冻结基准：`LLM_From_Scratch_to_Chat_20261126_230626.zip`。B07-A.3 落地 Commit `64da3e9` 仍有效；B07-B All-in-One 落地提交 Commit ID `51400d2`（`51400d2a4e8305647fb3e68ba28d171a4f95093b`）；附带打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（含合并后笔记与证据目录；SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。（历史记录）
> 当前正式运行发布基准：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip`；EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式预训练已完成（用户报告；原 Step 10/10705 为历史最后日志，最终证据待确认）；EXP002/003 尚未单独验收放行。
> 历史记录保留为当时快照；最新状态以文首及文末 C01–C07 技术验收记录为准，旧待办和硬件计划不再是当前执行要求。
> 历史开发记录按当时状态保留；最新结论见本文件末尾。本文核对用户实测日志及源码，不代表本次独立重跑测试。

## 1. 记录规则

本文件按时间追加实际开发事件，记录基准、问题、决策、交付与证据，不替代 [Project Roadmap](Project_Roadmap.md) 或阶段原理笔记。不编造历史 commit、测试日志或精确时间。相同日期的条目按开发依赖顺序排列，未必对应精确时刻。源码已存在、补丁已交付、用户已合并、测试已通过是不同状态。

## 2. 历史记录（根据已有文件回填）

### 2026-11-25 — Phase A 基础流水线冻结

- 范围：Step00 Corpus → Step01 BPE → Step02 Data → Step03 GPT → Step04 Training → Step05 Inference。
- 关键决策：独立 Corpus 消除双向依赖；不可变 Dataset + 指纹；循环采样；Muon/AdamW + 无状态 Scheduler；原子保存与 RNG 恢复；KV Cache 归模型层、推理调度归 Step05。
- 证据：原 [最终验收](Phase_A_Base_Pipeline/Project_Final_Verification.md) 记录 140 passed in 6.27s，CPU/CUDA E2E 各 12/12；595/595 是重复覆盖的阶段检查，非独立测试数。历史 commit `b43fa7b`、tag `v0.1.0-base-pipeline` 为文档记载，未重新访问 Git 验证。
- 边界：功能验收不等于模型质量合格，不等于分布式训练验收。

### 2026-11-25 至 11-26 — Phase B 设计与模型规模

- B00–B05 形成三组系统级对照：EXP001 MiniMind 104M、EXP002 Nanochat 185M、EXP003 经典 d20 561M；d32 取消。保留自研核心模块、候选 YAML 及各自参考语料；正式数据、词表、训练量和评估阈值仍待核对。
- 最终训练路线：四卡 Native DDP、DP=4/PP=TP=1；RTX PRO 6000 或 H100 候选。B06.5–9 暂缓，不作为 B07/B08 前置条件。
- 依据：[B00](Phase_B_Base_Model_Scaling/B00_overview.md)、[B05](Phase_B_Base_Model_Scaling/B05_model_scaling.md)、[B06](Phase_B_Base_Model_Scaling/B06_training_configuration.md)。

### 2026-11-26 — B06.1–3 并行基础与 DDP

- 实现拓扑/DeviceMesh、DP-aware sampler、DDP 包装、no_sync 累积、全局 loss、Rank 0 评估。核心文件 `pipeline09_parallelism/`、`data06_data_loader.py`、`pipeline07_trainer.py`、`pipeline08_pretrain.py`。
- B06 主文档记录历史 PyTorch 2.10 CPU 双进程相关 52 项通过；未执行 NCCL 或正式模型规模训练。
- 学习笔记：[Runtime](Phase_B_Base_Model_Scaling/B06_Training_System/B06_01_parallel_runtime.md) · [Sampler](Phase_B_Base_Model_Scaling/B06_Training_System/B06_02_distributed_sampling.md) · [DDP](Phase_B_Base_Model_Scaling/B06_Training_System/B06_03_native_ddp.md)。

### 2026-11-26 — BF16 AMP / 性能开关

- 正式候选由全 FP32 改为 BF16 AMP，保留 FP32 主权重/梯度/优化器持久状态，不使用 GradScaler；FP32 对照保留。各性能优化独立开关，不提前承诺加速。
- 基准 `090109.zip`；源码包含混合精度测试和 benchmark Workflow。历史交付报告记载 91 passed、2 skipped（局部 CPU，非全量；缺 tiktoken），真实 CUDA 验收未进行。
- 学习笔记：[Mixed Precision](Phase_B_Base_Model_Scaling/B06_Training_System/B06_03_01_mixed_precision.md) · [Performance](Phase_B_Base_Model_Scaling/B06_Training_System/B06_03_02_performance_optimization.md)。

### 2026-11-26 — B06.4 Distributed Checkpoint

- 交付 `B06_4_Distributed_Checkpoint_patch.zip`，随后在最新完整 `092134.zip` 中确认存在实现与测试。
- Rank 0 原子保存 raw GPT、两优化器、配置、身份、Global Step；汇集各 Rank RNG 与拓扑；恢复按全局位置重建 sampler。共享文件系统、相同拓扑限定。
- 历史交付报告：初次 92 passed、1 failed、2 skipped；修复 optimizer state 字符串比较后相关 8 项通过，合并口径 93 passed、2 skipped。非单次全量、非新结构回归；GPU、真实推理加载仍待验证。
- 依据：[Checkpoint 学习笔记](Phase_B_Base_Model_Scaling/B06_Training_System/B06_04_distributed_checkpoint.md)。

### 2026-11-26 — Structure Refactoring

- 基准 `092134.zip`；交付 `Structure_Refactoring_092134_patch.zip` 与调整说明。新增/迁入 21 文件（18 个空 __init__.py），替换 18 文件；需删除 3 个旧路径。统一 regular package、Test 包、dataset 入口、Phase A 环境/Corpus Workflow；保留 Phase B 扁平布局和训练算法。当前源码无 archive，不处理。
- 历史调整说明：regular package 25 个；Wheel 成功、92 个预期 Python/YAML 文件均保留、Test 排除。85 passed/2 skipped 与 12 passed/3 deselected 是不同运行；合计 97 passed，非一次全量。全量收集缺 tiktoken，另缺 pyarrow；含 DDP 的更广泛运行超时。锁定环境与真实 CUDA/NCCL 未重验。
- 用户本地是否应用补丁、删除旧路径、完成全量回归和独立 Git commit 尚未确认。详见 [结构整理历史交付说明](References/Structure_Refactoring_092134.md)。

### 2026-11-26 — 文档体系补齐（本轮）

- 新增开发日志、待验收清单、六份 B06 已实现阶段学习笔记、三份待开发模板；更新 README 和 B06 索引链接，保留原历史结果与路线。
- 本轮只做文档整理和源码对照，不改算法、不重新运行训练测试、不声称用户本地已应用。
- 下一开发：B06.10 → B06.11 → B06.12 → B07-A；真实多卡集中 B07-B。待办见 [Pending Verification](Pending_Verification.md)。

### 2026-11-26 — B06.10 Distributed Optimizer Semantics

- 基准：`LLM_From_Scratch_to_Chat_20261126_094344.zip`。已从完整源码确认 B06.4、结构整理及开发笔记均已合并，三个旧路径已移除；此前条目所述合并未确认是历史状态。Roadmap 记载结构整理 commit `8f66e38`，未独立核验 Git。
- 决策：方案 B，保持生产训练代码与 YAML 不变，补充优化器语义专项验证，而非重新实现 Muon/AdamW。
- 新增 `Test/test_phase_B/test_phaseb06_distributed_optimizer.py`；修改 `test_phaseb03_ddp.py`、`workflow01_verify_ddp.py`；更新 README、Roadmap、B00、B06 主文档、B06.10 学习笔记、Development Log、Pending Verification。
- 实际环境：Linux Python 3.13.5 / PyTorch 2.10.0+cpu；OMP_NUM_THREADS=1、MKL_NUM_THREADS=1。不是项目锁定环境。
- `python -m pytest Test/test_phase_B/test_phaseb06_distributed_optimizer.py -q`：最终 5 passed in 1.95s（增加实际 step 输入梯度快照后复测）。`python -m pytest Test/test_phase_B/test_phaseb03_ddp.py -k native_ddp -q`：2 passed, 4 deselected in 13.41s。
- `python -m pytest Test/test_phase_B Test/test_phase_A/test_step04_training.py Test/test_phase_A/test_step03_model.py -q`：99 passed, 2 skipped in 48.36s；这次回归与最后的单设备测试加强并行进行，最终加强版本单独复测 5 项，不把这些计数叠加。包括既有 B06.4 CPU Gloo resume 测试；两项 CUDA 测试跳过。
- `python -m pytest Test --collect-only -q`：163 tests collected, 3 errors（缺 tiktoken，非完整收集数）；因此全量项目未验收。
- 交付 `B06_10_Distributed_Optimizer_094344_patch.zip`，用户本地合并、锁定环境全量回归、当前 Git commit 尚待确认。真实 GPU / NCCL 不执行，见 L06、C03/C04/C05/C10；B06.11 下一步。
- 学习笔记：[B06.10](Phase_B_Base_Model_Scaling/B06_Training_System/B06_10_distributed_optimizer.md)。

### 2026-11-26 — B06.10 用户本地验收

- Windows Python 3.12.13 / pytest 9.2.0，用户提供日志：单设备专项 5 passed in 4.63s；CPU Gloo 初始 TCPStore/libuv 失败，设置 USE_LIBUV=0 后仍失败，后续两次独立 Gloo 专项通过（140.36s、118.75s），修复方式未提供，不推断原因。
- 全量 177 passed, 1 failed in 235.06s；仅 `test_cuda_compile_preserves_parameter_identity` 因 TritonMissing 失败。排除 6 个分布式用例的测试仍有同一失败（171 passed, 1 failed, 6 deselected）。最终用户执行 `uv run --no-sync python -m pytest Test -q -k "not test_cuda_compile_preserves_parameter_identity"`：177 passed, 1 deselected in 169.48s。未执行项不是通过，移入 C08；B06.10 本地验收完成，真实 NCCL 仍待 B07-B。Git commit 未确认。

### 2026-11-26 — B06.11 Training Monitoring & Verification

- 基准：094344.zip + B06.10 补丁；用户当前源码未再次上传，按此基准生成补丁。
- 决策：方案 C，复用 Trainer/Evaluator、标准库 CSV 与原生 PyTorch API，可选 WandB；不新增强制依赖，不改训练更新算法及 YAML。
- 新增 `pipeline10_monitor.py`、`test_phaseb07_training_monitor.py`；修改 configure、checkpoint、trainer、pretrain 与 DDP 入口测试。监控按日志窗口聚合，Rank 0 CSV，恢复时回滚旧日志，独立 eval batch 与旧 checkpoint 兼容。
- 本次 Linux CPU 环境：PyTorch 2.10.0+cpu（与锁定环境不同）。初次新增监控专项 4 passed in 3.17s；最终 Phase B + Phase A Model/Training 回归 `103 passed, 2 skipped in 60.23s`（含双进程真实 Memmap DDP 入口 CSV/恢复，4 项专项包含在 103 内，CUDA 两项跳过）。全量 collect-only 因缺 tiktoken 出现 3 errors、167 tests collected（非完整收集）。
- 具体指标与使用说明见 [B06.11](Phase_B_Base_Model_Scaling/B06_Training_System/B06_11_training_monitoring.md)。用户本地复验待执行，真实 CUDA/NCCL 与真实 WandB SDK 仍待验收。

### 2026-11-26 — B06.12 Experiment Runner & Training Configuration

- 基准：094344.zip + B06.10 + B06.11 补丁；B06.11 用户本地合并与复验未确认。本次不修改其 DDP 启动器。
- 决策：复用现有 Config/Trainer/Monitor/Checkpoint；正式 `target_tokens` 为唯一预算输入，Pilot 显式步数；EXP002/003 原四卡候选训练量不变，EXP001 预算留空。新增 5% 候选 warmup ratio（EXP001 待确认）；路径相对项目工作目录。正式模式必须手工确认云端验收及配置冻结。
- 新增 `Experiment_Settings/experiment_runner.py`、`workflow04_run_experiment.py`、`test_phaseb08_experiment_runner.py`；替换 Loader、三组 YAML、pretrain、B05 模型配置测试及混合精度测试。新增特殊 Token 协议说明，保持现有 BOS/角色 Token 实现。无删除、无新增依赖。
- 记录策略：实际身份校验与 checkpoint 加载完成后 Rank 0 写 resolved config 与 manifest；同一 Run 最新 checkpoint 恢复，拒绝覆盖或改变解析配置；session 仅表示启动，不表示成功。旧底层调用保持兼容；不支持并发写同一 Run。
- 本次 Linux/Python 3.13.5/PyTorch 2.10.0+cpu：模型配置与实验入口专项 `10 passed in 10.65s`；Phase B 全部 + Phase A Model/Training `109 passed, 2 skipped in 65.72s`（包含前述专项、CPU Gloo CLI 与恢复测试，CUDA 两项跳过）。全项目 collect-only：173 tests collected, 3 errors（缺 tiktoken，非完整测试数量；环境也缺 pyarrow）。四卡 EXP002 dry-run 输出 524288 tokens/step、7080 steps、354 warmup，无训练启动。未执行真实 GPU、真实词表编解码和 B07-A。
- CUDA compile 测试增加 `has_triton()` 前置检查；本轮 CPU 无法验证 Windows Triton skip 分支，云端 C08 必须实际通过。详细说明见 [B06.12](Phase_B_Base_Model_Scaling/B06_Training_System/B06_12_training_workflow.md)。
- 下一步：用户锁定环境复验 B06.11/12，进入 B07-A 单设备端到端 Pilot；多卡验收留到 B07-B，正式预算不冻结。

### 2026-11-26 — B06 Final Hardening + B07-A / Cloud Readiness 合并交付

- 基准：用户最新上传 113445.zip；确认 B06.11/12 源码已经合并，不代表用户锁定环境已经复验。
- 修复：离散参数类型、CSV/WandB 独立开关、Rank 0 关键边界异常传播、Checkpoint retention、词表快照、实验状态、实际样本/Token 统计、仅 Pilot 主动暂停。不改变三组模型、优化器和调度算法；原始 BPE/数据/推理模块不变。
- 新增 workflow05/06/07、tiny Pilot YAML、phaseb09 测试；数据准备共用 model.vocab_size/context_length，精确全文审计使用 sqlite3，文件及产物 SHA；正式 HF URL 固定 revision，不引入新依赖。真实 Benchmark 文档及正式预算未冻结。
- Linux Python 3.13.5 / PyTorch 2.10.0+cpu（非用户锁定环境）：首轮旧 Phase B + Model/Training 回归 108 passed, 1 failed, 2 skipped（正式候选测试错误包含新增 FP32 tiny YAML，已限定 exp*.yaml）；随后较广回归（含 Phase A Data）135 passed, 3 skipped, 3 errors in 71.33s，错误为 3 个旧数据 fixture 缺 tiktoken，跳过为 2 CUDA + 新真实 Tokenizer Pilot 缺 tiktoken。最后加强准备报告指纹、清理重复校验并添加污染拒绝测试，复测受影响模块 59 passed, 1 skipped in 20.98s（含 CPU Gloo 故障注入和实验入口）。两次测试有重叠，不累加；最终版本未重跑全部较广测试。
- 用户本地需执行全项目 pytest 及真实小语料 Pilot；Triton、CUDA/NCCL、WandB 真实服务和正式语料吞吐仍待验收。当前环境也缺 pyarrow。
- 参考 [B06 收尾笔记](Phase_B_Base_Model_Scaling/B06_Training_System/B06_13_final_hardening.md) 和 [B07 手册](Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)。下一步：用户应用合并补丁 → 全量回归 → 本地 Pilot → 云端准备。
- 用户本地已应用 All_in_One 补丁并入库：Commit `ba1c0d8`；源码包 `LLM_From_Scratch_to_Chat_20261126_132413.zip`。锁定环境全量复验与真实语料 Pilot 仍待执行。

### 2026-11-26 — B07 数据下载与 Dataset 向量化

- 用户最新源码基准：`LLM_From_Scratch_to_Chat_20261126_133612.zip`，SHA256 `a3039b51924a7eff02ae277ea536fc2300fb6836bd96845e66ece3d79bdf63bb`。
- 新增 `hf://` 专用下载路径，明确固定 commit，保留 HTTP/local；复用数据来源校验与 Reader。不改变正式模型 YAML/预算，不新增强制依赖；离线保留原依赖锁，联网后可安装/锁定可选 hf extra。
- Sample Index 使用 offsets/cumsum/searchsorted，分块控制内存；Dataset 使用 concatenate(dtype=int64)/from_numpy，保持索引格式、shuffle、跨文档 X/Y。
- 新增 `Test/test_phase_B/test_phaseb10_data_performance.py`；本地 Linux Python 3.13.5 / NumPy 2.3.5 / PyTorch 2.10.0+cpu，已安装 Hub 1.16.1（真实网络调用未执行）。专项与相关 Phase A/B 回归：46 passed, 1 skipped, 4 deselected in 7.49s；skip 为缺 tiktoken 的真实 Pilot，排除为 Parquet 与 3 个真实 tokenizer fixture（缺 pyarrow/tiktoken）；两条 fork 警告。不是全量验收。原锁 `uv lock --check --offline --python /opt/pyvenv/bin/python` 解析 41 packages 成功。
- 合成 CPU 微基准：100k 文档 context512 索引 0.059844→0.003773s（15.86x）；3000 样本读取 context512 0.131150→0.042390s（3.09x），context2048 0.390887→0.065967s（5.93x），5 轮中位数；不是正式训练吞吐。
- 下一步：用户应用本次增量补丁，联网验证 Hub 下载和可选依赖，运行锁定环境全量回归、真实 Local Pilot，再进入云端真实 IO/性能验证。

### 2026-11-26 — Windows 回归与 Linux 替代验收决策

- 基准 `144326.zip`；Windows 安装并锁定 HF SDK 1.16.1 后，环境 61/61、数据向量化专项 10/10；Local Pilot 专项先 14 passed / 2 failed（GBK 解码与 torchrun TCPStore/libuv）。
- 设置 `PYTHONUTF8=1`、`USE_LIBUV=0` 后 15 passed / 1 failed：真实 Tokenizer/Dataset Pilot fixture 通过，Rank 0 异常传播仍在 launcher 初始化失败，未进入训练。未修改五个分布式测试或核心代码，未声称 Windows 问题已修复。
- 决策：使用 Linux 双卡服务器进行功能替代验收；Windows 跨平台兼容性单独保留，不阻塞 Linux 训练路线。

### 2026-11-26 — B07-A.1 云端环境修复与完整功能验收

- 环境：Ubuntu 22.04.5 LTS；24 CPU 核、116 GB RAM；2 × RTX 2080 Ti（SM 7.5，每卡实际可见 21.66 GiB）；Driver 580.178.04，nvidia-smi CUDA 13.0，PyTorch 2.15.0+cu132 / CUDA runtime 13.2；Python 3.12.13、uv 0.13.10。项目位于 `/workspace/LLM_From_Scratch_to_Chat`。双卡原生 BF16 不支持，本次 GPU 验收采用 FP32。
- 首轮诊断 `./verify_cloud_environment.sh`：19 PASS / 5 FAIL / 3 SKIP；pytest、HF SDK 未声明和未安装，项目环境 Workflow 缺 pytest/packaging；CPU/GPU DeviceMesh 与 FP32 计算已通过。
- 修复命令：`uv add --dev --no-sync "pytest==9.2.0"`；`uv add --optional hf --no-sync "huggingface-hub==1.16.1"`；`uv sync --locked --inexact --extra hf --group dev`；`uv lock --check`；`uv pip check`。锁定 64 packages，安装兼容性检查 62 packages；无需更换驱动/PyTorch。
- 第二轮环境诊断：24 PASS / 0 FAIL / 3 SKIP（两卡原生 BF16 不支持、full 未开启）。项目 Readiness 62/62 = 环境 22/22 + 模块导入 40/40。
- 完整命令：`set -o pipefail`；`./verify_cloud_environment.sh --full 2>&1 | tee cloud_full_verification.txt`。证据：[完整原始日志](../cloud_full_verification.txt)；脚本 [verify_cloud_environment.sh](../verify_cloud_environment.sh)。

| 实测项目 | 结果 |
|---|---|
| Local Pilot 专项 | 16 passed in 36.25s（含 CPU Gloo Rank 0 故障注入、真实 Tokenizer fixture 与独立进程 Pilot） |
| GPU 可见全量 pytest | 212 passed, 2 skipped, 2 warnings in 135.92s |
| CPU/GPU DeviceMesh | 两 Rank 分别读取样本 0–3 / 4–7，通过 |
| 双卡 FP32 DDP | 三步 DDP/Reference Loss 分别为 3.488497、3.454386、3.497199（显示精度一致），专项断言通过 |
| Distributed Optimizer | semantics verification passed |
| DDP Bucket View | 开启后同样通过 DDP 与 optimizer 检查 |
| Distributed Resume | verification passed（同一任务内重建 Trainer，不等于跨 torchrun 重启） |
| 完整脚本 | 29 PASS / 0 FAIL / 2 SKIP |

- 统计口径：16 项专项包含于全量 pytest 的覆盖范围，不叠加；29 项是脚本检查计数，不是 pytest 用例数。pytest 两项 skip 均为 native CUDA BF16 required；脚本两项 skip 为两张卡原生 BF16 检查。没有把 skip 当成通过。
- 警告：DataLoader 多线程 fork 的两条 DeprecationWarning；DDP `broadcast_buffers` FutureWarning（不能直接替换为 `forward_sync_buffers=False`，初始化同步语义不同）。暂不修改，正式环境监控稳定性并评估升级。
- 范围：Linux 双卡 FP32 功能验收通过；尚未验收正式四卡、原生 BF16/Flash/GQA/compile、NCCL 故障传播、真实 HF 网络下载/缓存、真实语料独立运行、正式模型规模吞吐/显存/成本、真实 WandB 服务。Windows launcher 仍待处理。

### 2026-11-26 — 验收基准同步与开发记录更新

- 用户上传 `LLM_From_Scratch_to_Chat_20261126_162254.zip`，SHA256 `a949d91ec18ca94c5aec29179eab0bd3f1c64000f854e5ae53488a96d416693c`（原始输入包）。与 `144326.zip` 比较：修改 `pyproject.toml`、`uv.lock`，新增 `verify_cloud_environment.sh`、`cloud_full_verification.txt`，无删除；核心源码、测试、实验 YAML 不变。
- 当前验收源码基准为 162254；本次仅更新 Roadmap、Development Log、Pending Verification、B07 手册四份 Markdown，未执行新测试、未创建或核验新的 Git commit。用户覆盖后可独立提交文档与已同步依赖。
- 下一任务 B07-A.2：固定真实小语料版本，确认真实 HF 下载及缓存（若使用 SDK），执行 CPU 单设备与单卡 FP32 Pilot，检查身份、暂停/恢复、指标与推理产物。完成后才进入正式语料准备、Cloud Readiness 与四卡 B07-B；不直接开始正式预训练。

### 2026-11-26 — B07-A.2 真实小语料 Pilot 验收

- 源码基准：`162254.zip` + 用户确认已覆盖 B07-A.1 四份文档；新增执行脚本 `run_real_corpus_local_pilot.sh`（云端项目根目录）。未提供新源码 ZIP 或 Git commit，不将文档覆盖视作源码重验。
- 原始证据：`real_corpus_local_pilot.log`（建议保存于项目根目录），SHA256 `dd42d6f509848bf5fb2442d11fd32f38b83c3fd206639310c606b1549ca9b6b2`；上传的 `(1).log` 与原日志逐字节一致，仅为同一次实验。实验目录 `/root/rivermind-data/llm_local_pilot/b07a2_20261126T083337Z_wOshCw`。
- 实际命令：`bash run_real_corpus_local_pilot.sh`（可通过 `set -o pipefail; bash run_real_corpus_local_pilot.sh 2>&1 | tee real_corpus_local_pilot.log` 复验）；脚本复用现有 workflow06/05/04 及 Step00–05，未安装依赖或修改训练算法。CPU 在线，单卡 CUDA FP32 离线复用；独立准备目录、Run ID `pilot_cpu`/`pilot_gpu`。
- 原始语料：`hf://datasets/Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet`；6,357,543 bytes；文件 SHA256 `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`。确定性文档 hash split，seed 42、val_ratio 0.1，train_limit 1000、val_limit 200。脚本断言精确全文 train/val overlap=0；不等同完整污染审计。文档上限导致最终比例不必等于 90:10。
- 模型：91,968 参数，vocab 280、context 32、DP=1、FP32、compile=False，micro batch 2、accumulation 2；128 tokens/step，4 steps（512 训练 Token 位置/次）。

| 实测项 | CPU | 单卡 CUDA |
|---|---:|---:|
| Train 文档 / Token / 样本 | 1000 / 392590 / 12268 | 相同 |
| Val 文档 / Token / 样本 | 200 / 78027 / 2438 | 相同 |
| Train / Val 可用 Token | 392576 / 78016 | 相同 |
| Step 1–4 Training Loss | 5.6434 / 5.6625 / 5.6142 / 5.6395 | 显示精度相同 |
| Step 2 Val Loss / PPL | 5.6350 / 280.0582 | 5.6350 / 280.0584 |
| Step 4 Val Loss / PPL | 5.6310 / 278.9459 | 5.6310 / 278.9462 |
| 暂停/恢复/最终 checkpoint | Step 2 / Start Step 2 / Step 4 | 相同 |
| 推理 | `The history offfffffff` | 相同 |

- Tokenizer SHA256 `ead8596fbf5637cbe4a0b7c4601cebf2e127e0dafbeafffd376bad21bdc04bc2`；Dataset SHA256 `179e73e1562185a6d2c28969c29d74677a18bf15b57def11906fa1efabfdd598`（包含 validation）。CPU/GPU source identity、统计及两种指纹相同。脚本检查准备/数据 `_SUCCESS`、非空样本、固定 HF URL、manifest completed、sessions paused/completed、step2/4 checkpoint 文件存在、tokenizer snapshot 及推理结果；最终两次 PASS，GPU `HF_HUB_OFFLINE=1` 路径复用成功。
- 结论：B07-A.2 功能验收通过。日志与脚本核对，不是直接审阅云端二进制或重跑。短训练生成无意义、PPL 接近词表大小正常；不证明模型质量、CPU/GPU 位级等价、正式规模吞吐或四卡 BF16。GPU 离线路径成功不意味着独立冷缓存下载或正式规模缓存可靠性已验收。
- 风险：HF 报过去 30 天 egress 较高，可能限速/阻断；本次下载成功。正式数据先核验版本/文件/许可/容量，分批下载；数据盘释放实例不保留，先归档脚本、日志、配置、manifest、审计及关键 checkpoint（按需）。
- 下一任务：B07-A.3.1 Corpus Selection，复核 B03 三组候选来源及历史参考映射；正式语料清单、BPE 字符预算、Token 预算仍未冻结。随后分批下载、划分与审计、正式 BPE/Dataset、Cloud Readiness、四卡 B07-B；B08 仍 No-Go。

### 2026-11-26 — B07-A.3.1–A.3.2 候选语料及预算预检

- MiniMind `jingyaogong/minimind_dataset` 固定 revision `f66c92ca277fe7a71a217a1d1e8d43a84684f934`，`pretrain_hq.jsonl`；FineWeb-Edu `karpathy/fineweb-edu-100b-shuffle` 固定 revision `4c8f30d6756da75362432a4d5569e1b229263b71`，Train `shard_00000–00079.parquet`（EXP002）/ `00000–00239`（EXP003），Validation 01822、Calibration 01820、Test 01821。后两组共享原始分片。参考历史精确对应及语料许可尚待核验。
- 用户运行 `bash check_formal_corpus_budget.sh 2>&1 | tee corpus_budget_report.txt`；HF endpoint `https://hf-mirror.com`；`[PASS] Candidate remote paths and sizes resolved`，MiniMind 预期及远端 SHA256 同为 `82b19375460d44feb15937ea3712121b5292271cf18eb87407b6d3e27427c18b`。仅元数据查询，不证明文件正文已下载。

| 范围 | bytes | GiB（日志显示） |
|---|---:|---:|
| EXP001 | 1,627,188,411 | 1.515 |
| 首批共享（8文件） | 2,284,728,711 | 2.128 |
| EXP002 Train + Eval | 7,804,063,655 | 7.268 |
| EXP003 Train + Eval | 22,844,340,246 | 21.275 |
| 全部共享（244文件） | 24,471,528,657 | 22.791 |

- 资源实测：56 logical CPU，MemTotal 263977672 kB，MemAvailable 253115800 kB，项目盘 19.49 GiB，数据盘 196.26 GiB。用户明确忽略历史容量缺口，硬盘/RAM 按需扩容；正式训练计划 4 × RTX 6000（具体型号未确认），当前节点仅为验证/数据准备。所有 YAML 仍是候选，不根据临时节点容量缩减数据或模型。

### 2026-11-26 — B07-A.3.3.1 首批原始语料下载验收

- 执行 `./download_formal_corpus.sh first 2>&1 | tee corpus_download_first.log`；用户终端记录 `RESULT: PASS — 8/8 raw files verified by size and SHA256`。MiniMind 完整文件 + FineWeb Train 00000–00003 + 三评估分片 01820/01821/01822，共 2,284,728,711 bytes。全部实际下载成功，未报告失败；HF egress 警告仍存在。
- 清单 `/root/rivermind-data/llm_experiments/reports/raw_corpus_first_verified.json`；原始缓存可复用但先校验，不自动删除损坏文件。EXP001 下载完整，EXP002 尚余76片，EXP003 尚余236片（包含前者）；不能将二者相加。
- 本次仅根据用户日志验收文件完整性，未直接重新哈希云端原始数据。未开始正式 BPE 或 GPT 训练。

### 2026-11-26 — B07-A.3.3.2 MiniMind 四组划分及 FineWeb 首批内容审计

- 用户执行 `bash audit_first_corpus.sh 2>&1 | tee corpus_audit_first.log`；8个原始文件身份复核通过；输出 `/root/rivermind-data/llm_experiments/corpus_audits/first_20261126T090901706157Z`。固定 seed42、内容哈希 99/0.5/0.25/0.25%；Train 内重复保留，评估集精确去重。

| MiniMind split | 文档数（去重前） | 字符数（去重前） | UTF-8 bytes（去重前） | 内部重复 | 保留文档 |
|---|---:|---:|---:|---:|---:|
| Train | 1398764 | 569218403 | 1585207644 | 816 | 1398764 |
| Validation | 7256 | 2940035 | 8187408 | 2 | 7254 |
| Calibration | 3559 | 1446615 | 4027426 | 1 | 3558 |
| Test | 3524 | 1434233 | 3994392 | 1 | 3523 |

- 共 1,413,103 个 Reader 有效文档；Train 重复约0.0583%；四组跨集合精确全文重合为0。统计范围为 Reader 输出，不推断原始缺失记录数。MiniMind Train 可以进入候选 BPE，但未生成正式 Tokenizer。

| FineWeb split（首批） | 文档 | 字符 | UTF-8 bytes | 内部重复 |
|---|---:|---:|---:|---:|
| Train（4片） | 212992 | 1009162322 | 1014424434 | 210 |
| Validation | 53248 | 251834213 | 253121739 | 11 |
| Calibration | 53248 | 251226180 | 252532634 | 17 |
| Test | 53248 | 251906592 | 253225872 | 17 |

| FineWeb 首批跨集合 | 精确全文重合数 |
|---|---:|
| Train / Validation | 110 |
| Train / Calibration | 100 |
| Train / Test | 99 |
| Validation / Calibration | 29 |
| Validation / Test | 32 |
| Calibration / Test | 30 |

- 日志明确 `FineWeb overlaps reported, not final acceptance`。不能将各 pair 数相加当作唯一重复文档数，也不能把首批统计外推为完整240片的结果。正式方案扫描全部240片，保留 Train 原文本、从三评估集移除 Train 重合并按 Validation→Calibration→Test 优先级去重，两个英文实验使用相同清理评估文本。仍需完整清理后重新验收；近似、子串污染及许可另行确认。

### 2026-11-26 — All-in-One 正式数据准备交付（尚未确认合并/执行）

- 交付 `B07_Formal_Data_Preparation_All_In_One.zip`（5文件）：新增 `run_formal_data_preparation.sh`、`Workflows/Phase_B_Base_Model_Scaling/workflow08_prepare_formal_corpus.py`、`README_正式数据准备.md`；替换 `Workflows/Phase_B_Base_Model_Scaling/workflow05_prepare_experiment_data.py`（新增可选 `existing_tokenizer`，默认流程不变）；附原版 `download_formal_corpus.sh`。不改 Step00–05、依赖或三个候选 YAML。无新完整源码 ZIP/commit，不能把交付标记为已合并。
- 默认执行：MiniMind 重新划分 → EXP001 BPE 5M/10M 字符 → 6400词表筛选 → 完整编码 → 候选两倍 usable_train_tokens；再补齐剩余236 FineWeb 分片 → 扫描240片清理共享评估集 → EXP002/003 各自跨80/240训练分片抽样、10M/20M字符 BPE、65536词表候选、完整编码；保留候选预算 3,711,959,040 / 11,219,763,200 tokens。BPE 仅使用 Train，Calibration 固定样本用于筛选，Test 不用于筛选。达到完整词表且 roundtrip 通过后按最高 bytes/token 选择，平局较小字符预算；不代表最终模型能力最佳。
- 静态 `workflow07.check_plan`、数据指纹和候选预算检查；每组验收后写 `EXP00x_accepted.json`，全部通过后生成 `final_summary.json`、`tokenizers_and_reports.zip`。默认根目录 `/root/rivermind-data/llm_experiments/formal_preparation/formal_v001`。同一 run-id 策略固定；重跑复核已验收产物，未完成 BPE/Dataset 需重建，不支持从任意 merge 恢复。
- 交付记录：Bash/Python 语法及模拟划分/抽样/评估集去重检查通过；交付环境缺 tiktoken/PyArrow，未真实执行完整 BPE、Parquet、Dataset 集成或全量回归。本次文档更新未重新测试。需要在云端对修改后 Workflow 进行专项和必要回归；正式规模性能、原生 BF16、四卡、NCCL 故障传播、Windows launcher、许可等保留待办。
- 下一任务：用户解压并执行 `bash run_formal_data_preparation.sh 2>&1 | tee formal_data_preparation.log`，获取各组验收 JSON、summary、BPE trials、dataset_stats 及静态计划证据。不要提前租四卡做耗时的数据准备。轻量备份不含源文件和 Dataset；迁移时保留完整准备目录、来源及评估证据并重新绑定路径、复核指纹。正式训练仍为 No-Go。

## 3. 后续追加模板

```markdown
### YYYY-MM-DD — 阶段 / 任务名
- 基准源码 / commit：
- 问题与目标：
- 候选方案与最终决策（原因）：
- 新增 / 修改 / 删除文件：
- 实际运行命令与环境：
- 测试输出及证据位置（通过 / 失败 / 跳过 / 未运行）：
- 已知限制及遗留事项 ID：
- 交付及用户合并状态：
- 下一任务：
```

不要在回填记录中伪造尚未获得的终端日志。修正旧结论时追加说明并保留旧证据。

### 2026-11-26 · DP01–DP05 候选代码交付
基准 `203925.zip`。新增 corpus04/data08/workflow09/test_phaseb11，替换 data00/data07/workflow05/workflow08。未改变依赖、模型、训练、推理及数据索引协议。采用 ProcessPoolExecutor spawn、原 Reader/tiktoken/NumPy/SQLite、SHA256 分片缓存；固定顺序合并后全局建索引。真实环境验收待完成。制作环境新增测试 6 passed、3 skipped；相关旧测试31 passed、1 failed、3 errors（缺 PyArrow/tiktoken），非完整回归。正在运行的 formal_v001 不变。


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

### 正式语料与已验收产物（归档报告级核验）

Raw manifest `reports/raw_corpus_exp003_verified.json`：UTC 12:14:26，244文件，24,471,528,657 bytes（约22.791 GiB）。ModelScope 补齐日志保留，原始固定来源身份仍需迁移时实际复验。

| 指标 | EXP001 | EXP002 |
|---|---:|---:|
| 模型参数 | 104,030,976 | 184,830,720 |
| Vocab | 6,400 | 65,536 |
| 选中 BPE 字符预算 | 10,000,000 | 20,000,000 |
| 候选 BPE 耗时(s) | 223.003 | 19.753 |
| Calibration B/token | 4.528151 | 4.870639 |
| Train documents | 1,398,764 | 4,269,056 |
| Train tokens | 350,781,894 | 4,244,519,648 |
| Usable train tokens | 350,781,440 | 4,244,518,912 |
| Val documents | 7,254 | 47,700 |
| Val tokens | 1,809,181 | 47,470,115 |
| Planned tokens | 701,562,880 | 3,711,959,040 |
| Max steps | 10,705 | 7,080 |
| Warmup steps | 535 | 354 |
| Effective epochs | 2.0 | 0.87453 |

两组 `*_accepted.json` 各引用7份证据，已逐份核对归档 bytes+SHA256，14/14 匹配；两份 `prepared/tokenizer.json` 的 SHA256 与 marker stats 匹配。`formal_training_frozen` 均为 false。候选训练预算不是最终 GPU 训练配置。EXP001 目录 `EXP001_eix_di_l/prepared`，EXP002 `EXP002_4r1qb1d0/prepared`。完整 Dataset、原始语料及清理后的文本未归档，不能直接在本地据此复算实际 Dataset 指纹。EXP003 仍待正式 BPE 与建库，不能默认复用 EXP002 tokenizer（独立实验）。

| ID | Dataset SHA256（marker） | Tokenizer SHA256（已复算） |
|---|---|---|
| EXP001 | `830566ea3b97f5f555644735c93e3f1e044336d1f01bed4d74558277f9c1a1a3` | `f22703d1d4cec612a421a268bf1161f6ec30839b7126a05a301f1c62f3ad17a3` |
| EXP002 | `83b47e9592fbb0c568ccec621658ff422029c25d1e8f5b2b56d64ac69af738b6` | `5090cdd4326839d478ad854c0d0eab802cc05a13d7ba03ac3bda1717f2edeb2f` |

FineWeb `fineweb_split_zsd7fnpd/split_report.json`：扫描240个 Train 分片，Validation→Calibration→Test 优先级精确去重，Train 保留。清理记录：

| Split | 原始 | Train overlap removed | Eval duplicate removed | Retained |
|---|---:|---:|---:|---:|
| validation | 53,248 | 5,540 | 8 | 47,700 |
| calibration | 53,248 | 5,401 | 34 | 47,813 |
| test | 53,248 | 5,569 | 64 | 47,615 |
| 合计 | 159,744 | 16,510 | 106 | 143,128 |

共移除16,616篇（10.40%），unique_train_eval_matches=16,480；重复出现次数不等于唯一哈希数。清理范围为精确全文哈希，未验证近似重复、语义重复或子串污染。EXP002 审计报告 train 内重复81,905篇（保留），train-val/train-benchmark/val-benchmark 精确交集均0。实际 clean 文件需依照 split report 中的 bytes/SHA256 在云端复验，不仅检查目录存在。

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

### 本次记录增量

保留 v001 暂停、DP05 实测及早期报告验证的历史时间线；新增 Workflow10 交付、实际测试、只读验收、EXP003 并行建库和统一 PASS。当前版本为笔记更新，不改变源代码、训练预算或实验结果；后续以最终归档中的实际数据补齐尚未知字段。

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

### Git / 打包记录

- Commit ID：`64da3e9907b4525fc76f6d4fea04dffe76c2cd73`（短哈希 `64da3e9`）。
- 本轮落地打包：`LLM_From_Scratch_to_Chat_20261126_232455.zip`（约11MB，含冻结后笔记与本地证据目录；`*.zip` 证据本体仍由 `.gitignore` 排除，见 `Verification_Evidence/B07_A3_Final_Acceptance/README.md`）。
- B07-A.3 冻结 ZIP 仍为 `LLM_From_Scratch_to_Chat_20261126_230626.zip`；本包不替代该冻结基准，仅作为提交落地快照。

## 2026-11-27 — B07-B All-in-One 合并入库（最新）

### 1. 合并方式与边界

- 采用代码直接合并 + 文档增量合并 + 历史证据保留：新增 Workflow11、`final_training_readiness.yaml`、`test_phaseb13`、`README_Final_Training_Readiness.md`、`B07_B_implementation_validation.txt`；替换 `workflow02`/`workflow07`；四份开发笔记仅末尾追加 All-in-One 段落。
- 保留既有 B07-A.3 记录、`Verification_Evidence/`、Final Acceptance README、`outputs/verification/`；不修改 Step00–05、`uv.lock`、正式数据身份。
- B07-A.3 冻结 ZIP 仍为 `LLM_From_Scratch_to_Chat_20261126_230626.zip`；本合并不替代该冻结基准。B08 仍 No-Go；持久备份、目标迁移、GPU 验收与正式配置冻结尚未执行。

### 2. 当前验收清单增量

- [x] B07-B All-in-One 候选代码合并入库（Commit `51400d2`）。
- [ ] 锁定环境专项/全量复验；333 项持久备份与 verify-data；目标节点迁移、路径重绑与真实 batch 验收。
- [ ] Workflow11 目标 GPU 集中验收（显存/吞吐/续训/推理）；人工确认独立备份后才考虑释放源实例。
- [ ] 正式训练预算、配置与评估协议冻结后，B08 才 Go。

### 3. Git / 打包记录

- Commit ID：`51400d2a4e8305647fb3e68ba28d171a4f95093b`（短哈希 `51400d2`）。
- 本轮落地打包：`LLM_From_Scratch_to_Chat_20261127_000358.zip`（约 11.1MB，395 条目，CRC PASS；SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。
- B07-A.3 冻结 ZIP 仍为 `LLM_From_Scratch_to_Chat_20261126_230626.zip`；`64da3e9` / `232455.zip` 记录保留为上一轮落地快照。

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
- `PASS_PENDING_MANUAL_FREEZE` 只覆盖当前 selected_experiment，非正式授权；`formal_training_authorized=false`。旧三组执行示例及 Windows 验收要求仅为历史。详见[当时的训练前验收说明](History/Training_Readiness_20261127.md) 与本轮执行手册。


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

基准 `LLM_From_Scratch_to_Chat_20261127_130423.zip`，commit d36e41c 的快照；293 项项目文件与上一正式发布清单一致，另有 SNAPSHOT_IDENTITY.txt 快照元数据。本轮改动集中于运行时配置、训练入口、Checkpoint 兼容、Benchmark、Workflow11、专项测试和笔记；冻结数据模板/Evidence/uv.lock 不变。用户旧版云端265项回归、333项数据、双卡28GiB测试 PASS。诊断 det_auto 通过不等于新源码已验收。新版本 MacBook 发布及目标 GPU 无追踪验收待执行；正式训练未授权。

## 2026-11-27 — B06.14 / EXP001 云端技术验收通过（历史快照：独立备份前）

- MacBook：`outputs/mac_b0614_20261127T051504Z_78273/local_report.json`；用户终端显示 `LOCAL PASS` 与 `SOURCE RELEASE PASS`，25 个替换、2 个新增文件已应用。新版 pytest 的精确通过/跳过数量尚未提供，不沿用旧版265项作为新版实测数量。
- 正式发布：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip` 及同名 `.release.json`；云端实际部署 `/root/rivermind-data/source_releases/B0614_e79e352a247664b6/LLM_From_Scratch_to_Chat`，发布身份检查 PASS。完整发布 SHA256 和原始 ZIP/receipt 尚未提供本次独立复核；目录名中的哈希前缀不是完整哈希。
- 云端报告：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/readiness_report.json`；用户上传终端日志显示 `GPU_PASS_BACKUP_REQUIRED (B08 NO-GO)`、`strict_repeat=PASS`、`strict_resume=PASS`、`backup_verified=false`、`formal_training_authorized=false`。
- 候选配置：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/EXP001_formal_candidate.yaml`；报告记录 SHA256 `dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710`。候选文件本身尚未提供，正式冻结前须按实际文件及报告核对。

开发过程：旧版 MacBook/云端回归通过后，普通 BF16 真实规模续训在 grad_norm 与模型/优化器上失败；三组性能备选仍失败；A/A2 无恢复也不一致，实际 Batch 与 RNG 匹配；带追踪 det_auto A/B 通过。B06.14 将确定性策略纳入统一 Runtime、TrainingConfig、Checkpoint、Manifest、Benchmark 与 Workflow11，保留原容差和冻结数据。MacBook 更新发布后，目标 Linux 正式无追踪 A/A2/B 均通过，候选选中 BF16+DDP+deterministic+compile_model，micro16/accum4/global128。

实测短程136716.63 tokens/s，真实稳定144964.54 tokens/s；峰值 allocated/reserved 6645886464/7067402240 bytes；Pilot val_loss=8.572641372680664、PPL=5285.071212558654。预计净训练1.3443189h/5.3772757元（整机4元/h，不含额外开销）。没有实际正式训练结果。完整配置与性能见 B06.14 和 B07 笔记。

后续：独立备份 → 候选与证据核对、人工冻结及授权 → B08 → B09 → EXP002 → EXP003。最新状态不是正式授权。此次仅更新笔记，不修改训练源码、冻结数据或发布档案。

## 2026-11-27 — 独立备份通过与 EXP001 正式训练启动（历史状态）

证据边界：本节依据用户在本次对话提供的云端终端日志、此前验收笔记及 B08/OpenList 工具源码整理；未连接云服务器独立重跑。最后可见的训练状态为 Step 10，不代表此后实际进度。保留历史 GPU-only 报告及其 `formal_training_authorized=false`，不改写为正式许可。此次仅更新 MacBook 维护侧文档，不修改冻结源码、配置、数据或旧证据。

### 独立数据备份及故障恢复

- 冻结资产：333 项，62,157,003,149 bytes（57.89 GiB），inventory SHA256 `0f741fe7ecf9a836a27b2d6498f92a784f326efdfe605962ce9ac7b26d069129`，覆盖 EXP001/002/003。源数据留在 `/root/rivermind-data/llm_experiments`。
- 通过 OpenList 挂载 Quark，云端直传至 `/QuarkBackup/LLM_From_Scratch_to_Chat/formal_v002_backup_openlist`。不经 MacBook 转存；本地 TAR 对原始 333 项逐项校验，分为 63 个数据分卷（part000–062），另有 inventory、archive manifest，共 65 项。每项远端流式下载并计算 SHA256；不使用仅大小校验或抽样替代。全量上传与全量回验名义数据传输量约 115.78 GiB，未计重试及协议开销；不是实际计费流量。
- V1 单路上传/回验，先成功上传两份元数据及 part000。V2 默认 4 upload + 2 readback；首次复用 3/65，暂停时 11/65、8.38 GiB 已验证，日志有效吞吐 4.35 MB/s。SIGTERM 安全暂停，排空在途任务后保存进度，未强杀。
- 8 upload + 2 readback 试验：总带宽收益有限；阶段有效吞吐曾约 4.72–4.85 MB/s，但 6 个分卷 part042–047 出现 `PUT uncertain` 后 `ApiError`，OpenList 日志相应多条 PUT 在 30m0s 结束。重点怀疑超时和共享带宽，并不能确定是 Python、OpenList 还是上游接口单独造成。完成在途 part049/050 后 `FAIL: Transfer failed; verified progress preserved`，47/65、41.91 GiB 保留。
- 修复：停止旧任务后将云端外部 V2 脚本第147行 HTTPConnection `timeout=1800` 改为 `timeout=3600`，保留 `.py.bak`，py_compile 无报错；恢复 4 upload + 2 readback，PID 33039。复用已有归档与 47/65 进度，失败的六卷全部补传并 SHA256 PASS。两个参数同时调整，不能归因于单一参数。
- 最终日志 `PROGRESS 65/65 | 57.89/57.89 GiB verified | effective 4.31 MB/s | ETA 0.00h | uploaded 15.98 GiB, read back 15.98 GiB`；`ARCHIVE_READBACK_PASS`。最后一轮有效吞吐为该轮日志口径，不是整次备份平均速度。未测完整灾难恢复耗时，不宣称已从网盘重建整个原始目录。
- 凭证：`/root/rivermind-data/independent_backup_staging/quark_openlist_v002/quark_archive_backup_receipt.json`，同目录 `run_status.json`、`migration_inventory.json`、`archive_manifest.json`、`readback_progress.json`、`backup.log` 应保留。该凭证是独立归档回验证据，而非 Workflow11 原生 unpacked verify-data receipt；人工授权须明确接受。不得释放实例直至训练产物另行安全保存。

### B08 准备、正式授权与启动

- 正式发布基准保持 `LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip`，云端部署 `source_releases/B0614_e79e352a247664b6/LLM_From_Scratch_to_Chat`；候选 YAML SHA256 `dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710` 不变。B08 外部工具 `/root/rivermind-data/B08_EXP001.py`，虚拟环境 `/root/rivermind-data/venvs/llm_from_scratch_to_chat`，运行目录标识 `EXP001_B0614_formal_001`。
- `prepare` 已返回 `PREPARED_NOT_AUTHORIZED`；生成 `b08_exp001/resolved_plan.json`、`EXP001_formal_frozen.yaml`、`preparation.json`。
- `authorize --accept-archive-backup` 复核冻结源数据 SHA256、备份凭证及准备计划，返回 `AUTHORIZED_BY_OPERATOR — training has NOT started`。授权只覆盖 EXP001；历史 `preparation.json` 和 GPU-only 报告不覆盖。
- `start` 返回 `Target runtime identity PASS`、worker PID 35391，日志 `/root/rivermind-data/b08_exp001/train_20261127T112406251638Z.log`。日志名时间为 UTC 2026-11-27 11:24:06（UTC+8 19:24:06），不将其冒充独立计时测量。
- 首次 `status`：`preparation.json: PREPARED_NOT_AUTHORIZED`（历史准备状态）；备份 `ARCHIVE_READBACK_PASS`；授权 `AUTHORIZED_BY_OPERATOR`；训练 `RUNNING`；worker 存活；Step 10/10705 (0.09%)，loss 8.918522834777832，tokens/s 148564.03690032466，已处理 655,360 tokens；`Latest checkpoint: (0, None)`（尚未达到 1000 步）。尚无正式 Validation 结果、最终 checkpoint、长程稳定性或模型质量结论。
- 配置保持 104,030,976 参数，16层/768 hidden/8 Q/2 KV/FFN2048/SwiGLU/vocab6400；BF16 AMP + Native DDP + deterministic + compile，双 RTX4090，micro16×accum4×DP2 = global128，context512，seed42，Muon+AdamW，LR 3e-4，warmup535；10705 steps、701562880 tokens。初期窗口吞吐不是完整训练平均值。按已验收稳态 Pilot 144964.54 tokens/s 估算净训练 1.3443h、5.38元（4元/h），不含评估、保存、编译等；正式成本待实际 wall time 与账单。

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

### Git / 打包记录

- Commit ID：`1991959fce938cc37d3d780e36efda8427068ed6`（短哈希 `1991959`）。
- 本轮落地打包：`LLM_From_Scratch_to_Chat_20261127_193546.zip`（11,637,148 bytes，395 条目，CRC PASS；SHA256 `65d77bc5f53671d9e8b630291f69d7c62107c844710ba9bf1b4864109a928679`）。
- 正式运行发布基准仍为 `LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip`；本 ZIP 为 MacBook 维护侧笔记落地快照，不等于训练已完成。

## 2026-11-27 — EXP001 完成训练报告与 D++ 候选交付

- 用户补充：EXP001 正式预训练完成，尚无最终训练日志/指标/权重备份证据。此前 RUNNING 记录仅历史状态。
- 基于 201721 完整维护快照及用户提出的四项问题：独立 SFT Loop、Global Token Mean、共享 Checkpoint、独立 ChatEngine。新增 Step06/07、SFT pilot YAML 和专项测试。原 Step04 Pretrain Trainer/入口、Step03 GPT、Step05 Generator 字节不变；公共 loss/optimizer/checkpoint/inference loader 向后兼容扩展，pyproject 添加包发现/数据配置。
- 本次容器实际运行：72 passed、2 skipped（CPU PyTorch 2.10.0，2 项真实 tiktoken 测试跳过）；63 项原 Step03/04 测试通过，SFT 9/11 通过含双进程 Gloo 梯度与 resume。未执行全量项目、uv lock/sync、真实 CUDA/正式词表/训练验收。源码候选未获用户合并确认，不编造 commit。
- 详见 [SFT D++ 交付说明](History/SFT_DPP/README_SFT_DPP.md)、`Phase_C_SFT/C00_overview.md`、`Phase_C_SFT/C01_C07_sft_implementation.md` 和 `Phase_D_Chat_Pipeline/D00_chat_engine.md`。

### MacBook 合并与本地验证（后续）

- 用户确认将 `LLM_SFT_DPP_201721_replacement.zip` 落到维护分支；基准 `201721.zip` SHA 与 manifest 一致。三份笔记因先前打包记录提交与 before SHA 不完全匹配，按替换包覆盖。
- MacBook：`uv lock --check` 通过；`uv sync --locked --inexact --extra hf --group dev` 通过；`Test/test_phase_C` 11 passed；全量 `Test` 288 passed、2 skipped。不等于 GPU/NCCL 正式验收，不等于正式 SFT 授权。

### Git / 打包记录

- Commit ID：`a080339750f0179ed8ad7894ad3c040a0b0743f0`（短哈希 `a080339`）。
- 本轮落地打包：`LLM_From_Scratch_to_Chat_20261127_215433.zip`（11,696,787 bytes，424 条目，CRC PASS；SHA256 `e72c6825ba4d31bc53dfcf2386c3edd434aa1f659fa29d17ee2b76e7e09de0f6`）。
- 正式运行发布基准仍为 `LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip`；本 ZIP 为 MacBook 维护侧 D++ 候选落地快照，不等于正式 SFT 授权或训练已开始。

## 2026-11-27 — C01–C07 完整技术验收（当前）

### B08/B09 前置状态（221030 内的归档）

- `Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar` 内含 B09_report.md、native_validation.json、final_checkpoint_backup_receipt.json。记录 EXP001 10705 steps、701562880 tokens、最终 Val Loss 2.3211049747467043 / PPL 10.186924383593347；native validation replay 2.321105341911316 / 10.186928123872168；最终权重备份凭证 `EXP001_FINAL_BACKUP_READBACK_PASS`，本次没有访问远端重新回验。
- B09 状态 `B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`；blind_review.csv 仍需人工评审，不能把自动诊断或合成 SFT pilot 当作质量门槛。不同 tokenizer 的 PPL 不直接比较。正式 SFT 仍未授权。
### 实测验收记录（2026-11-27）

| 项目 | MacBook local | Linux local | Linux full |
|---|---|---|---|
| Python | 3.12.13 | 3.12.13 | 3.12.13 |
| SFT 专项 | 11 passed / 5.22s | 11 passed / 11.10s | 11 passed / 11.06s |
| 全量 CPU 回归 | 288 passed, 2 skipped / 49.44s | 288 passed, 2 skipped | 288 passed, 2 skipped, 2 warnings / 94.85s |
| Tiny 120 steps | 5.572168 → 0.002326 | 5.572169 → 0.002326 | 5.572169 → 0.002326 |
| 状态 | LOCAL_PASS_C06_C07_PENDING | LOCAL_PASS_C06_C07_PENDING | C01_C07_PILOT_TECHNICAL_PASS_C08_REVIEW_PENDING |

11 项专项包括真实 tiktoken、模板/Mask、全局梯度、CPU Gloo 与 resume、Chat/Streaming；全量 290 项中的 2 skip 为 CPU 回归主动屏蔽 CUDA 后的 Phase B CUDA 测试，不能记为通过，也不表示 CUDA 故障。专项 11 项已经包含在全量测试中，不叠加计数。

Linux 使用现有统一环境 `/root/rivermind-data/venvs/llm_from_scratch_to_chat`，项目 `/root/LLM_From_Scratch_to_Chat`，Python 3.12.13、PyTorch 2.15.0+cu132、Driver 580.119.02、双 RTX4090（每卡可见 49140 MiB），CUDA=True、GPU count=2、BF16=True。启动前数据盘剩余 72G。第一次 local 的 `uv pip check` 误查 `/opt/conda`；用户补跑显式 `--python` 检查 62 包 PASS，full 激活项目环境后同样正确检查 62 包 PASS；lock 64 packages，sync 62 packages checked。无需按 Pretraining/SFT 分建虚拟环境。

### 真实 EXP001 Pilot 及可复现性

- Base step 10705，SHA256 `94f40fe0039aedf7fb99bd8f7c9ef1de4b30a583ca9103bb30eef5c33f3047a4`，用户终端 `sha256sum -c` 返回 OK；真实资产检查与结束回验通过。Tokenizer SHA256 `f22703d1d4cec612a421a268bf1161f6ec30839b7126a05a301f1c62f3ad17a3`；SFT pilot dataset SHA256 `0a1f0e47aecb163b202a0811ca46b97fd49a385237cd91f33cea088b392d2895`。
- Pilot 使用合成对话；单卡 FP32 两步，双卡 BF16 Native DDP 三组四步（连续、重复、暂停2+恢复2）。按交付脚本生成配置：deterministic=True、FP32 梯度通信、AdamW、seed42、LR 1e-4、warmup0、eval/checkpoint interval=2；此前建议命令显式 compile、microbatch1、accumulation2、DP2/global batch4。实际 full 命令在粘贴中省略了中间参数，compile/批量等最终取值须由 `report.json` 与 `pilot.yaml` 核对，不把建议配置冒充实测配置。Triton 编译相关 warning 已出现。

| 指标 | 单卡 FP32 | 双卡 BF16（A/B/C 同日志值） |
|---|---:|---:|
| Step 1 train loss | 10.4822 | 8.7230 |
| Step 2 train loss | 5.5033 | 3.4968 |
| Step 3 train loss | — | 1.9477 |
| Step 4 train loss | — | 0.5792 |
| Step 2 val loss | 4.674016805795523 | 6.129206859148466 |
| Step 2 val PPL | 107.1271884658645 | 459.07190756333574 |
| Step 4 val loss | — | 3.605299867116488 |
| Step 4 val PPL | — | 36.79271512859712 |

双卡每步日志监督 token=15。A vs B 与 A vs C 均 `CHECKPOINT_AND_METRICS_PASS`，浮点 rtol=1e-4、atol=1e-5；交付比较器对 model/optimizers、关键训练及验证 CSV 指标比较，对任务身份、RNG、拓扑、数据身份及配置（排除输出目录）零容差比较。只证明本次配置和短程容差一致性，非 bitwise 或跨硬件保证。

独立 FP32 Assistant 评估：step4 loss=3.604724177947411，PPL=36.771540056711245；pilot checkpoint SHA256 `b908d0a0b069115125ea7e3907c55b9fc7a29102f68077f878d8b532a3cecc49`，模板 `messages_v1_system_into_user_assistant_end`。固定 prompts 生成 2 条，真实权重 streaming/接口与原始资产回验返回 `REAL_EVAL_AND_CHAT_INTERFACE_PASS (quality requires human review)`。不宣称生成内容正确、真实多轮质量合格或正式 SFT 已完成。

### Warning 与复验策略

- CPU DataLoader 的 fork 多线程警告：本次正常结束，记录，不为消除 warning 重构。
- DDP `broadcast_buffers` 弃用：保留当前已验收语义；将来迁移需核对初始化同步差异并回归。
- Triton 3.9 `TRITON_DEFAULT_FP_FUSION` 未设置时默认 ENABLED；建议正式配置明确记录或设置为 1 后复验，不能把尚未设置的变量写成实测值。
- 不重复已通过的同版本 CPU/GPU 技术验收；源码、依赖、硬件拓扑、正式性能配置有实质变化时按影响范围复验。
### 证据与归档边界

- 维护源码基准：`LLM_From_Scratch_to_Chat_20261127_221030.zip`，SHA256 `99ecf008c3416c69853de067b4ff0fe51888a2bfec9bf3006687e4adeb3f3a9a`；随后合并 `C01_C07_workflow_221030_patch.zip`，用户已执行模块入口。尚无包含后续笔记与脚本的完整新快照或新 Git commit，不编造发布身份。
- MacBook：`Verification_Evidence/C_PreC08/20261127T141818_827379Z/report.json`。
- Linux local：`/root/LLM_From_Scratch_to_Chat/Verification_Evidence/C_PreC08/20261127T142458_787278Z/report.json`。
- Linux full：`/root/rivermind-data/sft_verification/C_PreC08/20261127T143411_077434Z/report.json`，同目录保存阶段日志、JUnit XML、tiny、real/assets、pilot.yaml、训练 CSV、checkpoint、assistant_eval.json 和 chat_generation.json 等。验收脚本最终状态已从用户终端日志确认；原始报告、配置、Checkpoint、生成内容尚未独立取得并复核，证据包下载和独立归档未确认。
- 本次文档更新不执行新训练、不修改冻结 B0614 发布、模型资产、历史验收报告或任何 Python/YAML；仅基于已上传的 221030 归档、工作流补丁源码与用户终端日志整理。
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

## 2026-11-27 — C08 精简正式训练准备（当前执行方案）

用户明确要求尽快进入单组正式 SFT，不再展开多个独立实验或重复已完成的技术验收。以 [C08 正式训练实施说明](Phase_C_SFT/C08_formal_sft_training.md) 为当前执行依据，原规模 Pilot 计划仅作为历史记录。采用固定 revision 的 MiniMind2 `sft_mini_512.jsonl`；保留 D++ 与真实 EXP001 Base/Tokenizer，默认 BF16+DDP+compile+deterministic、AdamW、LR 5e-5、global batch 64、约 1 遍数据。实际 max_steps 由有效训练样本计算。正式训练首 20 步即计入同一任务，正常则严格续训，无独立 Performance Pilot。

- [x] 用户报告已合并 C01–C07 GPU PASS 更新笔记；既往技术验收保持有效。
- [x] 新增正式数据准备/配置生成/前置检查 workflow、策略模板、专项测试；方案 C 已合并同步。
- [x] 云端 `prepare` 与操作者 `check --reviewed` → `C08_READY_FOR_FIRST20`。
- [x] 正式首 20 步完成；**决策：不重做数据，从 step 20 续训**。
- [ ] 续训至 18262；异常时针对性修复，不跨配置恢复。
- [ ] 最终 SFT checkpoint 独立备份及 C09；Phase D/E/F 后续执行。

后续进展见文末「MacBook/云端：C08 正式准备、首 20 步与方案 C 落地决策」。


## 2026-11-27 — C08 数据准备方案 C

用户选择 tiktoken 多线程批量编码 + 单次写入。保留全局顺序去重与划分、原数据格式和训练配置；新增线程/批大小参数。CPU Phase C 17 passed / 3 skipped（缺 tiktoken）；小语料旧新版 14 个非报告文件逐字节相同，原审计字段相同。正式数据吞吐与真实词表批量验证待用户环境执行；不重复 GPU Pilot。详见 `Phase_C_SFT/C08_formal_sft_training.md`。

## 2026-11-27 — MacBook/云端：C08 正式准备、首 20 步与方案 C 落地决策（最新）

维护侧已合并并同步：`C08_Formal_SFT_Preparation_20261127.zip`、`C08_SinglePass_Parallel_Encoding_patch.zip`（SHA256 `28302a74492d14fca842439ffec980a593b83ff2ec624429b1569d98ddbc7ba2`）。本地 `test_phasec02_formal_sft` 在方案 C 后 **9 passed**；代码已 rsync 至 `/root/LLM_From_Scratch_to_Chat`（未用 `--delete`，保留云端证据与训练产物）。

### 云端实测（EXP001-SFT formal_001）

- Raw：`/root/rivermind-data/sft_raw/manual/sft_mini_512.jsonl`，SHA256 `475039fa9b80ad365bc23d837b1a7695c7c680d950713a91359621fbb7607852`（HF 直连失败，经 hf-mirror/`--raw-file`）。
- `prepare` 完成：数据 `/root/rivermind-data/sft_datasets/exp001_minimind2_mini512_v001`；run `/root/rivermind-data/experiments/exp001_minimind_104m/EXP001_SFT_formal_001`；状态 `C08_DATA_AND_CONFIG_READY_REVIEW_PENDING`；train 1,168,743 / val 5,668；`max_steps=18262`。
- 操作者确认后 `check --reviewed` → `C08_READY_FOR_FIRST20`，`formal_training_authorized=true`。
- 正式首 20 步已跑完并停止：Loss 2.800 → 2.537；稳态约 0.28 s/step；`checkpoint_step_20.pt` 已落盘；进程空闲。全量续训尚未启动（剩余约 1.5–2 小时量级）。

### 方案 C 与当前 run 的关系（决策）

- **不重做** formal_001 数据；不另开目录覆盖已发布 Dataset。
- 理由：方案 C 改的是准备侧编码吞吐，小语料旧/新逐字节一致，`TEMPLATE_VERSION` 与训练器（post05/post06）未改；重做只会打断已启动的正式 run，收益有限。
- **后续步骤/以后实验**：新语料或 EXP002/003 的准备走方案 C（更快）；Chat/评估仍用同一模板拼装。若需“新流程重出数据身份”作归档，另开目录（如 formal_002）旁路验证，不覆盖本 run。
- 当前应从 `checkpoint_step_20.pt` 严格 resume 至 18262；不要因源码补丁重跑 prepare/check 去改正在使用的 YAML/数据路径。

## 2026-11-28 — Phase D C-Lite 候选实现与 CPU 验收

- 输入：101351 原始完整 ZIP，直接解压开发，保持 Step00–06、训练 YAML、pyproject/uv.lock、历史证据不变。未生成 Git commit，未声称用户已合并。
- 决策：结合 Nanochat 独立引擎、MiniMind 消息列表、CS336 任务评估思想。保留现有 ChatEngine/CLI/Eval，新增 chat04_context；共享训练模板版本不变。
- 上下文：渲染完整输入验证，按最旧 user/assistant pair 裁剪并重新渲染原始 system；当前 user 不截断；固定评估严格拒绝超长，连续评估采用自动裁剪。
- 请求级参数：max_new_tokens、greedy、temperature、top_k、seed；top_k/seed 显式 None 与继承默认值区分。CLI 新增 system/采样选项、中断时不提交历史，reset 保留 system。
- 评估：兼容原 messages JSONL，新增 user_turns；使用模型自己的回答组成下一轮；空答复显式终止并记录。无自动评分。
- 新增 Phase D 21 项测试；CPU 实测 38 passed / 3 skipped in 9.91s（Python 3.13.5，PyTorch 2.10.0+cpu，缺 tiktoken），一键 Workflow 输出 `D01_D05_LOCAL_PASS_D06_PENDING`。证据：`Verification_Evidence/Phase_D_C_Lite_CPU/`。
- C08 source_digest 覆盖 Step07；不将此补丁同步至运行中的正式训练工作树。MacBook 安装与真实 tokenizer 回归、最终 SFT checkpoint 集成及人工质量评估仍待执行。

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

详细资产、云端路径、证据和实际命令见 [C08](Phase_C_SFT/C08_formal_sft_training.md)、[C09](Phase_C_SFT/C09_sft_evaluation.md)、[D01–D06](Phase_D_Chat_Pipeline/D01_D06_chat_implementation.md)。本次仅更新 Markdown；不修改历史验收 JSON、Python、YAML、依赖、模型或数据，不声称完成新的测试、Git 提交或异地备份。


## 2026-11-28 — C09/D06 联合准备及 E/F 设计交付

基于111133与前一次笔记更新，新增固定协议、联合验收Workflow、6个专项测试、联合操作/评分笔记及 E00/F00 设计。交付环境实测44 passed / 3 skipped，专项6/6；正式模型未加载。核心Step00–07、训练配置及依赖锁不改。E/F不新增尚未实现的代码空壳；下一步待外部备份通过后同步实际最新维护树并执行正式验收。


## 2026-11-28 — Phase F 采用 C-Lite+

- 用户确认已合并 All-in-One 联合准备包；正式选择 C-Lite+，替代此前 F00 C-Lite Serving。Phase D 的 C-Lite Chat Pipeline 保持不变。
- 参考历史 Nanochat WorkerPool、MiniMind2 OpenAI-style API、CS336 推理职责分离；单 ASGI 进程、每卡模型副本、N=1/2 共用调度、有界 FIFO、独立请求 RNG/KV Cache；不引入分布式推理通信和动态 batching。
- F00 替换；新增 F01–F04 实施契约，明确生成元数据、取消、回压、故障及验收；E00 补充引擎级和服务级性能边界；同步本路线图、日志与清单。
- 本次只更新 Markdown；未创建未实现的 Python 空壳、未安装 Serving 依赖、未修改训练或 Chat 源码、未执行新的 CPU/GPU/HTTP 测试。未获得新的正式评估/备份证据或 Git commit；不声称已部署。

## 2026-11-28 — C-Lite+ 部署代码候选

- 增加 Step05 可选采样观察/取消，Step07 PreparedChat/GenerationMetadata；旧返回接口保留。
- 新增 Serving 模块、静态网页、Phase F tests/workflows。独立 Serving pins，不改历史训练 lock。
- 实测25/25新增专项、联合124 pass/15 skip，FakeWorker 真 HTTP socket 断连与 benchmark 通过；浏览器受环境限制。证据目录 `Verification_Evidence/Phase_F_C_Lite_Plus_CPU`。
- 未取得正式模型/双 GPU/浏览器/性能放行；不更新历史训练源码摘要或旧计划，不推定夸克最终备份已通过。

## 2026-11-28 — 最新维护及本地验收状态（优先）

- 输入基准：`LLM_From_Scratch_to_Chat_20261128_123110.zip`，SHA256 `9bc689aaefa955e24d32b29403e71da3e091977187819ef9463e01cf9ed7471c`，加已由用户确认应用的 `C09_D06_Missing_Files_123110_patch.zip`（9个原始联合验收文件；SHA256 `d9ce632d610b76672a0e21765305c13be5f408247bf3128d61605d8b36ea74d3`）。这是本次文档补丁的输入基准，不是本轮验收后新完整 ZIP 或 Git 发布；未访问 MacBook 文件系统或 Git。此前源码/补丁身份仅作历史记录。
- EXP001 Base 10705/10705、SFT 18262/18262 完成；C09.02 正式 FP32 Assistant NLL `1.9959423281987552` / PPL `7.359134481466114` 已归档，**不重跑**。数据与监督范围不同，不直接比较 Base/SFT PPL。
- C09/D06 联合文件已补齐，`--prepare-only` 实测 24 cases / 29 planned turns，prompt SHA256 `22994664431c505e221fddd4bdf4700ada3b548ffa76c164e992178122a6e8a3`；正式权重生成、真实 tokenizer 预算及人工审核仍待执行。
- C-Lite+ 已实现。MacBook 独立 Serving 环境，Python 3.12.13；依赖检查38包兼容；联合139 passed / 0 failed / 0 errors / 0 skipped，22.74s，1条 AnyIO/PytestRemovedIn10Warning；原始状态 `F_CPU_PASS_GPU_PENDING`，`formal_smoke: null`。
- 真实 Chromium + FakeWorker 浏览器功能通过；HTTP benchmark 功能通过（no performance claim）。汇总状态建议 `F_CPU_AND_BROWSER_PASS_GPU_PENDING`，不是 Workflow 原始输出。F01/F02 CPU、F03 本地模拟模型浏览器功能和 F04 benchmark 工具功能完成；正式 CUDA 单/双卡、实际模型 Web/API、并发性能及部署放行仍待验收。
- 夸克增量最终回读及 C08 历史训练源码身份/归档未获得新证据；不得覆盖旧云端训练树。Phase E E00 设计完成，E01–E06 尚未实施；可在 MacBook 并行实现候选，不启动新正式训练。EXP002/003 不继承授权。
- 证据：`Verification_Evidence/C09_EXP001/assistant_evaluation.json`（输入 ZIP 内实际读取）；`Verification_Evidence/Phase_F_Deployment/20261128T043911_912976Z/report.json`、`serving_freeze.txt`、`browser_smoke.log`（用户终端报告，原件在 MacBook）；本补丁附独立终端摘录及汇总，不重建或覆盖原始报告。

本轮仅更新笔记和独立的操作者报告摘录；不修改 Python、正式配置、原始测试报告或权重，不声称重跑测试或已同步云端。

合并入库记录：Commit `6185b65`（`6185b650d1192079dc277d6a1e46e9273f5508de`）；打包 `LLM_From_Scratch_to_Chat_20261128_143923.zip`（13,078,515 bytes，620 条目，CRC PASS；SHA256 `b92a76615659aed98cc83d8296b9aacaa7afc43ec1d9b57353a9fea00353786e`）。含 D-Lite-V Universal 评估候选、本地验收笔记与 CPU 证据；不含 1.2G SFT 最终备份 tar；不等于正式 GPU/外部依赖接口/质量放行或夸克增量备份 PASS。

## 2026-11-29 — Stage01 BPE Core / Training Flow Separation（候选替换）

- 输入基准：`LLM_From_Scratch_to_Chat_20261129_111547.zip`，Git Commit `735da393ac2d86628b60d0dff25219bdc4cae1c8`，SHA256 `b1c4a98a310842f6d0d5a871be2e656f3fb3c07cc7d7e15fd028cedaa2e6ddee`。此前生成的 Stage01 Minimal 包未应用；本次直接基于上述最新快照实施，不叠加该包的其他简化建议。
- 将 `BpeTables`、`BpeTrainingState` 移入 `tokenizer01_bpe_core.py`。`BpeTrainingState` 统一管理数组双向链表、Pair 频率与位置、最大堆、最高频 Pair 选择、局部 Merge 和堆更新。
- `tokenizer03_train_bpe.py` 只保留 Pre-token 词频汇总、训练循环、词表/合并规则生成及 Special Tokens 注册；训练参数和停止条件保持不变。
- `tokenizer02_tokenizer.py` 改为直接从 `tokenizer01_bpe_core.py` 导入 `BpeTables`，不再依赖训练流程模块。`tokenizer03_train_bpe.py` 仍重新导出 `BpeTables`，保留旧导入路径兼容；`Step01_tokenizer.__init__` 改为从 core 导出 `BpeTables`。
- 同步更新 Phase A / Phase C 测试、C08 前置验证 Workflow 和 Step01 设计说明；增加 BPE Training State 与 `min_frequency` 专项测试。
- 容器侧验证：Python compileall PASS；BPE 核心、架构依赖与朴素参考算法对照 **10 passed**。当前容器未安装 `tiktoken`，未执行真实 Encode/Decode、Save/Load 和完整 Phase A/B/C 回归；这些须在 MacBook 环境验收。
- 本次只交付替换候选，不代表已应用到 MacBook、已 Git Commit 或已完成 GPU/正式语料验收。Stage00、历史 EXP001 Tokenizer、Checkpoint、Dataset 和冻结发布均不修改。


## 2026-11-29 — Stage02 Data Pipeline Minimal Refactor Candidate

- 输入基准：`LLM_From_Scratch_to_Chat_20261129_145306.zip`，SHA256 `e5a83c5bb9772656bdd760c584817e1f2986ce4f82a24c44fc9e907972bd1e39`，Git Commit `1f771253f00f77987126d3f905ffd25771b6f974`，Tree `6b408e5a63fbd245ed72b82b182dd278bc010dca`。
- Stage02 采用 Minimal 重构：DataConfig 编码参数改名为 `encoding_workers` / `encoding_threads`；删除未被生产调用的单文档编码接口及 EOS 参数；Document Index 固定单轮；IndexedTokenCorpus 增加文件长度和 Offsets 完整性验证；有限 DataLoader 移除无调用者的 DistributedSampler 分支并隔离 RNG；prepare_dataset 提前验证配置、明确拒绝不满足条件的并行请求，移除无用常量和模块执行入口。
- 保留 TokenBinWriter、Memmap、三种 Index、GPTDataset、Spawn Worker 路径重开、InfiniteCyclicBatchSampler、并行编码缓存及有序合并。
- 同步修改 Workflow、测试和 Step02 设计文档；没有修改正式实验 YAML、正式 Dataset、Checkpoint、历史验收报告或备份。
- 容器验证：compileall PASS；Stage02/DP/Index/并行数据准备专项 `43 passed, 6 skipped`。6 项跳过由容器缺少 `tiktoken`（5项）和 `pyarrow`（1项）导致；多进程测试出现 4 条 fork DeprecationWarning。Phase C 全量测试 `17 passed, 3 skipped`。
- 完整 Phase A/B/C 联合测试在收集阶段因缺少 `tiktoken` 出现 3 个导入错误；Phase B 全量测试在 120 秒限制内未完成。未将二者标记为通过。未运行 macOS Spawn、真实 Tokenizer/Parquet、大规模正式语料、CUDA/DDP/NCCL。当前容器依赖版本与项目锁定版本不一致。
- 状态：`STAGE02_PATCH_CANDIDATE_READY_MACOS_ACCEPTANCE_PENDING`。本次仅生成可校验补丁候选，未应用到用户 MacBook、未创建 Git Commit、未生成正式 Snapshot。


## 2026-11-29 — Stage03 Minimal Refactor Replacement Candidate

- 实施基准：`LLM_From_Scratch_to_Chat_20261129_195154.zip`；SHA256 `4a760bd17bd037ef8d1ca6aefc126ab90759504ac7be5c5d508995fd1e52c2bf`；Git Commit `fb7c319fb7088113ff8b5986dff03242d42fecef`；Tree `447fbd0f4cac2b2b18014fadf8d6e09f6505324c`。
- 用户确认架构决策：QK Norm 固定保留；Residual Scaling 与 Embedding Residual 保留为默认关闭的可选实验功能；SwiGLU 为默认 MLP，ReLU² 保留为可选 MLP。
- 生成 Stage03 Minimal Refactor 替换候选：Config 有限正数/布尔类型校验；KV Cache 容量、K/V shape/dtype/device 和状态一致性检查；GPT 统一 `configure_runtime()` 接口；Pretraining/SFT Trainer 改用公开接口；Step03 Workflow 支持显式 Dataset/Tokenizer/期望 SHA256 参数；补充对应测试及文档记录。
- 保留所有模型组件、计算顺序、参数名、`state_dict` 路径、正式实验 YAML 和 Checkpoint 格式。
- 当前状态仅为替换包候选；尚未应用到用户 MacBook，尚未运行其 `.venv` 测试，尚未 Git Commit 或生成新的 Snapshot。CUDA、正式 Checkpoint 加载及云端 GPU 验收待执行。


## 2026-11-30 — Stage03 MacBook Local Acceptance

- 实施基准：`LLM_From_Scratch_to_Chat_20261129_195154.zip`。
- 基准 Git Commit：`fb7c319fb7088113ff8b5986dff03242d42fecef`。
- Stage03 替换包 SHA256：`b57d70a988fc6f91b6441651b4997aeaa2f59c41152a7f076416cc8b5e8efb2f`。
- 补丁完整性、Check Only、11 个文件替换及 Git Diff Check 全部通过。
- MacBook 环境：Python 3.12.13，PyTorch 2.15.0，pytest 9.2.0。
- Python compileall：PASS。
- Stage03 专项测试：82 collected，80 passed，2 skipped，0 failed，8.24s。
- Phase A/B/C 全量回归：354 collected，352 passed，2 skipped，0 failed，59.69s。
- 相比 Stage02 新增 23 项测试，全部通过。
- 两项跳过均为 CUDA 专项测试。
- 真实语料 Functional Verification：CPU/FP32，11/11 PASS。
- Dataset：`outputs/verification/step02/v20261130`。
- Tokenizer SHA256：`cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e`。
- 验证模型参数量：139584。
- Train Loss：6.923357。
- Validation Loss：6.945240。
- Gradient Norm：0.806937。
- Cache/Full Forward 最大 Logits 绝对误差：3.5762787e-07。
- 保留全部已确认模型架构选项、正式实验配置和历史资产。

### Acceptance Evidence

- `Verification_Evidence/Stage03/phase_abc_full_regression_20261130.log`
  - SHA256：`01fd6a173a12a28c8cfa3743a70de41c1153a63ffeb31da6e8ee0a797e43efd3`
- `Verification_Evidence/Stage03/stage03_targeted_tests_20261130.log`
  - SHA256：`bf3186be7723fee74597c7eb25e72082c3ccd93e63606b0b1f41cd8eda207901`
- `Verification_Evidence/Stage03/workflow01_verify_model_20261130.log`
  - SHA256：`8c86893265fd8ac66dfab0cb2b95682a90153b220cdd03f7c7aacea5a93e0ccb`

### Acceptance Status

`STAGE03_LOCAL_PASS_GPU_PENDING`

MacBook 本地技术验收通过。云端 CUDA、正式历史
Base/SFT Checkpoint 兼容性及 GPU 技术验收仍待完成。
本次验收不构成新的正式训练或部署授权。
历史验收记录继续保留。


## 2026-11-30 — Stage04 Unified Minimal Refactor（实施候选）

- 唯一输入：`LLM_From_Scratch_to_Chat_20261130_085431.zip`，SHA256 `d7e69d65d90a606df9abaf8af7ab1ec6f3e3175650e0626d109c3dc6be933eb8`，Commit `04ea9ba3fc44c62ff61f88d7824609b1090f9245`，Tree `dcc35355e1e01793e45404e4d0fec5ac11b58f14`。
- A：TrainingConfig 有限数值、类型与 RNG seed 校验；Scheduler 拒绝非法 step；保持原配置字段与 LR 公式。
- B：DDP Only；移除 DeviceMesh、三维坐标、TP/PP/FSDP/ZeRO 规划；默认 Process Group，CPU Gloo / CUDA NCCL。旧 YAML 仅接受 DDP/TP=PP=1；旧 Resolved Config 和 Checkpoint topology 序列化字段保留。Global batch 仍由 micro batch × accumulation × world size 决定。
- C：新增 `pipeline07_base_trainer.py`；共享 DDP/AMP、batch、no_sync、optimizer 更新、Rank 0 异常传播、Checkpoint 与 train loop 调度。Pretraining mean 与 SFT global supervised token mean 的计算顺序、归一化、优化器算法和公开入口保留。
- D：Checkpoint 基础步数、optimizer 名称/组结构、模型 keys/shape、RNG 基础校验先于状态加载；保留 legacy 格式及缺信息警告。不是任意损坏 payload 的事务回滚；历史正式权重仍须独立验证。
- E：Monitor 复用 session metrics 构造；保留 CSV 字段、WandB 可选、日志截断、RNG 隔离及跨 Rank MAX 聚合。
- F：实验入口、相关 Workflow、跨阶段 SFT 与测试适配；`workflow00_verify_parallel_mesh` 替换为 `workflow00_verify_ddp_runtime`。Step04 真实语料 Workflow 可显式指定 Dataset、Tokenizer 与 SHA256。
- 不新增必装依赖；不修改 Stage00–03 核心模型、三组正式 YAML、历史归档、权重或验收证据；不启动正式训练。
- 状态：`STAGE04_PATCH_CANDIDATE_READY_MACOS_ACCEPTANCE_PENDING`。容器验证详情以替换包 VALIDATION_REPORT 为准；MacBook 锁定环境、真实语料、CUDA/NCCL、正式历史权重待验收。


## 2026-11-30 — Stage04 Unified Minimal Refactor v2（Infrastructure Simplification）

- G：统一 `list_checkpoints()` 与 `validate_training_output()`；按标准十进制 step 数值排序；拒绝非标准名称、符号链接等歧义输出条目；保留 Retention 对非标准条目的不删除行为。直接 Pretraining 允许恢复到空输出目录，SFT 与 Experiment Runner 仍须从原目录最新权重恢复。
- H：Runtime 提供共享 `set_seed()`、`run_on_main()`；保留原 Pretrain seed 导入路径与 BaseTrainer 方法；提前执行输出保护；SFT 仍独立处理父权重继承、任务身份和监督 Loss。单设备 SFT 保留原始异常类型，多 Rank 广播 RuntimeError。
- I：共享 `preserve_rng_state()`，异常时也恢复 RNG；Monitor CSV/WandB 字段与日志协议不变。
- J：原 085431 与 v2 CPU 合成 Pretraining/SFT 双向恢复及连续训练完整状态 6/6 精确一致；核心专项 198 passed / 4 skipped，另行 SFT 入口 1 passed。实际日志以交付包为准。
- 本轮不拆分新生产模块，不改变 Checkpoint/Dataset/Tokenizer 身份算法、优化器数学、正式 YAML 或依赖。保留有限 DataLoader 和 Legacy Checkpoint 路径。
- 容器全量 A/B/C 因缺 tiktoken 收集失败；D/E/F 候选与原始基准均 84 passed / 13 failed / 3 skipped，失败集合一致（Evaluation 配置身份问题），不得标为通过。MacBook 真实语料及 GPU/历史权重仍待验收。
- 状态：`STAGE04_V2_PATCH_CANDIDATE_READY_MACOS_ACCEPTANCE_PENDING`；未在用户 MacBook 应用或提交。
