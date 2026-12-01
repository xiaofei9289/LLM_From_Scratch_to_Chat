# Stage00–07 云端技术验收最终归档

**状态：`CLOUD_TECHNICAL_ACCEPTANCE_PASS` / `CLOUD_FINAL_INDEPENDENT_EVIDENCE_PASS`**

## 验收基准与范围

- 基准：`LLM_From_Scratch_to_Chat_20261130_182413.zip`
- Commit：`e134f42c611e69ebb89d93e981450927c48d5dab`
- Tree：`dde59a6ddfbc5ed4d252f2197cb2e6d91ff7ed84`
- SHA256：`beb0f7db694dda735f75614755bcd97ca1a540f6583c20c98a686031e648d86b`
- 2026-12-01，Ubuntu 22.04.5，2× RTX 4090（驱动报告每卡49140 MiB，非标准24GB配置），Python 3.12.13，PyTorch 2.15.0+cu132，NCCL 2.30.7。
- Training 复用原环境；Evaluation / Serving 新建独立环境；不改变历史正式训练资产。
- 本报告为离线证据审查；不宣称重新运行 GPU 或直接读取云端权重实体。

## 验收结果

- GPU00/01 发布和审计记录完整。GPU02–11：最终35个子任务 PASS，其中18个继承原验收。
- 原验收唯一 FAIL：E01 Hugging Face 网络不可达，完整保留；补充使用历史 hf_evaluation_cache，离线协议重放字节一致，未使用镜像。
- pytest：525 Training + 113 Evaluation + 28 Serving = 666 passed，0 failed/errors/skipped。CUDA 专项2项为重复专项，不计入666之外的独立测试数。
- NCCL、FP32/BF16 Native DDP、Resume、CUDA 专项、真实语料200步预训练、Inference、SFT、单/双卡 Serving 通过。
- 单卡/双卡 ASGI 各295项通过（590次额外测试执行，不宣称590个独立新用例）。
- 19项正式资产哈希记录两轮一致；完整资产实体未随证据归档。
- 历史 SFT Step 18262 Assistant Loss：原1.9959423281987552，本轮1.995942318306575；PPL 7.359134408668。

## Evaluation 指标（诊断，不是质量门槛）

- 6个任务、每模型196题，四模型784条记录；固定题目身份一致。

| Model | Correct | Accuracy | Normalized Accuracy |
|---|---:|---:|---:|
| own_base | 41/196 | 20.92% | 22.96% |
| own_sft | 44/196 | 22.45% | 25.00% |
| reference_base | 43/196 | 21.94% | 24.49% |
| reference_chat | 42/196 | 21.43% | 21.94% |

| Chat condition | Strict cases | Rule pass rate |
|---|---:|---:|
| native_chat_own_sft | 1/100 | 0.77% |
| native_chat_reference_chat | 2/100 | 1.54% |
| plain_text_own_base | 0/70 | 5.00% |
| plain_text_own_sft | 4/70 | 8.75% |

| Model | TTFT p50 (ms), 32/32 | Decode p50 (tokens/s), 32/32 |
|---|---:|---:|
| own_base | 17.57 | 62.97 |
| own_sft | 18.11 | 60.88 |
| reference_base | 13.28 | 81.71 |
| reference_chat | 12.70 | 85.42 |

- 四模型合计960次正式引擎测量。MCQ差异不构成统计显著性证明；Chat严格通过率低，工程通过不等同模型质量达标。
- 短程精度测试：FP32 10541.27 tokens/s，BF16 10379.92 tokens/s；仅5个正式 step、无额外优化组合，不代表正式训练吞吐。
- 不同模型/词表/实现的性能属于系统级比较，非单组件消融。

## 证据身份

- `run_20261201T011327_161317Z.tar.gz`：114 files；内部 113/113；SHA256 `0680647c09fc8408c03b83b814716757ca6a3ff71dd3fe980d8522c4bc94d101`。
- `run_20261201T014129_840975Z.tar.gz`：47 files；内部 46/46；SHA256 `5c79ab293e01c2f16ba787f2f6ece507aa7497e87e15f4c20e5568b763616b5b`。

原始归档、checksum、机器可读独立审查、归档脚本以及目录 SHA256SUMS 均保留。原 E01 失败不被覆盖。

## 后续边界

- 本次仅更新两份开发文档和新增证据，不改变生产源码、测试、依赖、配置、历史权重。
- 正式训练 `FORMAL_TRAINING_AUTHORIZED=false`；生产部署 `PRODUCTION_SERVING_AUTHORIZED=false`。
- EXP002 / EXP003 需独立正式训练准备和授权；EXP001 历史正式训练源码和成果不替换。
- 最终归档 Git commit 与新快照由 MacBook 生成并回读；归档提交身份以外部 receipt 为准，避免自引用哈希。
