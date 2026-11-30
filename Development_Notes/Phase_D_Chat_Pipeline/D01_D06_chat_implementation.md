# D01–D06 — C-Lite Chat Pipeline 实现与验收

## 2026-11-30 — Stage07 Minimal Refactor / Cache Only

本轮以171141冻结基准完成 Stage07 正确性加固。
不重写 Stage05 Inference、Stage06 Chat Template 或 Serving。

实施内容：

- ChatEngine 参数边界检查及局部重复逻辑精简。
- CLI 模型加载前参数预检查。
- Evaluation Checkpoint 与 Tokenizer 前后身份校验。
- Prompts 读取、解析和 SHA256 使用同一份字节。
- Evaluation Case 类型及生成预算检查。
- 保留独占输出写入，不覆盖历史报告。
- 请求级 functools.cache 缓存正文编码。
- Context Length 与 trim_history 严格类型检查。
- codecs.iterdecode 处理 UTF-8 增量解码。
- 保留取消检查及提前关闭行为。

原 A–I 批量编码方案通过正确性测试，
但实际性能不如 Cache Only，最终采用方案 B。
删除在线 encode_batch 调用及相关适配逻辑。
离线批量编码不变。

最终验收：

| 项目 | 结果 |
|---|---|
| 全量回归 | 664 passed / 2 CUDA skipped |
| 跨版本生成及评估 | 53/53 EXACT |
| 真实 Evaluation JSON | 字节一致 |
| Context 性能及语义 | 5/5 PASS |
| 在线批量编码 | 0次 |
| 100轮历史上下文准备 | 4.4046x |
| 真实资产身份 | 3/3 PASS |
| 最终源码身份 | 6/6 PASS |

全部原 A–I 及最终 Cache Only 验收证据保留在
Verification_Evidence/Stage07。

小模型正确性及 CPU 性能验收不代表正式模型质量、
CUDA/NCCL、生产高并发或正式训练授权。

---


> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **最新本地实测（2026-11-28）：** 9个联合验收文件已补齐，用户 `--prepare-only` 实测24案例/29轮、prompt SHA256 `22994664431c505e221fddd4bdf4700ada3b548ffa76c164e992178122a6e8a3`；新 C-Lite+ 兼容扩展后139/139联合回归通过。C09.02 已归档。Phase D 仍为 C-Lite，不改协议；正式 D06/C09.03 真实模型生成和质量审核尚待执行，备份与历史训练源码身份门槛不变。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> **2026-11-28 实施候选更新：** Phase F 候选新增 PreparedChat、GenerationMetadata 及协作取消；保留旧 ChatEngine 调用与 C09/D06 固定协议。旧设计中的不支持 finish_reason 属于历史状态。 [实现与验收](../Phase_F_Deployment/F01_F04_implementation_and_verification.md)。


> **2026-11-28 联合准备更新：** 已交付 C09/D06 固定24案例（29计划回答轮次）与一次性 `workflow02_c09_d06_joint`、Phase E/F 设计。CPU 新专项6/6，合并 Phase C+D 44 passed / 3 skipped（交付环境无 tiktoken；旧候选预期47/47（最新139项联合回归已通过））。本地准备不等于正式模型验收；夸克增量备份、历史源码身份、C09.02、D06/C09人工审核继续待实测。正式入口及评分见 [D06/C09 联合验收](../Phase_D_Chat_Pipeline/D06_C09_joint_acceptance.md)。


> **最新状态（2026-11-28，基于 `LLM_From_Scratch_to_Chat_20261128_111133.zip` 及最新云端终端报告）：** EXP001 Base 10705/10705、SFT `formal_001` 18262/18262 均已完成训练；SFT 最终权重云端本地归档及复制校验通过，夸克增量备份正在执行（旧333项冻结数据、63个分卷及 Base 归档已复用历史回读证据，新增资产尚未确认 PASS）。MacBook D01–D05 已通过 Phase C+D 41/41，Tiny Model 接口 smoke 通过；C09 全量 Assistant 评估、D06 正式模型集成及联合人工质量审核待执行。当前维护快照 SHA256 `83c11490a3a4f1c00de480ebadda539442c6d55a1f43167401da15e83c2d9c14`，记录 Git HEAD `fafe6a7`、工作树14条未提交状态，非干净 Git 发布。历史 B0614 训练版本、formal_001 数据/配置/权重不变。先完成外部备份与源码身份核对，再归档历史训练版本并在原工作目录继续开发；不永久维护两套目录，不重跑旧 run 的 prepare/check 或训练。EXP002/003 不自动继承授权。以下旧记录为历史快照，以本段及最新追加记录为准。

> **历史版本记录（保留原文；不得作为当前待办）：**

日期：2026-11-28。输入维护基准：`LLM_From_Scratch_to_Chat_20261128_101351.zip`，SHA256 `1199d6b2730447f6466fd083ecc1fe357b0d3de0ea036267a0c3d6cb68d2a12b`。

## 1. 目标和设计决策

保留独立 Step07；借鉴 Nanochat 的独立推理引擎、MiniMind 的 Messages 列表、CS336 的可复现任务评估。Step00–06、SFT 模板版本、训练 YAML、依赖锁及现有证据保持原样。无需新增 ConversationManager、SessionManager、继承体系或第三方推理框架。不要将 Chat 改动覆盖到正式 SFT 正在使用的云端工作树：C08 `source_digest()` 包含所有 Step 源码，即使只修改 Step07 也会改变旧 plan 身份。现有 formal_001 的数据、配置及训练 checkpoint 保持不变。

| 阶段 | 职责 | 本次状态 |
|---|---|---|
| D01 | 独立 Chat Architecture | MacBook 功能通过 |
| D02 | Conversation Management | CLI 列表、System、Reset |
| D03 | Context Window Management | 完整轮次裁剪 |
| D04 | Engine & Streaming | 请求级采样及原生成器复用 |
| D05 | CLI & Functional Verification | MacBook Phase C+D 41/41（0 skip），Tiny smoke 通过 |
| D06 | Formal Chat Model Integration | 最终权重与人工质量待验收 |

```mermaid
flowchart TD
    A[CLI / Evaluation Messages] --> B[chat01_engine]
    B --> C[chat04_context]
    C --> D[Step06 shared Chat Template]
    D --> E{Prompt + budget <= Context?}
    E -->|no| F[Remove oldest complete turn]
    F --> D
    E -->|yes| G[Step05 Token Generator]
    H[SFT checkpoint + tokenizer] --> G
    G --> I[Assistant text / UTF-8 stream]
    I --> A
```

## 2. 模块与接口

- `chat01_engine.py`：保留 `chat(messages)` 返回 str、`stream(messages)` 返回文本迭代器、`_prepare` 返回 `(ids, options)`，调用已有 loader（SFT 模板/词表身份）与生成器；禁止非 assistant_end 控制 Token。
- `chat04_context.py`：`prepare_chat_context(tokenizer, messages, context_length, max_new_tokens, *, trim_history=True)` 返回 `(ids, dropped_turns)`。先完整模板渲染验证输入，然后按顺序删除最早完整 user/assistant pair。保留原始 system，在每次裁剪后通过同一模板合并至保留的首个 user。保留当前 user；不能满足预算则报错。原始 messages 不变。`trim_history=False` 保留严格模式。为简单可靠，裁剪时重新编码剩余历史；很长的会话存在重复编码开销，CLI 仍保留完整历史（本次不实现长会话持久存储或缓存）。
- `chat02_cli.py`：`--system`、`--temperature`、`--top-k`、`--seed` 或 `--random-seed`；`/reset` 清空历史但保留 system；`/quit` 退出；失败、中断、空回答不提交不完整轮次。
- `chat03_evaluate.py`：固定历史使用严格模式；连续多轮将模型实际回答追加为历史，自动裁剪旧完整轮次；空响应记录 `empty_response` 并停止本 case。输出记录完整请求历史，并不单独记录实际裁剪后的 prompt 或停止原因；不是自动质量评分。模板版本和已有固定 case 输出字段保持兼容。

请求级参数示例：

```python
answer = engine.chat(messages, max_new_tokens=64, greedy=False,
                     temperature=0.7, top_k=20, seed=42)
for text in engine.stream(messages, max_new_tokens=64, seed=None):
    print(text, end="", flush=True)
```

`top_k=None` 明确关闭 Top-K，`seed=None` 表示随机种子；省略则继承配置。请求不修改全局 config。`greedy=True` 使用确定性采样；temperature 必须有限且大于零。底层仍然使用 Step05 的 KV Cache、Sampling、Token Loop。本次不新增 finish_reason、Top-P、跨请求 KV Cache、HTTP API、Web UI 或并发调度；部署留至 Phase F。

## 3. 安装及本地一次性验收（历史操作，已合并）

在 MacBook 根目录解压增量包：

```bash
cd /Users/xiaofei/01-LLM/project/LLM_From_Scratch_to_Chat
unzip -o ~/Downloads/Phase_D_C_Lite_101351_patch.zip -d .
uv run --no-sync python -m Workflows.Phase_D_Chat_Pipeline.workflow01_verify_chat
```

使用已有 `Workflows/Phase_D_Chat_Pipeline` 目录，不再新增近义目录。Workflow 使用当前 Python 环境，CPU 执行 Phase C + D pytest 并生成 `Verification_Evidence/Phase_D_Chat/<UTC timestamp>/{pytest.log,pytest.xml,report.json}`。不重新同步依赖、不训练。预期 `D01_D05_LOCAL_PASS_D06_PENDING`；查看报告中的 passed/skipped，已安装 tiktoken 的环境预期 41 passed（需实测）。

## 4. D06 与 C09 联合验收（最终模型完成后）

最终 checkpoint 已达到18262。待夸克异地备份和历史源码归档/身份核验通过后，在原项目工作目录同步最新维护源码并执行。以下命令沿用 formal_001 实际路径；环境、评估顺序及质量门槛见 [C09](../Phase_C_SFT/C09_sft_evaluation.md)。

```bash
BASE=/root/rivermind-data
RUN="$BASE/experiments/exp001_minimind_104m/EXP001_SFT_formal_001"
CKPT="$RUN/checkpoints/checkpoint_step_18262.pt"
TOKENIZER="$BASE/b08_exp001/results/run_tokenizer.json"
uv run --no-sync python -m Workflows.Phase_D_Chat_Pipeline.workflow01_verify_chat \
  --checkpoint "$CKPT" --tokenizer "$TOKENIZER" --expected-step 18262 \
  --device cuda --max-new-tokens 32 --output-root "$BASE/sft_verification/Phase_D_Chat"
```

可选 `--prompts /path/to/cases.jsonl` 使用正式 C09 prompts，默认仅内置 3 条 smoke case。两种 JSONL 格式：

```jsonl
{"messages":[{"role":"user","content":"你好"}]}
{"system":"请简短回答。","user_turns":["我喜欢苹果。","我喜欢什么？"]}
```

真实接口状态 `D_CHAT_INTERFACE_PASS_QUALITY_REVIEW_PENDING` 只表示加载、生成、指定 step 对应及输出记录成功，不代表模型质量通过。阅读 `chat_generation.json`，并与 C09 的 Assistant Loss/PPL、固定/连续多轮能力及人工评估结合；若输出为空或事实错误，真实质量仍未通过。非最终 checkpoint 也可用于接口 smoke，但不能代替正式 D06。真实 CLI：

```bash
uv run --no-sync python -m Step07_chat.chat02_cli \
  --checkpoint "$CKPT" --tokenizer "$TOKENIZER" --device cuda \
  --max-new-tokens 128 --system '请简短回答。' --temperature 0.8 --top-k 20 --seed 42
```

## 5. 交付侧实测与证据（历史）

CPU Python 3.13.5，PyTorch 2.10.0+cpu。Phase D 21 项通过；Phase C 17 项通过、3 项因 tiktoken 不可用跳过。最终一键 Workflow 实测 `38 passed, 3 skipped in 9.91s`，状态 `D01_D05_LOCAL_PASS_D06_PENDING`。日志、JUnit、报告见 `Verification_Evidence/Phase_D_C_Lite_CPU/`。真实 tiny GPT 采样与 streaming 一致性通过；未使用正式 GPU 或最终 SFT 权重。真实 tokenizer 回归、用户环境验收与正式模型质量未确认。最新 C08 证据仍为用户已确认首 20/18262 步，不推断全量训练结束。

## 6. MacBook 最终本地验收（2026-11-28，111133 内原始记录）

- `Verification_Evidence/Phase_D_Chat/20261128T022933_913911Z/report.json`：Python 3.12.13，41 passed / 0 failures / 0 errors / 0 skipped；`D01_D05_LOCAL_PASS_D06_PENDING`。
- `20261128T023148_073317Z/report.json`：41/41 单测仍通过，Tiny 生成子进程失败；context=32 下预算过长，保留失败报告，不删除或改写。
- `mac_tiny_smoke_20261128T023300Z/report.json`：缩短 prompts、max_new_tokens=4，checkpoint_step_120.pt，模板 `messages_v1_system_into_user_assistant_end`，3 cases；同目录有 chat_generation.json、cli_smoke.log。状态 `D01_D05_LOCAL_PASS_TINY_INTERFACE_SMOKE_PASS_D06_PENDING`。Tiny 输出只验证接口，不作为正式质量证据。
- C08 最终 checkpoint_step_18262.pt 已产生，异地备份尚未完结。D06 未执行，真实最终模型质量未确认。历史报告中的 DO_NOT_SYNC_TO_C08_TRAINING_TREE 是训练期间安全约束；训练结束后仍应先归档核对原训练版本，再在原工作目录继续更新。无需永久第二套目录。
