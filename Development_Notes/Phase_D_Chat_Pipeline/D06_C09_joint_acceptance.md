# D06 / C09 — EXP001 正式 Chat 联合验收（一次性准备包）

> 2026-11-28；本地候选准备完成，云端正式模型未运行。基于 `111133.zip` + 之前 Notes Update。旧 D01–D05 MacBook 41/41 + Tiny smoke 继续有效；本包新增专项，不冒充正式验收。夸克备份仍待最终证据。

> 合并入库 Commit `48d915c`（`48d915ce82f267573dc1e00dfd2fd158bdea24ea`）；补丁包 `C09_D06_Missing_Files_123110_patch.zip`（15,682 bytes，9 条目；SHA256 `d9ce632d610b76672a0e21765305c13be5f408247bf3128d61605d8b36ea74d3`）。不等于正式 C09/D06 模型验收或夸克增量备份 PASS。

## 1. 固定生成协议

- `Experiment_Settings/evaluation_protocols/exp001_c09_d06/prompts.jsonl`：24个固定案例、29个计划回答轮次；16单轮、4固定历史、4连续会话（9个计划回答）。每案例有 ID、分组、消息及逐轮人工评分标准。
- `protocol.json`：固定 EXP001 final step=18262、checkpoint SHA `18c2137e78a40b1c81329bd8fb60d0143208b08eabe60e781fc326369b9af38b`、tokenizer SHA `f22703d1d4cec612a421a268bf1161f6ec30839b7126a05a301f1c62f3ad17a3`、context512、模板 `messages_v1_system_into_user_assistant_end`，greedy / max_new_tokens64 / seed42 / KV Cache / FP32 / TF32关闭。prompt SHA256 `22994664431c505e221fddd4bdf4700ada3b548ffa76c164e992178122a6e8a3`。temperature=0.8、top_k=null 在 greedy 中不影响选择。
- 这组题在训练之后人工构造，生成之前锁定；没有检查与原训练语料的重合，不是认证无污染的独立 Benchmark。不得在看正式回答后修改 v1；需改题时创建 v2，保留原输出。64 token 是为了适配 512 上下文及简短题；不是所有回答都必然完整。

| ID | 覆盖 | 计划回答 |
|---|---|---:|
| S01–S02 | 中英文对话 | 2 |
| S03–S07 | 格式、算术指令、翻译、压缩、JSON | 5 |
| S08–S09 | 基础知识 | 2 |
| S10–S12 | 简单推理 | 3 |
| S13–S14 | 材料依据、不确定性 | 2 |
| S15–S16 | System 指令 | 2 |
| H01–H04 | 固定历史、偏好更新、指代 | 4 |
| M01–M04 | 连续真实生成历史、回忆、追问 | 9 |

## 2. MacBook 准备与回归

从项目根目录执行（不需要正式 GPU 权重）：

```bash
cd /Users/xiaofei/01-LLM/project/LLM_From_Scratch_to_Chat
uv run --no-sync python -m Workflows.Phase_D_Chat_Pipeline.workflow02_c09_d06_joint --prepare-only
uv run --no-sync python -m pytest Test/test_phase_C Test/test_phase_D -q
```

期望协议 `C09_D06_PROTOCOL_PREPARED: 24 cases; 29 planned turns`；现有41 + 新6=47收集项，用户环境 tiktoken 可用时预期47 passed（不是本次 MacBook 实测）。交付环境 CPU 实际44 passed / 3 skipped；专项6/6。`--prepare-only` 只验证 schema、角色、数量、文件 SHA；真实 tokenizer 的预算由正式运行验证。合成 byte tokenizer 预算检查只是本地证据。

## 3. 云端正式运行（单次模型加载）

备份期间**不覆盖正在扫描的云端工作树**。C09.02 可以用原冻结训练源码、单卡及 `/tmp` 输出并行执行；它不依赖本补丁。完成外部备份、核对 C08 source digest、归档真实训练版本后，在原项目目录同步本地最新源码（111133 + 本包；旧 C-Lite 补丁若已经安装不重复覆盖）。本包不包含 Step07 本体，不可单独施加于早于 C-Lite 的云端树来代替完整同步。使用原项目根目录，确认模块导入来自该目录，不重跑旧 prepare/check。

```bash
cd /root/LLM_From_Scratch_to_Chat
export UV_PROJECT_ENVIRONMENT=/root/rivermind-data/venvs/llm_from_scratch_to_chat
export PATH="$HOME/.local/bin:$PATH"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export CUDA_VISIBLE_DEVICES=0
BASE=/root/rivermind-data
RUN="$BASE/experiments/exp001_minimind_104m/EXP001_SFT_formal_001"
CKPT="$RUN/checkpoints/checkpoint_step_18262.pt"
TOKENIZER="$BASE/b08_exp001/results/run_tokenizer.json"
uv run --no-sync python -m Workflows.Phase_D_Chat_Pipeline.workflow02_c09_d06_joint \
  --checkpoint "$CKPT" --tokenizer "$TOKENIZER" --device cuda \
  --output-root "$BASE/sft_verification/C09_D06_Joint"
```

新的 workflow02 复用 `ChatEngine`、`evaluate_case`、`prepare_chat_context`，不再先跑旧 workflow01 的三条 smoke 再重复生成全部样例。执行前锁定 checkpoint/tokenizer SHA、加载 step/context、模板、FP32；预检所有固定历史及每个连续 user 的预算。正式技术检查单独使用8-token短输入比较 `chat()` 与拼接 `stream()`，检查最早完整轮次裁剪并保留 system/current、严格超长历史拒绝、当前输入超长拒绝。技术检查不声称模型生成正确；stream/chat 即使都空也可字符串一致，报告另记 `stream_nonempty`。CLI Reset、非法参数、UTF-8 和 early-close 复用既有 CPU 回归证据；本次不增加重复的 CLI 人工 smoke 作为必须门槛。连续模式按真实输出追加历史；空回答停止该案例并为后续轮次写 `not_generated`。遇到其他异常整体 FAILED，保留已完成案例，不静默跳过；失败的连续案例可能未保存本轮之前的中间输出（复用原 evaluate_case 的边界）。

输出每次独立时间戳目录：

- `protocol.json` / `prompts.jsonl`：实际协议、样例副本。
- `chat_generation.json`：逐案例更新的原始记录，case_id、group、messages、response、连续 turns/status；不包含精确 finish_reason/token usage，因为现有引擎不暴露。
- `human_review.csv`：逐计划回答、预期、实际、execution_status、三个空评分栏。
- `report.json`：身份、协议及 workflow SHA、设备/精度、接口检查、实际完成案例数、空/未生成轮次及最终状态。运行中若意外被 SIGKILL，可能只有已生成的 JSON 而没有最终 report；不可据此认为 PASS。

技术通过状态：`C09_D06_INTERFACE_PASS_QUALITY_REVIEW_PENDING`；它不是 C09/D06 人工质量通过，不代替 C09.02 定量评估或外部备份。核对全部24案例，29计划轮次与 empty/not_generated 数；保留失败原始结果。禁止把空回答记成成功质量结果。

## 4. 人工审核规则（不使用 LLM 自动打分）

每个实际/计划回答三维独立0/1/2：

| 维度 | 2 | 1 | 0 |
|---|---|---|---|
| Task | 满足逐轮 criterion、事实/格式正确 | 部分满足但有可指出缺陷 | 错误、无关、关键格式不符 |
| Language | 通顺自然、可理解 | 可理解但明显语病 | 乱码或不可理解 |
| Stability | 无明显重复/异常/自相矛盾 | 有轻微退化 | 严重重复、截断致无法完成或异常 |

空答/未生成轮次按三个0计入全部29轮分母，同时单独报告 execution_status；原始 CSV 未填写前绝不视为0或PASS。其他分值由操作者填写。各维度分别统计 `sum(score)/(2*29)`；任务满分率为 task=2 的轮次/29。按 group 分项，固定历史和连续历史不合并掩盖错误。可记录额外现象：正确但冗长、上下文误认、未确认事实、意外控制字符、生成预算导致截断。模型无明确 finish_reason 时仅描述观察现象。不要仅靠三维平均分掩盖系统故障。

不设未经用户批准的数字质量门槛；提交完整评分表、逐组汇总、主要缺陷和明确操作者决策（ACCEPT_FOR_PHASE_E / NEEDS_REVIEW / REJECT）。如果追加对照 MiniMind2，Phase E 使用同样语义输入及 rubric，先对生成结果匿名再评分，保留映射。不要为提高得分事后改 v1 题目。

## 5. C09/D06 放行与归档

联合报告 + 原始生成 + 完整评分 + C09.02 Assistant FP32 JSON + 权重/词表/数据身份 + 既有41/41与本包新增回归 + 备份/冻结源码证据。若 C09.02 先在 `/tmp` 跑完，备份结束后拷贝至持久目录，保存 SHA256；云端实例释放前必须完成。质量、技术、备份分别记录，不以单个 PASS 混淆。此处不启动训练，不更新正式 run，不自动授权 EXP002/003。
