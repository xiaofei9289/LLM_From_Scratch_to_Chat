# D06 / C09 — EXP001 D-Lite-V 自动联合验收

> **最新通用化候选（130013）**：D-Lite-V Universal，全自动评分；100/120题库及规则不变，共享协议+三个独立 profile/registry，C09/D06 可用 `--registry`，Phase E 新增 E07 跨实验报告；Serving 支持 registry 和动态模型发现。此次177项回归160通过/17依赖跳过，JS/真实HTTP FakeWorker PASS，新版浏览器因容器访问策略待Mac复验，真实参考权重/GPU未验。下方通用化前的实现与数值仅作历史，详见 [最新通用化契约](../Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md) 与 [待验收清单](../Pending_Verification.md)。

> 130013 维护基准；v2 正式协议已构建并通过本地合成数据/模型专项，正式 checkpoint 未运行。原 v1 24/29协议及139/139、浏览器证据保留历史。

## 1. 固定协议

`Experiment_Settings/evaluation_protocols/exp001_c09_d06_v2/`：100案例、120计划回答轮次，prompt SHA256 `03cbff58f75d6291d2565ba14c0d06b10977690d1604b13103e888376c3b7f3a`；protocol 同时绑定 scoring.py SHA256、step18262、checkpoint/tokenizer、template、context512、greedy、64新Token预算、FP32关闭TF32、KV cache、seed42。不要在实际生成后修改题目/标准答案；修订须新协议版本。原 v1 目录不变、不作为当前入口。

| 类别 | 案例 | 轮次 | 自动规则 |
|---|---:|---:|---|
| Knowledge |20|20|Exact Match|
| Reasoning |20|20|Exact Match|
| Instruction |20|20|Exact / ordered lines|
| Structured |10|10|严格JSON对象解析与类型|
| System |10|10|Exact|
| Fixed history |10|10|Exact|
| Continuous |10|30|每轮Exact及全会话通过|

Exact 只去首尾空白，保留大小写标点要求；不把语义等价但格式不同的答案伪造为通过。JSON拒绝重复键、NaN/Infinity、额外字段及类型错误。空答/未生成轮次均失败，不从分母删除。连续历史来自实际模型，严格上下文预算，溢出记录并终止后续轮次。C09/D06 保留真实 sampled token counts / finish_reason，字符四元组重复、字面特殊标记、替换字符与结束原因分开报告。诊断不是语义质量评分。内部题为训练后自定义诊断，非官方 IFEval、未证明无污染。

## 2. 本地验证

```bash
uv run --no-sync python -m Workflows.Phase_D_Chat_Pipeline.workflow02_c09_d06_joint --prepare-only
uv run --no-sync python -m pytest Test/test_phase_D/test_phased02_joint_protocol.py -q
```

预期100 cases / 120 planned turns；交付环境6项专项通过。另见 `Test/test_phase_E/`。旧139项验收不直接继承修改后的测试。

## 3. 正式运行及自动报告

完成夸克备份及历史源码身份后才同步完整维护树。使用 `Evaluation/README.md` 第3节正式命令。正式模型一次加载，D06 检查真实资产、FP32、stream/chat一致、完整历史裁剪/拒绝，C09生成100案例；保存 `protocol.json`、`prompts.jsonl`、`chat_generation.json`、`automatic_scores.jsonl`、`category_metrics.csv`、`generation_diagnostics.json`、`failed_cases.jsonl`、`report.json`。成功状态 `C09_D06_INTERFACE_PASS_AUTOMATED_EVALUATION_COMPLETE` 意味着评估流程完成，不意味高质量；所有失败案例仍计分。无人工表、无主观准入阈值。E04校验身份与逐轮自动评分后直接复用这些结果，不再重复自研 native chat。

---

## 历史 v1 实施记录（不可按旧24/29或人工流程执行）

> **最新本地实测（2026-11-28）：** 9个联合验收文件已补齐，用户 `--prepare-only` 实测24案例/29轮、prompt SHA256 `22994664431c505e221fddd4bdf4700ada3b548ffa76c164e992178122a6e8a3`；新 C-Lite+ 兼容扩展后139/139联合回归通过。C09.02 已归档。Phase D 仍为 C-Lite，不改协议；正式 D06/C09.03 真实模型生成和质量审核尚待执行，备份与历史训练源码身份门槛不变。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> 2026-11-28；本地候选准备完成，云端正式模型未运行。基于 `111133.zip` + 之前 Notes Update。旧 D01–D05 MacBook 41/41 + Tiny smoke 继续有效；本包新增专项，不冒充正式验收。夸克备份仍待最终证据。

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

期望协议 `C09_D06_PROTOCOL_PREPARED: 24 cases; 29 planned turns`；现有41 + 新6=47收集项，此为交付期预计；现已在 MacBook 139项联合回归范围内全部通过，未另行运行47项。交付环境 CPU 实际44 passed / 3 skipped；专项6/6。`--prepare-only` 只验证 schema、角色、数量、文件 SHA；真实 tokenizer 的预算由正式运行验证。合成 byte tokenizer 预算检查只是本地证据。

## 3. 云端正式运行（单次模型加载）

备份期间**不覆盖正在扫描的云端工作树**。C09.02 可以用原冻结训练源码、单卡及 `/tmp` 输出并行执行；它不依赖本补丁。完成外部备份、核对 C08 source digest、归档真实训练版本后，在原项目目录同步本地最新源码（123110 + 补齐包 + 最新笔记与实际证据；以新完整维护快照为准）。本包不包含 Step07 本体，不可单独施加于早于 C-Lite 的云端树来代替完整同步。使用原项目根目录，确认模块导入来自该目录，不重跑旧 prepare/check。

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
- `chat_generation.json`：逐案例更新的原始记录，case_id、group、messages、response、连续 turns/status；此固定 workflow 未记录精确 finish_reason/token usage；新版 ChatEngine 有结构化元数据接口，但本协议和输出格式保持不变。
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
