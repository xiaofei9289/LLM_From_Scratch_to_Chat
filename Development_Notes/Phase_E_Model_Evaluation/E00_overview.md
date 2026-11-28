# Phase E — D-Lite-V Verifiable Evaluation

## 当前权威状态（2026-11-28 · EXP001 v3 技术验收完成）

> 本节优先于下方全部历史状态、旧待办及候选验收门槛；历史内容原样保留。技术验收已完成，归档结项尚待独立备份及冻结核对。不得将本次 PASS 理解为模型质量达标、生产就绪或其他实验的训练授权。

- 正式验收源码：`0e099e4e1d26c76e081a9756b09f773dc997fbb9`，源码发布 ZIP SHA256 `ed7a6ebadf8e12d48164b0f186070569c7394f1ba083cbe08bce36a444c3528b`。后续纯文档提交不替代此正式运行身份。
- 原始验收包：`EXP001_Final_Acceptance_v3_20261128T091956_145633Z.tar.gz`，SHA256 `f32fdd42078a9bf8549fa76dd84e6230cbc3c63167bbab85dacd8186d6fbae28`；MacBook 下载校验 PASS，内部75/75文件校验、29/29阶段 PASS、12/12条件完整。完成时间 2026-11-28 09:48:09 UTC（UTC+8 17:48:09）。
- `EXP001_E_F_TECHNICAL_COMPLETE`；Phase E `E_AUTOMATED_EVALUATION_COMPLETE`；Phase F `F_GPU_SMOKE_AND_HTTP_MEASURED_ALL_REQUESTS_SUCCESS`。未重新训练，临时服务已停止。
- C08 历史训练源码身份 `UNRECOVERED`，仅 EXP001 已记录有限评估例外，不修改历史身份，不继承到 EXP002/003。E07 需要另一组正式实验；真实模型浏览器 DOM、生产长稳及 GPU kernel 同时性未验收。

E00/E01–E06 全部完成：196题四模型 standard；native own/ref 与共同70条 plain；四模型48组 engine 条件。公共长文本9次重复；实际 own/ref 387/154 tokens，容量预检通过。Raw micro accuracy own base/sft 41/44、reference base/sft 43/42（分母196）。严格 native 1/100、2/100。详见 [最终报告](../EXP001_Final_Report.md)。E07 尚未执行。

---

## 历史记录（以下保留原文，不作为当前执行清单）


> **最新通用化候选（130013）**：D-Lite-V Universal，全自动评分；100/120题库及规则不变，共享协议+三个独立 profile/registry，C09/D06 可用 `--registry`，Phase E 新增 E07 跨实验报告；Serving 支持 registry 和动态模型发现。此次177项回归160通过/17依赖跳过，JS/真实HTTP FakeWorker PASS，新版浏览器因容器访问策略待Mac复验，真实参考权重/GPU未验。下方通用化前的实现与数值仅作历史，详见 [最新通用化契约](../Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md) 与 [待验收清单](../Pending_Verification.md)。

> 2026-11-28 用户确认 D-Lite-V，全面取消人工评分和 LLM-as-a-Judge。本轮为 E01–E06 实施候选，非真实外部数据/正式模型/GPU 实测通过。D-Lite-V 为项目内部命名。

## 1. 目标

复用历史 B09/C09 证据，标准知识选择题使用 lm-evaluation-harness，原生 Chat 用固定100案例的确定性验证，SFT前后另用70条共同 plain-text 指令，独立单GPU推理性能。四模型（own_base、reference_base、own_sft、reference_chat），仅既有权重，无新训练，不修改Step00–07或Serving。不同tokenizer、语料与训练预算导致系统级比较，不支持单组件因果推断。

```mermaid
flowchart TD
 A[已冻结模型与协议] --> B[标准MCQ: E03]
 A --> C[自动生成规则: E04]
 A --> D[引擎基准: E05]
 H[历史B09/C09自动证据] --> E[E06综合报告]
 B --> E
 C --> E
 D --> E
```

## 2. E01–E06 实现边界

| 阶段 | 实施代码 | 实际状态 |
|---|---|---|
| E01 | protocol.py / workflow01 | 候选；lm-eval 0.4.9.2, ARC-Easy test最多100、C-Eval validation五科各最多20；seed42冻结实际索引/文档hash/任务配置/依赖和源码；真实冻结待执行 |
| E02 | model_registry.py / adapters / workflow02 | 候选；复用B09精确Base资产及Llama严格加载，参考Chat full_sft_768.pth 的正式revision/hash/template仍待核定 |
| E03 | standard.py / lm_eval_adapter.py | 候选；使用官方任务和评分，zero-shot plain text，同一协议，自定义边界策略明确审计 |
| E04 | chat.py / scoring.py / workflow04 | 候选；复用C09 v2，reference native及自研Base/SFT plain文本70题，完全自动 |
| E05 | benchmark.py / workflow05 | Tiny CPU功能验证；正式同单GPU实测待执行 |
| E06 | evidence.py / report.py / workflow06 | 历史文件校验和partial report测试；正式12条件汇总待执行 |

## 3. 评分及公平性

- B09共同3480文档BPB 0.823391593 vs 0.836429926，原B09 TAR内部清单通过。C09 Assistant NLL1.9959423282/PPL7.3591344815；不跨词表或不同监督目标比较PPL。B09历史盲评原件排除，不再用其分数或人工准入。
- 标准MCQ保留每题结果与准确率/归一化准确率。多token continuation逐位置条件logprob求和；上下文尾空白转给continuation；联合tokenization前缀稳定时采用联合，边界不稳定显式使用分别编码并计数；超长左截断上下文保留答案目标、计数。自定义策略不是官方排行榜复现。真实dataset选定、版本、题目hash在模型输出前冻结。
- C09 100/120规则：exact、ordered lines、strict JSON；逐轮/逐规则/全案例通过率；未生成与空答失败。原生多轮真实历史，严格上下文，不静默裁剪。指令诊断不等于官方IFEval分数，后续可单独扩展官方IFEval但不是此次必选。
- E05单卡FP32 batch1 KV cache，控制32/128/256输入tokens与三档共同文本分别测量，强制32/64输出（屏蔽EOS），5warmup/20repeat，真实token计数、first sampled token TTFT、decode tokens/s、CUDA同步/allocator显存；不是首个可见文本TTFT，不是HTTP服务。F04测并发/排队/聚合吞吐。必须避开备份和其他负载。
- E06仅匹配的协议/模型registry、样本与逐轮结果，缺失条件明确 PARTIAL；不造混合总分，不人工或LLM评分，不设事后阈值。完成标志只表示完整执行。无法评价开放式表达自然度、创造性、用户偏好；自动也不等于无偏。

## 4. 代码组织及命令

`Evaluation/` 独立于核心Step，`Workflows/Phase_E_Model_Evaluation/` 六个可运行入口，`Test/test_phase_E/` 25项（23核心+2可选真实依赖测试）。依赖独立 `Evaluation/requirements.txt`（候选直接pins），不改原训练/Serving lock。详见仓库 `Evaluation/README.md` 的MacBook、云端、E01–E06真实命令和停止条件。

## 5. 已执行验证

交付环境164项收集，147 passed、17 skipped、0 failed；15 tiktoken 缺失、1 lm_eval 缺失、1 Transformers 缺失。6新版joint+23 E 核心专项通过；B09 TAR清单核验、C09身份通过。尚未安装/运行外部harness/Transformers适配器真实测试、未下载标准题库、未正式加载参考Chat，未实测GPU。MacBook现有139/139及浏览器PASS是130013原始记录，不能宣称本轮外部依赖/正式模型已验。

---

## 历史 E00 设计（旧人工评分条款已废止）

# Phase E — Comprehensive Model Evaluation（评估体系设计）

> **最新状态（2026-11-28）：** E00 设计完成，E01–E06 代码实施仍待开始，可在 MacBook 与云端备份并行构建候选。C09.02 已归档；C09/D06 24/29 固定协议及139项联合 CPU 回归通过，正式生成/人工评分待执行。F04 HTTP benchmark 已通过 FakeWorker 功能验证（无性能结论）。E05 引擎级与 F04 服务级实测继续分开；正式评估不重复 B09/C09 已完成且协议充分的工作。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> **2026-11-28 实施候选更新：** F04 HTTP benchmark 入口已实现，仍需实际部署与测量，E05 单设备引擎对照协议不变。 [实现与验收](../Phase_F_Deployment/F01_F04_implementation_and_verification.md)。


> 2026-11-28，基于 111133 + Notes Update。设计交付，不是 E 阶段实测。先完成 C09/D06 联合验收；不新增训练实验。目标 EXP001 104.03M，后续 EXP002/003 可复用协议框架但必须独立冻结、验收。

## 1. 目的和边界

Phase B 已验证语言建模，Phase C 已训练指令模型，Phase D 提供对话接口。Phase E 要回答：相对于参考系统，Base/Chat 有何能力和限制？SFT 前后能力有何变化？系统在固定环境中的推理效率如何？不以单次 Loss 或几条生成结果替代综合结论。

保留现有核心 Step00–07。E 只编排评估，优先放在 `Workflows/Phase_E_Model_Evaluation/`，不预设 Step08；不修改训练模型、Tokenizer 或正式数据，不安装评估依赖到冻结训练环境。E01–E06 为建议实施顺序，而非已完成的代码模块。

```mermaid
flowchart TD
 A[锁定 checkpoint/tokenizer/参考模型与评估协议 E01/E02] --> B[Base 文本能力 E03]
 A --> C[Chat 指令与对话 E04]
 A --> D[统一推理性能 E05]
 B --> E[综合证据和误差分析 E06]
 C --> E
 D --> E
 E --> F[决定是否进入部署]
```

## 2. 三组比较，不增加训练 run

| 比较 | 对象 | 主任务 | 解释边界 |
|---|---|---|---|
| Base 系统级 | 自研 step10705 vs MiniMind2 Base 104M | 同文本 BPB、续写、标准 MCQ | tokenizer、训练暴露、数据/计算预算不完全相同 |
| SFT 前后 | 自研 step10705 vs step18262 | 同一闭集选择题、共同文本 BPB（可选保留能力诊断）、受控指令任务 | 同架构同词表，SFT 引入额外数据和训练；不能分离各个 SFT 超参作用 |
| Chat 系统级 | 自研 step18262 vs MiniMind2 对应 104M Chat | 相同语义 Messages、指令、固定/连续多轮 | 各用训练匹配模板；模板、数据、tokenizer 与采样共同作用 |

Base 不应被强行当作已经训练好的 Chat Model。SFT 前后指令对比使用预先固定的普通文本指令/答案前缀，以 Base 的续写接口执行；Chat 版另跑其原生模板，两个条件分别报告，不混成严格同 prompt 因果结论。参考 Chat 的具体文件、revision、配置、许可证与 SHA 尚未确认，不自动选当前最新版；E02 先锁定与既有 Base 同家族的 768/104M 非 MoE 参考 Chat，无法确认则标为 unavailable，禁止猜测配对。

## 3. E01–E06 任务及交付

| 阶段 | 输入 → 产出 | 实施方式 / 完成条件 |
|---|---|---|
| E01 Protocol | B09/C09证据 + 新评估目标 → `evaluation_protocol.json`、任务表、排除规则 | 在看新结果前锁定版本、split、题数、评分、采样和预算；不可混用事后挑选样本 |
| E02 References | 官方参考权重与配置 → `model_registry.json`、加载 smoke | 复用 B09 参考加载；优先 Transformers 原生接口；记录 revision/hash、严格加载、roundtrip、设备、精度；不执行不可信远程代码 |
| E03 Base Evaluation | 两个 Base + 共同文本/闭集任务 → BPB 与 MCQ 明细 | 直接引用 B09 v2 可比实测，除非资产/协议改变，不重跑；标准任务另行执行 |
| E04 SFT Evaluation | C09/D06 同一生成结果 + 参考 Chat + 可比任务 → 指令/多轮评价 | 自研生成结果复用，参考 Chat 用相同语义和固定预算；盲评时隐藏身份，保留匿名映射 |
| E05 Inference Benchmark | 固定设备/软件/输入 → 延迟、吞吐、显存明细 | 自研 Step05/07、参考原生 generate；独立单卡，避开备份/训练；预热、同步、重复测量 |
| E06 Report | 各阶段证据 → Markdown 报告 + JSON/CSV + hashes | 分项统计、失败示例、局限、操作者决定；不设一个混合总分 |

## 4. 最小评估矩阵

| 任务 | 建议数据 / 数量 | 指标 | 复用或新增 |
|---|---|---|---|
| Common-text LM | B09 已锁定 delimiter-free 3480共同文档 | corpus BPB、bytes/token | 复用已有 Base 对照；可另测 SFT 在相同文本上的保留能力，不替换原报告 |
| Native LM / Assistant LM | 各自现有验证集 | NLL/PPL | B09/C09 复用，非跨任务比较 |
| Standard MCQ | 中文 C-Eval（选定科目）+ 英文 ARC-Easy（test）候选；先各固定 100 道或不足则全量 | accuracy、有效题数、排除数 | E01 确认具体公开版本和可用 split 后冻结；先小规模，不宣称全量 leaderboard |
| Instruction | C09 单轮 16 题（含 system、grounding） | 0/1/2 task、language、stability；格式 exact/JSON 规则作为辅助 | 复用自研输出，参考模型生成一次；内部诊断集不是标准测试集 |
| Dialogue | C09 固定历史 4 + 连续4，共13计划回答轮次 | 一致性、上下文依赖、完成率、空答率 | 共用 C09；固定与连续分别统计；后者历史不同是系统行为的一部分 |
| Inference | 固定长度共同文本；batch1，输入长度档 32/128/256（实际 tokens 另记），生成预算32/64 | TTFT、decode tokens/s、end-to-end latency、峰值显存 | 新增 E05 专用性能测试；禁止和备份并行跑正式性能数字 |

C-Eval/ARC-Easy 仅是建议候选，尚未下载、核验版本或正式冻结。若 lm-eval-harness 不适配自研模型，先用明确固定的少量闭集任务作为诊断，并记录偏差；不宣称运行了标准协议。可使用独立环境中固定版本的 lm-evaluation-harness 和 datasets，实现最薄的自研 adapter（tokenization、loglikelihood、generate_until；按实际版本接口）；不重复实现 benchmark 题库、任务管理或统计框架。参考库接口需在 E02 根据所选版本验证，当前未锁依赖。

## 5. 关键比较规则

- BPB = total NLL / (ln(2) × total UTF-8 bytes)。两模型同样的可评分文本、同样的边界策略、各自 tokenizer，按总字节加权；保留 roundtrip 和超长排除交集。不同词表 token PPL 不直接比；Assistant PPL 与普通文本 PPL 也不直接比。
- B09 已有记录：3480篇，3,854,052字节，MyModel 0.823391593 vs MiniMind2 Base 0.836429926 BPB；限定历史协议与共同子集。12题诊断 4/12 vs 1/12 不作标准 Benchmark 结果；160条 Base 续写评分历史表仍未填，不虚构 G3 PASS。
- MCQ 使用同一选项顺序、zero-shot 固定模板、明确答案候选 continuation 的 scoring 规则。若标准 harness 任务既定 scoring 不同，按其原生规则执行并记录；不可擅改标准任务后仍报标准成绩。所有模型共同可评分题集合，对错误/溢出另报；禁止只排除某模型答错项。使用相同总 token/context 约束或报告差异。
- Chat 使用各模型原生模板，语义 prompt 相同，统一 greedy（C09 64 tokens）；不同 tokenizer 的64 token 并不等于相同字数。若需要采样诊断，另设统一 seed/temperature/top-k 子协议，不能与 greedy 混合评分。保留 stop、truncation、Unicode、空答、拒答；当前 ChatEngine 不暴露精确 finish_reason，不根据文本长度伪造 EOS。
- 生成评分前固定 rubric，0/1/2 逐维独立；参考输出与自研输出先匿名，尽量同一评分者/随机顺序。记录不可盲评的部分。未完成轮次按未完成报告，不能从分母偷偷删除。
- E05：同 GPU/功耗配置、软件、precision、cache policy、batch/并发。相同文本比较用户延迟，另做相同 token 长度控制计算量；实际输入与输出 token 数必须记录。5次预热、每档20次重复为建议默认。CUDA 同步，TTFT 从请求开始到首个可见文本块；纯 prefill 与 first token 可另测但不混名。Decode tokens/s 只统计首 token 后的真实 token 数及时间，输出不足2 token 则 NA；不能拿字符数冒充 token。报告中位数及 P95、allocator peak allocated/reserved（不等于 nvidia-smi 全进程占用）、端到端完成率。当前相同 prompt 多样本不是独立请求动态 batching。

## 6. 拟定目录（后续实现，不创建空壳）

```text
Workflows/Phase_E_Model_Evaluation/
  workflow01_freeze_protocol.py
  workflow02_reference_models.py
  workflow03_evaluate_base.py
  workflow04_evaluate_chat.py
  workflow05_benchmark_inference.py
  workflow06_report.py
Experiment_Settings/evaluation_protocols/exp001_phase_e/  # E01 冻结后创建
Test/test_phase_E/                                      # 随实现增加
Verification_Evidence/Phase_E_Model_Evaluation/<run_id>/
  protocol.json, model_registry.json, environment.json
  task_results.jsonl, scores.csv, latency.csv, report.md, SHA256SUMS
```

复用 `Step04_training_pipeline.pipeline06_evaluator`、`Step06_post_training.post07_sft_evaluate`、`Step07_chat.chat03_evaluate.evaluate_case`、`Step05_inference_pipeline.inference03_generator`。不把参考模型 adapter 放进核心 GPT。先完成 E01/E02；有具体参考身份再实现评估入口和冻结任务清单。

## 7. 验收门槛与失败反馈

技术门槛：身份正确、评估任务/评分协议有效、结果可解析、没有静默丢题、重复可追溯。质量：报告逐维能力与样本规模；不预设胜过参考模型。操作员在查看完整报告后明确“可进入本地实验部署 / 需修复 / 仅演示”，记录原因。事实/推理差不等于系统 bug；模板错误先检查 D、监督 mask/数据问题检查 C、语言基础能力检查 B、推理差异检查 Step05。任何后续修正新建评估版本，不覆盖已冻结结果。EXP002/003 不继承该放行。


## 8. 与 C-Lite+ Serving 的评估边界（2026-11-28 决策）

Phase F 采用 [C-Lite+](../Phase_F_Deployment/F00_overview.md)：可配置 N=1/2 GPU worker，每卡独立完整模型。**E05 保留原单卡直接引擎基准，不改变已计划的公平模型对照，不重复 B09/C09。** E05 测模型/引擎在固定单设备上的 TTFT、真实 decode token throughput、峰值显存等；F04 另测 HTTP 服务队列等待、并发、单卡/双卡模型副本吞吐、完成率和错误率，不能将双卡 aggregate throughput 与单卡 E05 混作架构效率提升。F04 性能阈值依据 E05 与实际服务负载预先冻结；不预设线性加速。Phase F 实施如扩展生成元数据，保持评估语义与 C09/D06 原协议兼容；新候选需回归，不把旧证据自动当作新版通过。
