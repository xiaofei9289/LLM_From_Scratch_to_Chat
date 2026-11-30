# C01–C07 — SFT 实现与验收笔记

## 2026-11-30 — Stage06 Minimal Refactor A–H

本轮正确性加固：

1. Chat Template 检查批量编码结果数量。
2. SFT Data 检查 Token 范围、Mask、Metadata 和 Manifest。
3. SFTDataset 统一索引、Padding 及监督 Token 校验。
4. SFT Entry 复用 run_on_main 传播 Rank 0 初始化异常。
5. 拒绝父 Checkpoint 中声明 Weight Tying 但张量冲突的权重。
6. Assistant Evaluation 加固参数、有限数值及身份检查。

Conversation Protocol 和 SFTTrainer 保持不变。
Template Version 和 sft_v1 数据格式保持不变。

验收结果：

- 专项测试 74/74 PASS，新增测试 51/51 PASS。
- 两进程 Gloo 梯度及 Resume 回归通过。
- Rank 0 初始化异常传播测试通过。
- 父权重数值与 dtype 冲突拒绝测试通过。
- 合成及真实数据文件共 20/20 逐字节一致。
- 合成及真实训练比较共 8/8 EXACT PASS。
- 独立 Assistant Loss / PPL 跨版本精确一致。
- 历史冻结资产及原始 Base Checkpoint 保持不变。

完整验收记录见 Development_Log.md。
原始证据见 Verification_Evidence/Stage06/。

本轮不改变历史正式训练授权及运行身份。

---


> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **2026-11-28 更新：** EXP001 B08/B09 自动评估、C01–C07 技术验收及 C08 正式 SFT 18262/18262 已完成；操作者已批准 C08，原 B09 归档中的 `HUMAN_GATE_PENDING` 与未填写的盲评表保持原样，不补造 G3 评分或阈值。C09/D06 尚待正式评估；EXP002/003 独立授权。以下原记录、命令与待办仅为当时历史状态，当前行动见 [路线图](../Project_Roadmap.md)、[待验收清单](../Pending_Verification.md) 及 [C09](../Phase_C_SFT/C09_sft_evaluation.md)。


> **当前状态（2026-11-27）：** MacBook/Linux CPU 与真实 EXP001 GPU 短程验收通过，D++ 核心建议冻结，正式 SFT 待审核。以下保留原理与历史交付记录。

## C01 Conversation 与 Template

JSONL 每行 `{"messages":[{"role":"user","content":"问题"},{"role":"assistant","content":"回答"}]}`。支持首条 system；合并为 `system + "\n\n" + user`，不新增词表。严格交替，训练样本以 assistant 结束，生成以 user 结束。拒绝空内容、未知角色与 tool call。普通文本使用 `encode_ordinary`，角色边界用 `encode_special`，即使原文出现特殊标记字符串也不是控制 Token。

```text
Token: BOS U_start U_text U_end A_start A_text A_end
Mask :  0     0      0     0       0      1     1
```

`A_start` 是输入条件，`A_text` 和 `A_end` 是训练目标，后者教模型何时结束回答。多轮对话所有 assistant 段均参与监督。生成时复用同一 renderer，结尾追加 A_start，生成器以 A_end 停止。模板版本 `messages_v1_system_into_user_assistant_end` 贯穿 Dataset、SFT Checkpoint 和 Chat。

## C02 离线数据准备

复用 `TokenBinWriter`、`IndexedTokenCorpus`，每个 split 生成 `.bin`、`.offsets.bin`、`.meta.json`、`.mask.bin`；Mask 与 token 位置一一对应，uint8。选择 uint16/uint32 依据实际最大 Token ID。长度超过 context_length+1 的完整对话过滤并统计，不截断回答，不拼接跨文档序列。训练/验证由用户提供已分割 JSONL；编码后的精确整条对话去重，train/val 精确交叉拒绝；并非近重复/语义去重。哈希集合占用随语料数量增长，大规模正式数据准备须实测 RAM。空 split 或非法样本报错。记录来源字节 SHA256、保留数量、长样本、重复、监督比例及 padding 比例。临时目录生成文件和 manifest，最后发布完整目录，拒绝覆盖已存在目录。

manifest 绑定模板、词表、context 和八个二进制/元数据文件 SHA256；训练入口核验所有文件并以 manifest SHA256 标识数据。只读 memmap 不等于操作系统强制不可变：使用独立只读目录，禁止运行中修改、重建或并发发布同一路径。

## C03 SFT Dataset 和 DataLoader

每条完整对话一个样本。设原序列 `ids`、`mask`，则 `x = ids[:-1]`，`y = ids[1:]`；按 `mask[1:]` 把不监督位置置为 -100。用 BOS 作为无训练意义的右 padding 输入，padding label 恒为 -100；因果注意力下右填充不会影响此前有效位置。返回固定 shape `(input_ids, labels)`，直接使用默认 Collate。训练样本按 seed 生成固定 permutation；复用 InfiniteCyclicBatchSampler；验证不 shuffle，不 drop_last。SFT Checkpoint 绑定 seed、排列算法及 NumPy 版本、worker 数量。支持 spawn Worker 的 memmap 重开。

## C04 Global Token Mean

每一步所有 Rank 与所有 accumulation microbatch：

- `S(r,m) = CE(logits, labels, reduction="sum", ignore_index=-100)`。
- `N = sum_r sum_m count(labels != -100)`。
- 目标 `L = sum S(r,m) / N`，不是每个 microbatch 的平均 Loss 再平均。
- 对每个未归一化 `S(r,m)` 反传，前 A-1 次使用 DDP `no_sync`；最后同步得到 `sum grad(S)/W`（Native DDP 默认平均）。
- 全局 all_reduce N 与 Loss Sum。将每个 grad 原地乘 `W/N`，**再** clip、scheduler、optimizer.step。单卡 W=1。不得额外除以 A。局部全忽略时 sum 为 0，全局 N=0 时所有 Rank 拒绝更新。

例：100 个有效 token、均值 2；300 个有效 token、均值 1。Microbatch Mean=1.5，Global Token Mean=1.25。固定无 mask 且有效数相同时二者等价。Token 等权是本项目的明确训练目标，不代表任意任务质量都更好。Assistant Loss 只对回答 token 定量，不能直接和 Base 全文 PPL 对比。

## C05 Training Loop 与公共工具

`SFTTrainer` 独立；原 `pipeline07_trainer.py` 与 `pipeline08_pretrain.py` 不变。使用公共 `compute_loss`（增加 reduction，默认仍为 mean）、`build_optimizers(..., adamw_only=True)`（全部参数仅一次分组，默认仍 Muon+AdamW）、无状态 scheduler、Evaluator、DDP runtime、Sampler、Checkpoint、TrainingMonitor。SFTMonitor 只追加 supervised_tokens/s；`tokens_seen` 和 `tokens_per_s` 仍表示计算槽位（含 padding），不能解读为监督 token。新增监督吞吐为被记录步的 Rank 0 本地计时估计，并非整个窗口或全作业平均。BF16 AMP 使用 FP32 主权重与 FP32 DDP 通信，禁止 BF16 压缩梯度。Gradient Sum 后归一化避免预读整个累积窗口；BF16 短程正确性已通过目标 GPU 验收；正式数据/配置的速度与显存仍需实测。

## C06 初始化、保存及恢复

- 新任务：`read_parent_checkpoint` 使用同一打开文件 SHA256 + weights_only 读取，要求 Base Checkpoint 的模型配置及词表身份完整，继承模型权重，optimizer/RNG/step 从新任务初始化；不恢复预训练优化器。旧 monolithic checkpoint 仍会读取 CPU 中的 optimizer payload 后丢弃；多 rank 各自读取，正式 561M RAM 需测。
- SFT 保存：公共 `save_checkpoint` 原子写入，Rank 0 保存 raw model/AdamW/global_step/training_config，汇集各 rank RNG；附带 `task_identity`（stage、parent SHA、template、normalization、optimizer、dataset order、num_workers、device type、DP size、NumPy version）。Dataset/Tokenizer SHA 仍为公共字段。
- 恢复：公共 `load_checkpoint` 对 SFT 要求完整 TrainingConfig 与任务身份一致，不允许 Base 误作 SFT resume，或反过来。相同 DP 拓扑，循环采样位置 = 已完成步数 × accum × microbatch × DP size。Resume 必须使用原输出目录最新 checkpoint，禁止隐式分支覆盖。新 SFT 输出目录不得等于父 checkpoint 目录；不要在冻结 release 内开发。
- Pause：`--stop-after-step` 保持 max_steps/LR 曲线不变，强制保存，后续用 `--resume` 延续；默认最后一步保存和评估。相同软件、硬件、配置、数据和父 checkpoint 方能提出严格复现主张；CPU 测试并非 CUDA 确定性证明。

## C07 验证与交付状态

`post07_sft_evaluate` 使用全部 val 样本与 FP32、统一的 Assistant mask，保存 checkpoint/tokenizer/dataset/template 身份、Assistant NLL/PPL；固定 prompts 的生成记录由独立 Step07 提供。真实能力需对比 Base、人工检查指令遵循、角色终止、中文、多轮一致性，不能以小样本 loss 代替质量评价。

**历史候选交付实测（非当前状态）：** Python 3.13.5、PyTorch 2.10.0+cpu；`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest Test/test_phase_C/test_phasec01_sft.py Test/test_phase_A/test_step04_training.py Test/test_phase_A/test_step03_model.py -q` → **72 passed, 2 skipped**。SFT 专项 9 passed/2 skipped；Step03/04 原测试共 63 passed。双进程 CPU Gloo 全局梯度与单全局 batch 参考一致（rtol 2e-4/atol 2e-6），含局部零监督；CPU 单进程暂停/恢复权重、AdamW 与 RNG 逐项一致；Gloo 两进程恢复权重/AdamW 一致；数据指纹、Mask、去重、模板注入、流式输出通过。真实 tiktoken 的两项测试未执行（当前容器未安装 tiktoken）；合成替身不等于正式词表测试。pyarrow 亦缺失，未执行全量 pytest；未运行 uv lock/sync、NCCL、BF16 CUDA、真实 EXP001 Base checkpoint、正式 SFT 数据或训练。详见交付日志及 Pending_Verification。此为 C 阶段代码候选，非正式验收通过。

## 2026-11-27 — 最新实测补充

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
### C08 前 Go / No-Go 清单（历史）

- [x] D++ 合并、锁定环境、真实 tokenizer、CPU 专项/回归与 Tiny Overfit（macOS/Linux）。
- [x] EXP001 parent 身份校验、单 GPU FP32、双 GPU BF16 短程 DDP、Repeat/Resume 比较、Assistant 评估、Chat/Streaming 接口（终端日志 PASS）。
- [ ] 归档本次原始报告/配置/日志/生成结果及必要 checkpoint，记录 SHA256，复核实际配置、源码身份及比较证据；完成维护侧阶段性源码冻结及 Git 记录。
- [ ] 完成 B09 盲评和人工 Base 质量确认（既有 B08 最终备份凭证已记录，不误列为完全缺失）。
- [ ] 正式 SFT 语料选型、固定来源/revision、许可证、语言与任务分布、训练/验证划分与污染审计、实际 Token/Mask/Padding 统计；评估大语料 RAM 与长样本过滤。
- [ ] 使用正式数据/目标配置作规模 Pilot，确认显存、吞吐、长程稳定性与预算；确认 LR、batch、steps/epochs、评估与 checkpoint 策略，冻结数据/配置/运行身份。若变更精度、compile、通信或拓扑，重新验收相关数值正确性与恢复。
- [ ] 审查生成质量、明确训练目标、人工签署 C08 授权；正式 SFT 尚未启动，`formal_training_authorized=false`（脚本设计）。
- [ ] C08 完整正式训练与产物独立备份，C09 正式模型评估（后续建议编号）；Phase D 正式 Chat 验收、Phase E 综合评价、Phase F 部署按路线推进。

**决策：技术验收 PASS；进入语料设计/准备 GO；启动正式 C08 NO-GO。** EXP002/003 独立验收，不继承 EXP001 训练许可。本次短程合成数据指标不作为正式训练质量或吞吐结论。
