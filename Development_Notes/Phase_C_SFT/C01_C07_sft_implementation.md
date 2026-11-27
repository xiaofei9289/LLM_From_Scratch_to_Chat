# C01–C07 — SFT 实现与验收笔记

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

`SFTTrainer` 独立；原 `pipeline07_trainer.py` 与 `pipeline08_pretrain.py` 不变。使用公共 `compute_loss`（增加 reduction，默认仍为 mean）、`build_optimizers(..., adamw_only=True)`（全部参数仅一次分组，默认仍 Muon+AdamW）、无状态 scheduler、Evaluator、DDP runtime、Sampler、Checkpoint、TrainingMonitor。SFTMonitor 只追加 supervised_tokens/s；`tokens_seen` 和 `tokens_per_s` 仍表示计算槽位（含 padding），不能解读为监督 token。新增监督吞吐为被记录步的 Rank 0 本地计时估计，并非整个窗口或全作业平均。BF16 AMP 使用 FP32 主权重与 FP32 DDP 通信，禁止 BF16 压缩梯度。Gradient Sum 后归一化避免预读整个累积窗口；正式 BF16 的数值误差、速度与显存需要云端验收。

## C06 初始化、保存及恢复

- 新任务：`read_parent_checkpoint` 使用同一打开文件 SHA256 + weights_only 读取，要求 Base Checkpoint 的模型配置及词表身份完整，继承模型权重，optimizer/RNG/step 从新任务初始化；不恢复预训练优化器。旧 monolithic checkpoint 仍会读取 CPU 中的 optimizer payload 后丢弃；多 rank 各自读取，正式 561M RAM 需测。
- SFT 保存：公共 `save_checkpoint` 原子写入，Rank 0 保存 raw model/AdamW/global_step/training_config，汇集各 rank RNG；附带 `task_identity`（stage、parent SHA、template、normalization、optimizer、dataset order、num_workers、device type、DP size、NumPy version）。Dataset/Tokenizer SHA 仍为公共字段。
- 恢复：公共 `load_checkpoint` 对 SFT 要求完整 TrainingConfig 与任务身份一致，不允许 Base 误作 SFT resume，或反过来。相同 DP 拓扑，循环采样位置 = 已完成步数 × accum × microbatch × DP size。Resume 必须使用原输出目录最新 checkpoint，禁止隐式分支覆盖。新 SFT 输出目录不得等于父 checkpoint 目录；不要在冻结 release 内开发。
- Pause：`--stop-after-step` 保持 max_steps/LR 曲线不变，强制保存，后续用 `--resume` 延续；默认最后一步保存和评估。相同软件、硬件、配置、数据和父 checkpoint 方能提出严格复现主张；CPU 测试并非 CUDA 确定性证明。

## C07 验证与交付状态

`post07_sft_evaluate` 使用全部 val 样本与 FP32、统一的 Assistant mask，保存 checkpoint/tokenizer/dataset/template 身份、Assistant NLL/PPL；固定 prompts 的生成记录由独立 Step07 提供。真实能力需对比 Base、人工检查指令遵循、角色终止、中文、多轮一致性，不能以小样本 loss 代替质量评价。

**本次实测：** Python 3.13.5、PyTorch 2.10.0+cpu；`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest Test/test_phase_C/test_phasec01_sft.py Test/test_phase_A/test_step04_training.py Test/test_phase_A/test_step03_model.py -q` → **72 passed, 2 skipped**。SFT 专项 9 passed/2 skipped；Step03/04 原测试共 63 passed。双进程 CPU Gloo 全局梯度与单全局 batch 参考一致（rtol 2e-4/atol 2e-6），含局部零监督；CPU 单进程暂停/恢复权重、AdamW 与 RNG 逐项一致；Gloo 两进程恢复权重/AdamW 一致；数据指纹、Mask、去重、模板注入、流式输出通过。真实 tiktoken 的两项测试未执行（当前容器未安装 tiktoken）；合成替身不等于正式词表测试。pyarrow 亦缺失，未执行全量 pytest；未运行 uv lock/sync、NCCL、BF16 CUDA、真实 EXP001 Base checkpoint、正式 SFT 数据或训练。详见交付日志及 Pending_Verification。此为 C 阶段代码候选，非正式验收通过。
