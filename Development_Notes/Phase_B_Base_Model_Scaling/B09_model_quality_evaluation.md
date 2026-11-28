# B09 — Model Quality Evaluation & Benchmark

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **2026-11-28 更新：** EXP001 B08/B09 自动评估、C01–C07 技术验收及 C08 正式 SFT 18262/18262 已完成；操作者已批准 C08，原 B09 归档中的 `HUMAN_GATE_PENDING` 与未填写的盲评表保持原样，不补造 G3 评分或阈值。C09/D06 尚待正式评估；EXP002/003 独立授权。以下原记录、命令与待办仅为当时历史状态，当前行动见 [路线图](../Project_Roadmap.md)、[待验收清单](../Pending_Verification.md) 及 [C09](../Phase_C_SFT/C09_sft_evaluation.md)。


> 日期：2026-11-27；EXP001 `B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`；`formal_sft_authorized=false`。EXP002/003 未执行。
> 基准：`LLM_From_Scratch_to_Chat_20261127_201721.zip`；参考 [B01](B01_model_capability_target.md)、[B08](B08_formal_pretraining.md)。

## 1. 目标与证据

B08 证明正式训练完成；B09 检查语言预测、生成能力、参考对照及工程效率。Base Model 采用普通文本续写，不以指令遵循作为此阶段主指标。

证据：`Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar`（2,703,360 bytes，SHA256 `2a56222371e8d3cc1418e179b719b1329ed633752073ffa172ada577026438b7`，归档内部21个清单文件逐项哈希通过）；云端终端提供 B08 status/collect 与 B09 远端读回 PASS。已核验本地归档，不代表重新连接服务器或独立恢复远程文件。

## 2. 正式训练与 Native Validation

| 指标 | 实测值 |
|---|---:|
| 参数数 | 104,030,976 |
| 正式步数 / Token | 10,705 / 701,562,880 |
| 最终 Train Loss / Grad Norm | 2.236272812 / 0.876834154 |
| 最终 Val Loss / PPL | 2.321104975 / 10.186924384 |
| 复算 Val Loss / PPL | 2.321105342 / 10.186928124 |
| 日志窗口聚合吞吐 | 151481.35 tokens/s |
| session_train_s / session_wall_s | 4631.334 / 4683.708 s |
| 峰值 allocated / reserved（allocator） | 6.195 / 6.582 GiB |

训练时间约77.19分钟，session wall 约78.06分钟；按用户报告4元/h估算 session wall 费用约5.20元，不是实际云账单，不包含备份、环境准备、B09 等租用时间。22次固定验证子集 Loss 连续下降；1072条 train 事件，末步为最佳已记录 Val。不能由此推定无过拟合或完整语料评估均通过。

固定50 batches ×16（800个样本），BF16 autocast；复算绝对 Loss 差 3.67e-07，小于记录容差0.01。独立随机初始化对照 Loss 8.911587448，PPL 7417.426537，不是原始 Step0 Checkpoint。KV Cache greedy smoke PASS；不等同全部推理及长程续训验证。

## 3. 参考模型身份

- 官方 `jingyaogong/MiniMind2-Pytorch/pretrain_768.pth`，revision `5a8310e48041044afb85ebee03edf133916f1851`，SHA256 `cf624cb8f26a4e7bfa474338bbb72a2551e9892e095420864807632420706cfb`；非 SFT 权重。
- `jingyaogong/MiniMind2` Tokenizer/config revision `d18103e50a735dfb8ab801183be734bc635dfc22`，Tokenizer SHA256 `d98595c6aef70d95f72748582fb9b4f53d76dd58c1ae1dd702ad7c84e1caf5e4`，config SHA256 `736a190ebe19dffc14ba34c58c128fdcbe075759213801f216da5c0904517935`。
- 参考104,030,976参数，RoPE theta=1,000,000；实际 `llama_named_native_half_split_rope` 布局，Transformers LlamaForCausalLM strict=True 加载。评价依赖 PyTorch 2.15.0+cu132 / Transformers 4.57.1；独立目录安装参考依赖，不修改原冻结环境。权重历史训练与当前官方词表的精确关联未独立确认。

## 4. 评价协议与 V1–V3 故障修复

1. V1：模型归档回验成功；Hugging Face 直连失败（Errno101）。Native Validation 已保存。
2. V2：通过 `HF_ENDPOINT=https://hf-mirror.com` 下载参考文件、安装依赖并加载；共同可评分文档为0，因参考词表识别特殊标记。未输出无效 BPB。
3. V3：复用原备份凭证、Native Validation 与已校验参考缓存；全量审计确认3523篇均含 `<|im_end|>`（参考 ID2），原协议全部排除。在比较 NLL 评分前将协议修订为 `EXP001_B09_v2_delimiter_free`。按照 `<|im_start|>`、`<|im_end|>`、`<|endoftext|>` 精确字符串分隔，丢弃空段，其余用一个换行连接，不做其他规范化。两个模型使用相同转换文本，要求无损 roundtrip、普通 Token、context<=512。B07 冻结原文件不改动。

| 统计 | 原协议 | 修订协议 |
|---|---:|---:|
| 总文档 | 3523 | 3523 |
| 共同评分 | 0 | 3480 |
| 排除 | 3523 | 43 |
| 参考特殊 Token 冲突 | 3523 | 0 |
| 超长（参考/自研，非互斥） | 46 / 6 | 43 / 3 |
| 评分 UTF-8 bytes | 0 | 3,854,052 |

冻结 test SHA256 `02933be7a1c95a96bb090afbe2ef1059bc3a5141e4898233cf729cfa37d5416c`。每个模型自身 BOS 作起始上下文；预测全部普通文本 Token，不评分 BOS/EOS；FP32、TF32关闭。BPB = sum(NLL)/(ln(2) × 评分字节数)，按总字节聚合。此处只代表转换后共同子集，不代表原始完整语料。

## 5. 对照实测

| 指标 | MyModel | MiniMind2 Base |
|---|---:|---:|
| 参数数 | 104,030,976 | 104,030,976 |
| Delimiter-free Common-text BPB | 0.823391593 | 0.836429926 |
| Bytes/token | 4.618274893 | 3.630435336 |
| 本地12题诊断 | 4/12 (33.33%) | 1/12 (8.33%) |

共同文本上 MyModel BPB 低约1.56%，bytes/token 高约27.21%。仅限本次转换后共同子集；参考模型训练暴露量、历史词表关联和污染状况未知，不能宣称严格同预算复现或整体能力领先。12题为训练后自拟诊断，不是标准 Benchmark，也不以此作 SFT 门槛。

## 6. 生成质量与 G3

20条中文 + 20条英文 Prompt，Greedy 与 Top-K 两种模式，每模型80条，共160条。`generation_full.csv` 保存原始完整结果；`blind_review.csv` 的 readability、grammar、relevance、coherence、nondegeneration 五列全部未填写。按 B01 每维0/1/2，先评分再揭盲；`blind_review_key.csv` 仅评分后使用。不要以模型身份筛选案例。

协议锁定时间为预训练之后，未核实训练前冻结的 G3 数值阈值。保留 B01 原约束，不事后降低或回填门槛；可先进行探索性评分，再单独设计校准和新确认集，或记录操作者明确接受的偏差。当前没有 G3 PASS、正式 SFT 授权、完整三组 Benchmark 完成或整体泛化领先结论。EXP001 是否进入 Formal SFT 仍需操作者质量决策与 C01–C08 验收。

## 7. 证据归档

- `B08_EXP001.py status`: COMPLETED，worker 退出，final step 10705；`collect`: `B08_TRAINING_ARTIFACTS_COLLECTED_B09_PENDING`，2026-11-27 13:07:25 UTC。
- 最终权重路径：`/root/rivermind-data/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/checkpoint_step_10705.pt`；SHA256 `94f40fe0039aedf7fb99bd8f7c9ef1de4b30a583ca9103bb30eef5c33f3047a4`；约813 MiB。保留9000/10000/10705三份。
- 独立模型归档 `EXP001_B0614_final_backup.tar`，853,012,480 bytes，SHA256 `a54440810f4bca38dbb3b3fa756db895a06843803cd40e46f54f125e5c76c18a`；含 checkpoint + 14份实验文件，15/15校验 PASS；2026-11-27 13:27:42 UTC 归档及校验文件远程读回 PASS。
- 远程路径：`/QuarkBackup/LLM_From_Scratch_to_Chat/EXP001_B0614_final_backup`。B09 证据归档远程路径 `/QuarkBackup/LLM_From_Scratch_to_Chat/EXP001_B09_evidence`，终端报告 13:53:14 UTC 两文件 READBACK_PASS。V2/V3 复用原模型备份凭证，未再次远程读回模型归档。
- 备份级读回与真实整套异机恢复演练不同；未完成灾难恢复耗时测试。原57.89 GiB冻结数据归档不含新训练权重；本次权重归档独立补齐。

归档内含 `B09_result.json`、`B09_report.md`、`native_validation.json`、`comparison.json`、`reference_identity.json`、`document_selection_audit.json`、`bpb_protocol_amendment.json`、`test_document_scores.csv`、`diagnostic_mcq.csv`、`generation_full.csv`、匿名评分及揭盲表、训练/验证曲线、实际 V3 脚本和 `SHA256SUMS.txt`。远程 B09 自身回验凭证在归档生成后产生，不声称已打包在原 TAR 中。保持原 TAR 不变，补充后续人工评分另建证据文件。

## 8. 验收与下一步

- [x] EXP001 完整预算、最终验证、checkpoint、collect。
- [x] 最终权重归档与 B09 证据独立远端读回（用户终端证据），本地 B09 归档校验。
- [x] Native Validation 复算、随机初始化对照与 KV Cache greedy smoke；同文本 BPB、12题诊断与160条续写已完成。
- [ ] B01 G3：160条匿名记录人工评分、分语言/解码模式汇总；未核实训练前冻结的数值阈值，不回填或事后宣称严格过门槛。
- [ ] 操作者确认 Base Model 质量、SFT 候选及准入；C00 D+ 待冻结，C01–C08 待实现和验收，C09 未授权。
- [ ] EXP002、EXP003 分别完成独立 GPU 验收、配置冻结、授权、B08/B09；Phase B 全部完成尚不能宣称。
- [ ] 补充实际平台账单、参考训练暴露等未取得证据；若需灾难恢复，单独演练并记录。
