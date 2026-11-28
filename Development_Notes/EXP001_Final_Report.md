# EXP001 Final Report — MyModel 104M vs MiniMind2 104M

**项目：LLM_From_Scratch_to_Chat**

**报告版本：1.0 · 2026-11-28 · 技术验收总结 / 待正式归档冻结**

**实验编号：EXP001**

**评估体系：D-Lite-V（可验证自动评估）**

> 技术结论：`EXP001_E_F_TECHNICAL_COMPLETE`。本报告不是新的质量评分或训练授权；不改变原始报告与历史例外，不代表生产就绪。

## 1. 摘要与研究目标

本实验旨在建立从语料处理、BPE Tokenizer、Decoder-only Transformer、正式预训练、监督微调（SFT）、推理及多轮对话，到自动评估与真实 GPU Serving 的完整技术闭环。以自研 104.03M 参数模型与 MiniMind2 104M 发布模型进行系统级比较，分别观察 Base 和 SFT 阶段。两者并非相同训练预算、数据暴露及全部架构细节下的受控消融实验。

主要结果：自研 Base 在 3,480 篇共同文本上的 BPB 为 0.823392，参考 Base 为 0.836430；四组模型在 196 道固定选择题上的原始准确率均低于四选一随机均匀猜测的期望值 25%。自研 SFT 改善部分生成格式与特殊 Token 泄漏，但严格对话通过率仍低。固定 Token 长度的 FP32 Decode 测量中，自研模型较参考慢约 22%–23%。单卡与双卡 HTTP 共 96/96 个测量请求成功；并发 4 时双卡总体采样吞吐提升约 18.2%，首 Token 尾延迟显著下降。

本实验的核心成果是可执行、可验证的端到端实现与研究基线，而非质量领先模型。建议冻结 EXP001 的模型和评分协议，将进一步优化作为独立后续研究。

## 2. 实验架构与技术边界

```mermaid
flowchart TD
 A[Raw Corpus] --> B[Tokenizer Training]
 A --> C[Dataset Preparation]
 B --> C
 C --> D[Base Pretraining]
 D --> E[Base Checkpoint]
 E --> F[SFT: Assistant-only supervision]
 F --> G[SFT Checkpoint]
 E --> H[Inference / Evaluation]
 G --> I[Chat Pipeline]
 I --> H
 I --> J[FastAPI / FIFO Worker Pool]
 J --> K[Single GPU / Dual GPU replica serving]
 H --> L[Formal Evidence]
 K --> L
```

项目保持自研核心训练和推理流程，采用成熟依赖完成原生 DDP、Tokenizer 运行时、标准 benchmark harness、HTTP 服务及参考模型适配。双卡训练与双卡 Serving 是不同机制：训练使用 Native DDP；Serving 使用每张 GPU 持有完整模型副本的请求级并行，而非 TP/PP。

| 自研模型配置 | 实际值 |
| --- | --- |
| 参数量 | 104,030,976（B09 / B08 记录） |
| 层数 / Hidden | 16 / 768 |
| Q / KV Heads | 8 / 2（GQA） |
| FFN | 2048 / swiglu |
| Vocabulary / Context | 6400 / 512 |
| RoPE theta | 10000.0 |
| Weight tying | True |
| RMS Norm epsilon | 1e-05 |

参考模型 B09 记录同为 104,030,976 参数，RoPE theta 为 1,000,000，自研为 10,000；参考权重按本地 Transformers LlamaForCausalLM 严格加载（历史 Q/K 排列兼容路径）。参数量相同并不意味着架构、训练或实现完全相同。

## 3. 证据身份与验收范围

| 项目 | 结果 |
| --- | --- |
| 最终源码 Commit | `0e099e4e1d26c76e081a9756b09f773dc997fbb9` |
| 源码发布 ZIP SHA256 | `ed7a6ebadf8e12d48164b0f186070569c7394f1ba083cbe08bce36a444c3528b` |
| 最终证据包 | `EXP001_Final_Acceptance_v3_20261128T091956_145633Z.tar.gz` |
| 本次读取归档 SHA256 | `f32fdd42078a9bf8549fa76dd84e6230cbc3c63167bbab85dacd8186d6fbae28` |
| 内部 SHA256SUMS | 75/75 匹配 |
| 执行阶段 | 29/29 PASS |
| 评估条件 | 12/12，missing=[] |
| 完成时间 | 2026-11-28 09:48:09 UTC / 17:48:09 UTC+8 |
| 执行耗时 | 约28分13秒（归档 run ID 至 summary 完成时间） |
| 本轮重新训练 | 否 |
| 临时服务 | 已关闭 |
| C08 历史训练源码 | UNRECOVERED（保留例外） |

云端运行环境：Ubuntu/Linux，Python 3.12.13，2×报告标识为 NVIDIA GeForce RTX 4090 的 GPU，驱动 580.119.02；PyTorch 2.15.0+cu132、Transformers 4.57.1、lm-eval 0.4.9.2、datasets 3.6.0、tokenizers 0.22.1、tiktoken 0.14.0。正式 Engine 和 Serving 测量为 FP32、TF32 关闭。GPU 型号及显存仅按平台报告记录，不据此推断硬件改装或实际物理规格。

### 3.1 权重与 Tokenizer 身份

| Registry model ID | 权重 SHA256 | 阶段 |
| --- | --- | --- |
| own_base | `94f40fe0039aedf7fb99bd8f7c9ef1de4b30a583ca9103bb30eef5c33f3047a4` | 10705 |
| own_sft | `18c2137e78a40b1c81329bd8fb60d0143208b08eabe60e781fc326369b9af38b` | 18262 |
| reference_base | `cf624cb8f26a4e7bfa474338bbb72a2551e9892e095420864807632420706cfb` | base |
| reference_chat | `35a556782ca0429ac03f69d029ac9c9c7f810362c9eff2db3f9c94bf88f1638b` | sft |

自研 Base/SFT 共用 Tokenizer SHA256：`f22703d1d4cec612a421a268bf1161f6ec30839b7126a05a301f1c62f3ad17a3`。参考权重仓库 `jingyaogong/MiniMind2-Pytorch` revision `5a8310e48041044afb85ebee03edf133916f1851`；参考 Tokenizer 仓库 `jingyaogong/MiniMind2` revision `d18103e50a735dfb8ab801183be734bc635dfc22`。独立官方 `chat_template.jinja` 为 3,342 bytes，Git blob SHA1 `9221c1f375ed33d5f52d12d8d7bd774247ab44be`。身份清单为官方 API 字段摘录而非签名证明；镜像资产经固定哈希复核，Registry 的四模型加载及参考 Native Chat 短生成预检通过。参考模型历史训练时的 Tokenizer 绑定和训练暴露仍未知。

### 3.2 12项正式评估矩阵

| 条件 | MyModel Base | MyModel SFT | MiniMind2 Base | MiniMind2 SFT |
| --- | --- | --- | --- | --- |
| Standard MCQ | PASS | PASS | PASS | PASS |
| Plain Text | PASS | PASS | 不适用 | 不适用 |
| Native Chat | 不适用 | PASS（保留 C09 原证据） | 不适用 | PASS |
| Engine | PASS | PASS | PASS | PASS |

PASS 指该评估条件执行及证据完整，不代表模型达到某个能力阈值。原 C09 Native Chat 结果以原身份复用，不是本次重新生成；`summary.reused_conditions={}` 指本次没有使用阶段级 resume 缓存，不否定设计上的 C09 历史证据复用。

## 4. 正式预训练与 SFT

### 4.1 Pretraining（B08/B09 历史证据）

B08 的冻结预算为 10,705 steps、701,562,880 tokens，context 512，global batch 128（16×4×2），Native DDP、BF16 AMP、deterministic、compile、TF32 disabled；Muon + AdamW，LR 3e-4，warmup 535，seed 42。B08 短程严格重复/续训验收通过，但不代表任意硬件下完整训练可逐位复现。

| 历史训练指标 | 实际记录 |
| --- | --- |
| 最终 step | 10,705 |
| 最终 Validation Loss | 2.3211049747 |
| 最终 Validation PPL | 10.1869243836 |
| B09 独立 replay Loss / PPL | 2.3211053419 / 10.1869281239 |
| 随机初始化对照 Loss | 8.9115874481（独立初始化，不是原 step0） |
| 训练窗口吞吐 | 151,481.35 tokens/s |
| 训练净时间 / session wall | 4,631.33 s / 4,683.71 s |
| 峰值 allocated / reserved | 6,651,778,048 / 7,067,402,240 bytes |
| 实际租用费用 | 未提供账单；不以估算代替 |

验证 replay 使用 BF16 autocast，50 batches × 16，固定子集，不是完整验证集；窗口吞吐不含评估/保存，session wall 也不是计费时长。

### 4.2 B09 共同比较：字节归一化 NLL

| 指标 | MyModel Base | MiniMind2 Base |
| --- | --- | --- |
| BPB | 0.823391593 | 0.836429926 |
| Bytes/token | 4.618275 | 3.630435 |
| 共同文档数 | 3480 | 3480 |
| 共同 UTF-8 bytes | 3854052 | 3854052 |

BPB = Σ NLL / (ln 2 × 评分 UTF-8 字节数)。自研 BPB 低 1.56%（相对参考）。原 B07 测试 3,523 篇，因边界特殊标记冲突，B09 在比较 NLL 之前修订为 delimiter-free 协议，对两模型使用相同变换文本并要求精确 round-trip、普通 Token 目标、context ≤512；43 篇排除。原协议及修订审计保留，未改原 B07 文件。历史 12 道本地题及 160 个生成样本不当作标准榜单或人工质量分数。参考训练暴露和污染状态未知。

### 4.3 Supervised Fine-Tuning（C08/C09）

C08 维护笔记所载用户云端正式训练结果：继承 step10705，使用 MiniMind2 `sft_mini_512`（train 1,168,743 / val 5,668），BF16 AMP + Native DDP + compile + deterministic、FP32 梯度通信、AdamW LR 5e-5、global batch 64（2×16×2）；首20步后同一任务恢复，达到 18,262 steps。续训约74分钟为历史用户报告，不是本次独立计时。

| 独立 C09.02 FP32 指标 | 值 |
| --- | --- |
| Checkpoint step | 18262 |
| Assistant NLL | 1.9959423281987552 |
| Assistant PPL | 7.359134481466114 |
| SFT dataset SHA256 | `8fb702fe38d21ed3acadaffd1dfeacb1be8b8f6008587f8799c8cb9537373594` |

Assistant-only NLL/PPL 与 Base 全 Token 验证使用不同数据及监督范围，不能直接计算微调后的 PPL 改善幅度，也不能跨不同 Tokenizer 比较原生 PPL。

## 5. Standard Benchmark（E03）

协议 `D_Lite_V_shared_standard_mcq_v2`：seed 42，Zero-shot，context 512，FP32/TF32 off，四模型统一 Plain Text 输入、条件似然评分。lm-eval 提供任务评分，自研 adapter 明确处理 suffix 编码边界及 context 截断。每模型 196 题、784 条 likelihood requests；冻结样本索引及文档 SHA256。报告 raw accuracy 与 normalized accuracy，不混为一个指标。

| 任务 | n | MyModel Base | MyModel SFT | MiniMind2 Base | MiniMind2 SFT |
| --- | --- | --- | --- | --- | --- |
| ARC-Easy | 100 | 19.00% | 19.00% | 17.00% | 28.00% |
| 计算机网络 | 19 | 42.11% | 26.32% | 15.79% | 5.26% |
| 操作系统 | 19 | 5.26% | 15.79% | 31.58% | 21.05% |
| 初中数学 | 19 | 26.32% | 36.84% | 31.58% | 15.79% |
| 初中历史 | 20 | 20.00% | 35.00% | 25.00% | 15.00% |
| 高中地理 | 19 | 21.05% | 15.79% | 31.58% | 15.79% |

| 汇总 | MyModel Base | MyModel SFT | MiniMind2 Base | MiniMind2 SFT |
| --- | --- | --- | --- | --- |
| Raw 正确数/196 | 41/196 | 44/196 | 43/196 | 42/196 |
| Raw Micro Accuracy | 20.92% | 22.45% | 21.94% | 21.43% |
| Normalized 正确数/196 | 45/196 | 49/196 | 48/196 | 43/196 |
| Normalized Micro Accuracy | 22.96% | 25.00% | 24.49% | 21.94% |
| ARC-Easy acc_norm | 23.00% | 24.00% | 22.00% | 29.00% |
| C-Eval Raw (96题) | 22.92% | 26.04% | 27.08% | 14.58% |

汇总为本报告按实际样本数重算的 micro 指标，并非原报告所列官方完整榜单分数。Raw 最高为自研 SFT 44/196，其余 41–43/196，仅相差1–3题；所有 raw 微平均均低于均匀四选一期望 25%。Normalized 最高为自研 SFT 49/196 = 25%，同样无强能力证据。单科样本较少，未报告显著性检验，不据此推断稳定领先；四模型训练暴露、Tokenizer 与参考实现不同。

## 6. Chat Evaluation（C09/D06/E04）

Native Chat 是 100 cases / 120 turns / 130 checks，含知识、推理、指令、结构化、System、固定历史及连续对话。Plain Text 是 70 cases / 70 turns / 80 checks；不是同一测试条件，不能直接将两种模式的分数作因果比较。保留严格规则，不采用人工评分或 LLM-as-a-Judge。

| 条件 | 严格案例 | 通过轮次 | 通过规则 | 规则通过率 | 特殊 Token 泄漏轮次 | 替换字符 | 重复字符4-gram比例 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain_own_base | 0/70 | 0/70 | 4/80 | 5.00% | 13 | 1 | 33.48% |
| plain_own_sft | 4/70 | 4/70 | 7/80 | 8.75% | 0 | 0 | 38.45% |
| native_own_sft | 1/100 | 1/120 | 1/130 | 0.77% | 0 | 0 | 7.67% |
| native_reference_chat | 2/100 | 2/120 | 2/130 | 1.54% | 0 | 0 | 18.06% |

Native Chat：自研 SFT 正常 stop 75/120（62.50%），length 45/120（37.50%）；参考 SFT stop 85/120（70.83%），length 35/120（29.17%）。两者均完成全部120轮，无特殊 Token 泄漏和替换字符。Plain Text 的 finish_reason 在证据中为 unknown，不将其当成正常停止或长度终止。

典型例子：自研回答“中国的首都是北京。”与规则答案“北京”事实一致但不满足只输出答案的严格格式；亦存在真实事实错误。严格通过率不是语义正确率，也不能将全部失败归因于规则。SFT 在同一 Plain Text 条件下严格通过从0/70到4/70、特殊 Token 泄漏从13轮降至0；但重复4-gram比例从33.48%到38.45%，不能认为所有生成质量维度均提升。

D06 接口验证包括 stream/chat 输出一致、超长当前请求拒绝、strict history 拒绝及最旧对话对裁剪时保留 System，原证据全部通过。其意义是接口正确性，而非多轮推理质量已达到可用阈值。

## 7. Tokenizer 编码效率：必须区分语料分布

| 公共文本 | MyModel 含 BOS | MiniMind2 含 BOS | 长度倍数 |
| --- | --- | --- | --- |
| Short | 34 | 18 | 1.89× |
| Medium | 124 | 57 | 2.18× |
| Long | 387 | 154 | 2.51× |

原 E05 Long Text 重复12次时自研516 tokens、参考205 tokens，自研超过512容量。v2 统一缩至9次，并在 Warmup 前检查全部组合；新版 Long Text + 64 输出预算分别为451和218，均合法。没有为不同模型采用不同截断策略。

**不能据此判断自研 Tokenizer 整体效率更低。** B09 同一共同语料上自研 bytes/token 为4.618275，参考为3.630435，反而较高。E05 三段文本只揭示这些具体字符串的分词效率差异。下一步应按语言、领域、字符类型与长度分层统计 bytes/token、tokens/character、round-trip 及尾部上下文占用，再判断是否需要优化词表和训练语料。

## 8. Inference Engine（E05）

FP32、TF32 off、CUDA:0、batch=1、KV Cache 开启；固定 Token 长度32/128/256，公共文本 short/medium/long，输出32/64。每模型12条件、5 warmup / 20测量；合计48条件、960次正式 trials。固定输出不按 EOS 提前停止，Engine TTFT 不含 Tokenizer 和 HTTP。

| 模型 | 固定长度六条件 TTFT P50 中位数 (ms) | Decode P50 中位数 (tok/s) |
| --- | --- | --- |
| MyModel Base | 17.22 | 64.45 |
| MyModel SFT | 17.31 | 63.86 |
| MiniMind2 Base | 12.86 | 83.96 |
| MiniMind2 SFT | 13.09 | 82.12 |

派生指标：自研 Base 相对参考 Base Decode 低 23.2%，自研 SFT 相对参考 SFT 低 22.2%。自研 SFT TTFT 高 32.2%。上述是条件中位数的中位数，不是将所有 trials 合并求 P50。尚未做 profiler 及受控单组件消融，不能确定瓶颈是 Attention、KV Cache、Python loop 或算子调度中的哪一项。

### 8.1 完整48条件（每格 TTFT ms / Decode tok/s，P50）

| 输入条件 | 输出 Token | MyModel Base | MyModel SFT | MiniMind2 Base | MiniMind2 SFT |
| --- | --- | --- | --- | --- | --- |
| token_length/32 | 32 | 17.21 / 64.55 | 17.37 / 63.82 | 12.84 / 84.35 | 13.75 / 79.59 |
| token_length/32 | 64 | 17.23 / 64.49 | 17.35 / 64.11 | 12.90 / 84.17 | 12.95 / 84.31 |
| token_length/128 | 32 | 17.26 / 64.38 | 17.33 / 63.85 | 12.87 / 83.76 | 13.80 / 78.51 |
| token_length/128 | 64 | 17.26 / 61.78 | 17.28 / 63.67 | 13.00 / 83.62 | 13.22 / 82.12 |
| token_length/256 | 32 | 17.11 / 64.46 | 17.12 / 63.87 | 12.81 / 84.24 | 12.96 / 82.13 |
| token_length/256 | 64 | 17.10 / 64.45 | 17.16 / 63.99 | 12.85 / 83.71 | 12.69 / 84.46 |
| common_text/short | 32 | 17.35 / 64.49 | 17.28 / 64.15 | 12.83 / 83.52 | 12.84 / 84.20 |
| common_text/short | 64 | 17.57 / 64.03 | 17.30 / 64.11 | 12.93 / 84.03 | 12.87 / 84.19 |
| common_text/medium | 32 | 17.03 / 64.63 | 17.26 / 63.90 | 12.82 / 84.28 | 12.96 / 84.33 |
| common_text/medium | 64 | 17.16 / 64.42 | 17.72 / 62.24 | 12.87 / 84.22 | 12.95 / 84.05 |
| common_text/long | 32 | 17.37 / 64.24 | 17.38 / 64.28 | 12.76 / 84.59 | 13.43 / 80.47 |
| common_text/long | 64 | 17.53 / 64.41 | 17.98 / 59.77 | 12.81 / 84.45 | 12.90 / 84.26 |

## 9. Serving（Phase F）

真实 SFT 权重 step18262，FastAPI + FIFO Worker Pool，单进程内每 GPU 完整副本；本次仅私有 loopback HTTP，不对公网开放。单卡及双卡各140项 pytest（包含接口及 smoke，不应称为280个独立真实 GPU 负载测试），无失败、无错误、无跳过。真实权重 smoke、跨设备短文本一致、Worker 释放检查、HTTP 401鉴权拒绝、静态资源200、JSON/SSE 一致、断开后重试均通过；后者不证明 GPU kernel 被抢占。实际浏览器 DOM 不在范围内。

HTTP Benchmark：4个固定 prompts，greedy（temperature 0）、seed42、max_tokens64、SSE、include_usage，1/2/4并发，每级16请求，closed-loop waves；usage 含采样的 stop token。两配置共96/96成功。

| 并发 | 单卡 tok/s | 双卡 tok/s | 加速比 | RPS 单/双 | TTFT P95 ms 单/双 | Queue P95 ms 单/双 | Latency P50 ms 单/双 | Latency P95 ms 单/双 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 60.39 | 59.88 | 0.991× | 1.643 / 1.629 | 27.61 / 37.69 | 0.09 / 0.09 | 305.12 / 348.60 | 1059.38 / 1066.24 |
| 2 | 60.09 | 62.64 | 1.042× | 1.635 / 1.704 | 1098.94 / 67.23 | 1065.78 / 0.07 | 1076.70 / 565.13 | 1375.37 / 1297.63 |
| 4 | 60.32 | 71.31 | 1.182× | 1.641 / 1.940 | 2379.39 / 737.70 | 2349.85 / 688.21 | 1377.40 / 703.70 | 2462.55 / 2102.02 |

并发2/4时双卡 TTFT P95 分别下降约93.9%/69.0%，并发4聚合采样吞吐提升18.2%，而并发1无加速。每级双卡各处理8/16请求，证明请求分配，但不证明 kernel 同时执行。双卡吞吐未接近2倍，可能与串行调度、负载长度、Python/GPU调度有关；需 profiler 与更大负载验证。显存峰值记录为框架 allocated 指标（约438.8 MB/卡），不是整卡显存或生产容量承诺。每级16个请求的 P95 不稳定，不能当成 SLA。

## 10. 故障与修复历程

| 版本 | 主要问题 | 修复与验收 |
|---|---|---|
| aa5c2c6 | Hub 官方连接失败；随后 E05 context overflow；参考 SFT 元数据获取失败 | 使用镜像和冻结缓存；保留两次失败证据，未覆盖历史结果 |
| 3ed1ae8 (v2) | 公共长文本超限；离线参考身份核验；独立模板未支持 | 公共文本缩短、容量预检、离线资产验证；MacBook 94 passed；云端因 Missing native chat template 安全停止 |
| 0e099e4 (v3) | 官方模板实际为独立 Jinja | 统一 loader、Registry 与 Adapter，独立模板身份复核和真实生成预检；MacBook 100 passed；云端最终全部通过 |

本次修复范围限评估与验收维护，未改变正式预训练/SFT 权重、Tokenizer 或原始训练数据；所有历史失败包和原评分应保存。

## 11. 研究结论与限制

1. 工程层面：完成模型从训练到服务的技术验收，正式 E/F 29/29 执行阶段、12/12 评估条件、96/96 HTTP 请求均通过。
2. 模型层面：共同语料 BPB 小幅优势与通用 MCQ/严格对话弱表现并存，未证明整体能力优越。SFT 主要改善部分生成行为，知识及遵循指令仍需研究。
3. 计算层面：FP32 引擎测得自研相对参考 Decode 差距；双卡改善排队但吞吐扩展有限。没有组件消融和 kernel 时间线，不能断言根因。
4. 数据层面：参考模型训练暴露、预算、原始 Tokenizer 历史绑定未知，不能主张严格算力匹配、无污染或复现参考训练配方。小样本、后训练冻结的诊断协议、不同模板与 Tokenizer 均限制推广。
5. 历史源码：C08 期望 SHA256 `b485aa9fcd66f30b1f5519f9f8bcd38d76c2214bbccd5c072a9550a1c3451237`，已观察 SHA256 `d5a025ec8ec6f9304e6b0dd26c9d300e797514e73c418a43e7fb8304ec325827`，未恢复完全一致的历史源码。仅 EXP001 有限例外，C09/D06 授权与后续 E/F 授权分开记录；不修改旧 Training Plan，不传递给未来实验。
6. D-Lite-V 是无质量阈值的自动执行/证据验收，不是官方 IFEval、人工自然度或语义准确率评估。E07 需另一正式实验；真实浏览器 DOM、生产级稳定性、高并发压力及 SLA 均未验收。

## 12. 后续工作与冻结建议

建议不再重训 EXP001，以该结果作为已完成技术基线。后续实验单独授权，固定本次正式原始评分，新增研究不得回写旧指标。

| 优先级 | 任务 | 可验证目标 |
|---|---|---|
| P0 | Tokenizer 分层诊断、训练语料与 SFT 数据质量分析 | 分语言/领域编码分布，重复、污染及监督有效性；先诊断再选择改动 |
| P0 | 语义正确性与格式遵循分别评估 | 新版诊断协议保留原严格结果，明确可核验规则与评分范围 |
| P1 | Inference Profiling | 统一输入/输出预算及精度，定位 Kernel、KV Cache、Python loop、CPU/GPU同步开销 |
| P1 | 后续模型实验 | 独立冻结配置、预算和历史源码身份，完成 E07 跨实验比较 |
| P2 | Continuous Batching、BF16及融合算子 | 独立性能实验，测吞吐、质量与延迟变化 |
| P3 | 生产服务评估 | 长稳、负载分布、真实浏览器、资源隔离和故障恢复 |

### 12.1 结项门槛（当前尚未全部完成）

- [x] v3 源码发布、云端技术验收、完整 E/F 证据归档。
- [x] MacBook 最终证据包下载及外层 SHA256 校验（操作者日志）。
- [x] 本报告基于上传证据独立核验与分析。
- [ ] 将报告及原始证据纳入独立归档，并更新 Development Notes、路线图及 Pending Verification；不覆盖历史证据。
- [ ] 生成并校验最新完整项目快照，区分 v3 技术验收 Commit 和文档结项 Commit。
- [ ] 新增 v3 证据、源码发布、官方参考资产及必要训练产物独立备份并回读验证；核对恢复清单与旧备份覆盖范围。原有备份凭证不能自动证明新成果已覆盖。
- [ ] 操作者正式确认冻结和结项；在确认独立存储覆盖后再释放云端实例。

## 13. 证据索引与复核说明

本报告为衍生总结，不修改任何输入归档。主要来源：

| 来源 | 文件 / 范围 |
|---|---|
| 最终 v3 验收包 | `summary.json`, `authorization.json`, `runtime_identity.json`, `SHA256SUMS.txt` |
| 模型及协议 | `Phase_E/model_registry.json`, `protocol.json`, `capacity.json`, `reference_chat_provenance.json` |
| 原始正式评分 | `Phase_E/standard_*.json`, `native_*.json`, `plain_*.json`, `final_report/report.md`, `report.json` |
| 推理及服务 | `Phase_E/engine_*.json`, `Phase_F/http_1gpu.json`, `http_2gpu.json`, `wire_*.json`, `smoke_*/.../report.json` |
| 历史例外与 C09 | `historical_source/legacy_acceptance.json`, `source_identity.json`, `C09_preserved_metrics.json`, `prior_C09_D06/` |
| 早期项目快照 `LLM_From_Scratch_to_Chat_20261128_143923.zip` | `Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar` 内 `B09_result.json`, `B09_report.md`；`Verification_Evidence/C09_EXP001/assistant_evaluation.json`；`Development_Notes/Phase_B_Base_Model_Scaling/B08_formal_pretraining.md`、`Phase_C_SFT/C08_formal_sft_training.md` |

训练历史数据来自早期快照中的历史原始 B09/C09 文件及明确标记的用户报告笔记；本轮没有重新加载大权重或重跑 GPU。最终包内部哈希验证通过只说明文件与清单一致，不是对历史计算或云端硬件独立重现的证明。本报告重算了样本加权准确率、比例及性能条件中位数；没有进行新语义评分、统计显著性检验或外部网络核验。

**最终状态：技术验收 COMPLETE；正式结项及新成果独立备份仍待操作确认。**
