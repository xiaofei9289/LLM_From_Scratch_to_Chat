# D00 — Independent Chat Pipeline（C-Lite MacBook 功能与 Tiny 接口通过）

## 2026-11-30 — Stage07 Minimal Refactor / Cache Only

**本节记录最新维护源码，不替代 EXP001 历史正式验收身份。**

Stage07 保留四文件架构：

- chat01_engine.py：Chat API、生成参数、Streaming、Metadata。
- chat02_cli.py：终端交互、历史管理、失败轮次回滚。
- chat03_evaluate.py：固定历史及连续对话评估、资产身份。
- chat04_context.py：上下文预算与完整历史轮次裁剪。

最终调用路径：

Messages → Context Preparation → Stage06 Chat Template
→ Request-local Encoding Cache → Stage05 Generation
→ Assistant Response。

流式解码统一使用 Python codecs.iterdecode。
保留取消检查、生成器关闭和正常结束刷新语义。

上下文准备仅使用 functools.cache 包装 encode_ordinary。
缓存生命周期限定在单次请求内，不使用跨请求缓存。
移除在线批量编码与批量适配逻辑。
不改变 Stage06 System 合并及特殊 Token 规则。
不改变原有完整轮次裁剪、SFT Template 和权重格式。

最终生产源码329行。
全量回归664 passed，跨版本53/53 EXACT。
MacBook 技术验收完成，GPU 验收单独进行。

---


## 当前权威状态（2026-11-28 · EXP001 v3 技术验收完成）

> 本节优先于下方全部历史状态、旧待办及候选验收门槛；历史内容原样保留。技术验收已完成，归档结项尚待独立备份及冻结核对。不得将本次 PASS 理解为模型质量达标、生产就绪或其他实验的训练授权。

- 正式验收源码：`0e099e4e1d26c76e081a9756b09f773dc997fbb9`，源码发布 ZIP SHA256 `ed7a6ebadf8e12d48164b0f186070569c7394f1ba083cbe08bce36a444c3528b`。后续纯文档提交不替代此正式运行身份。
- 原始验收包：`EXP001_Final_Acceptance_v3_20261128T091956_145633Z.tar.gz`，SHA256 `f32fdd42078a9bf8549fa76dd84e6230cbc3c63167bbab85dacd8186d6fbae28`；MacBook 下载校验 PASS，内部75/75文件校验、29/29阶段 PASS、12/12条件完整。完成时间 2026-11-28 09:48:09 UTC（UTC+8 17:48:09）。
- `EXP001_E_F_TECHNICAL_COMPLETE`；Phase E `E_AUTOMATED_EVALUATION_COMPLETE`；Phase F `F_GPU_SMOKE_AND_HTTP_MEASURED_ALL_REQUESTS_SUCCESS`。未重新训练，临时服务已停止。
- C08 历史训练源码身份 `UNRECOVERED`，仅 EXP001 已记录有限评估例外，不修改历史身份，不继承到 EXP002/003。E07 需要另一组正式实验；真实模型浏览器 DOM、生产长稳及 GPU kernel 同时性未验收。

C09/D06 v2 100案例/120轮完成，接口验收通过；严格1/100，不能解释为99%事实错误。保留原评分及原始证据，不重跑或覆盖。

---

## 历史记录（以下保留原文，不作为当前执行清单）


> **最新通用化候选（130013）**：D-Lite-V Universal，全自动评分；100/120题库及规则不变，共享协议+三个独立 profile/registry，C09/D06 可用 `--registry`，Phase E 新增 E07 跨实验报告；Serving 支持 registry 和动态模型发现。此次177项回归160通过/17依赖跳过，JS/真实HTTP FakeWorker PASS，新版浏览器因容器访问策略待Mac复验，真实参考权重/GPU未验。下方通用化前的实现与数值仅作历史，详见 [最新通用化契约](../Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md) 与 [待验收清单](../Pending_Verification.md)。

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **最新本地实测（2026-11-28）：** 9个联合验收文件已补齐，用户 `--prepare-only` 实测24案例/29轮、prompt SHA256 `22994664431c505e221fddd4bdf4700ada3b548ffa76c164e992178122a6e8a3`；新 C-Lite+ 兼容扩展后139/139联合回归通过。C09.02 已归档。Phase D 仍为 C-Lite，不改协议；正式 D06/C09.03 真实模型生成和质量审核尚待执行，备份与历史训练源码身份门槛不变。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> **2026-11-28 实施候选更新：** Phase D C-Lite 仍独立；Phase F C-Lite+ 扩展兼容生成元数据及取消，不新增 Chat 算法。 [实现与验收](../Phase_F_Deployment/F01_F04_implementation_and_verification.md)。


> **2026-11-28 联合准备更新：** 已交付 C09/D06 固定24案例（29计划回答轮次）与一次性 `workflow02_c09_d06_joint`、Phase E/F 设计。CPU 新专项6/6，合并 Phase C+D 44 passed / 3 skipped（交付环境无 tiktoken；旧候选预期47/47（最新139项联合回归已通过））。本地准备不等于正式模型验收；夸克增量备份、历史源码身份、C09.02、D06/C09人工审核继续待实测。正式入口及评分见 [D06/C09 联合验收](../Phase_D_Chat_Pipeline/D06_C09_joint_acceptance.md)。


> **最新状态（2026-11-28，基于 `LLM_From_Scratch_to_Chat_20261128_111133.zip` 及最新云端终端报告）：** EXP001 Base 10705/10705、SFT `formal_001` 18262/18262 均已完成训练；SFT 最终权重云端本地归档及复制校验通过，夸克增量备份正在执行（旧333项冻结数据、63个分卷及 Base 归档已复用历史回读证据，新增资产尚未确认 PASS）。MacBook D01–D05 已通过 Phase C+D 41/41，Tiny Model 接口 smoke 通过；C09 全量 Assistant 评估、D06 正式模型集成及联合人工质量审核待执行。当前维护快照 SHA256 `83c11490a3a4f1c00de480ebadda539442c6d55a1f43167401da15e83c2d9c14`，记录 Git HEAD `fafe6a7`、工作树14条未提交状态，非干净 Git 发布。历史 B0614 训练版本、formal_001 数据/配置/权重不变。先完成外部备份与源码身份核对，再归档历史训练版本并在原工作目录继续开发；不永久维护两套目录，不重跑旧 run 的 prepare/check 或训练。EXP002/003 不自动继承授权。以下旧记录为历史快照，以本段及最新追加记录为准。

> **历史版本记录（保留原文；不得作为当前待办）：**

> **最新状态（2026-11-28，Phase D C-Lite 候选交付）：** 维护基准为 `LLM_From_Scratch_to_Chat_20261128_101351.zip`（SHA256 `1199d6b2730447f6466fd083ecc1fe357b0d3de0ea036267a0c3d6cb68d2a12b`）。EXP001-SFT 最近确认 20/18262 步、首段通过并获操作者授权；尚无后续训练完成证据。Phase D 在本地并行开发，D01–D05 CPU 功能候选已验收（38 passed / 3 skipped，含 Phase C 回归）；MacBook 实际合并/真实 tokenizer 验收、D06 正式模型集成与 C09 质量审核待执行。**保持云端训练源码冻结**：C08 `source_digest()` 包含全部 Step 目录，Step07 更新也会改变旧 Training Plan 的源码身份。不要覆盖正在使用的训练目录，不重跑旧 run 的 prepare/check，不改变正式数据、YAML 或 resume 配置。旧记录均为历史快照。

以下为最小接口历史设计（保留作为演进记录）；当前以 [D01–D06 实现及验收](D01_D06_chat_implementation.md) 为准。

Chat Engine 独立于 SFT Training Loop，并共享 Step06 Token-level renderer、Step05 loader/Token Generator。训练完成的 SFT Checkpoint 必须有兼容 stage、template_version 与 tokenizer identity。Base Generation 原入口仍能加载旧 Base 权重；不在原 Generation Loop 中添加 Chat 分支。

```mermaid
flowchart LR
    A[Messages] --> B[Same Chat Renderer]
    B --> C[Prompt Token IDs + assistant_start]
    C --> D[Step05 Prefill/Decode + Sampling + KV Cache]
    D --> E[assistant_end / budget]
    E --> F[Decode / UTF8 streaming]
    F --> G[Assistant reply]
    G --> H[CLI history]
```

- `chat01_engine.py`：`chat(messages)` 与 `stream(messages)`。禁止生成其他控制 Token，只允许 assistant_end 作为停止标记，底层不返回该标记；UTF-8 增量解码避免把半个字符当成完整字符。输入轮次交替，返回正文，不包含提示词。
- `chat02_cli.py`：最小可交互历史记录，`/reset`、`/quit`；若生成空答复，不添加不完整历史。严格限制 `prompt tokens + max_new_tokens <= context_length`，超长报错，用户手动 reset/移除旧完整轮次；第一版不自动丢弃 system 或对话，不依赖滑窗截断。
- `chat03_evaluate.py`：固定 prompts 的 greedy generation，记录 checkpoint、词表、模板、prompts SHA256 和生成预算；不是自动评分。多轮 prompt 必须以 user 结束。

未实现不同 prompts 的并发调度、服务部署、工具调用、自动历史压缩。现有 Batch Generator 是同一 Prompt 的多采样能力，不等于多用户并发服务。当前是 Phase C 所需的最小 Chat 验证能力，不代表完整 Phase D/E/F 已完成；真实 EXP001 短程 SFT checkpoint 与 tokenizer 加载、生成及 streaming 接口已通过；正式 SFT checkpoint 的多轮质量与完整 Phase D 仍需实测。

## 2026-11-27 — C07 真实模型 Chat 接口验收

- 双卡短程 SFT step4 产物加载成功；共享模板 `messages_v1_system_into_user_assistant_end`，固定 prompts 生成 2 条，max_new_tokens=16。
- `REAL_EVAL_AND_CHAT_INTERFACE_PASS (quality requires human review)`。输出记录 `/root/rivermind-data/sft_verification/C_PreC08/20261127T143411_077434Z/real/chat_generation.json`。CPU 单测的角色、停止、模板与 UTF-8 逻辑通过；目标机实际生成内容尚未取得，不能断言回答质量。
- 最小接口可随 Phase C 阶段性冻结。正式模型、EOS 行为的实际质量、真实多轮能力、历史策略、并发与部署验收仍待后续阶段。未授权 C08。详见 [Phase C 验收](../Phase_C_SFT/C01_C07_pre_c08_verification.md)。

## 2026-11-28 — C-Lite 接口（候选交付记录）

`chat01_engine.py` 复用 Step05/06，chat/stream 支持请求级参数；`chat04_context.py` 自动裁剪完整历史轮次，保留原始 system 和当前 user；`chat02_cli.py` 保留列表式历史；`chat03_evaluate.py` 同时支持固定历史和连续多轮。固定历史评估不自动裁剪；不引入新依赖/独立 ConversationManager。D01–D05 CPU 功能候选通过，D06/C09 最终模型待验收。

## 最新验收（2026-11-28）

D01–D05 已合并进 111133 维护快照；MacBook 41/41（无失败/跳过），Tiny 3 cases 和 CLI smoke 已有报告，正式 SFT 最终权重已产生。D06 仍待云端最终模型实测与人工质量审核。备份/源码身份核验通过后在原项目目录继续维护，不要求创建 Evaluation 副本。详见 [D01–D06](D01_D06_chat_implementation.md) 和 [C09](../Phase_C_SFT/C09_sft_evaluation.md)。
