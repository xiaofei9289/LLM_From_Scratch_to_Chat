# E07 — D-Lite-V Universal：多实验通用化实施与验收

## 当前状态与唯一安装方式（2026-11-28）

输入唯一基准：`LLM_From_Scratch_to_Chat_20261128_130013.zip`，SHA256 `c6022c2b5c78a189bd86e75e725dfbae829f98e37bd2e983ae3163c8361c8a0f`，425 个文件。用户明确尚未应用先前 D-Lite-V 更新。此次 All-in-One 包含此前补丁的完整功能及通用化修订，直接覆盖 130013，**不要先安装或之后覆盖旧补丁**。不删除文件；原始 Step00–07、训练 YAML、pyproject.toml、uv.lock、历史验收报告及原有 v1 协议不变。Serving 仅扩展配置入口、模型发现与验证工具；WorkerPool/生成/调度代码不变。

**决策：D-Lite-V Universal（项目内部命名）**。只用确定性自动评分，不使用人工评分或 LLM-as-a-Judge；所有历史人工评价仅保留归档，不参与正式量化结论。人工操作授权、备份回验及资产来源确认仍属于工程治理，不是评分。

## 1. 公共逻辑与实验差异分离

```text
Experiment_Settings/evaluation_protocols/
  shared/
    standard_mcq.json          # ARC-Easy 与五科 C-Eval，固定采样规则
    verifiable_chat.json       # 共享生成约束、计数、题目/评分器哈希
    prompts.jsonl              # 100案例/120轮，与旧 v2 题库逐字节一致
    inference_benchmark.json   # 共同长度/文本、输出预算、重复次数
  exp001/evaluation.json       # 现有资产与历史证据已绑定
  exp002/evaluation.json       # 185M候选，参考 Nanochat d12
  exp002/assets.template.json  # 待批准，不可直接加载
  exp003/evaluation.json       # 561M候选，参考 Nanochat d20
  exp003/assets.template.json  # 待批准，不可直接加载
  exp001_c09_d06/               # 历史 v1
  exp001_c09_d06_v2/            # v2 原始协议、旧 CLI 兼容
Evaluation/
  experiments.py              # profile、公共协议、哈希校验
  model_registry.py            # 每实验身份，严格 role/step/config/sha
  protocol.py                  # 共享标准任务的实际样本冻结
  scoring.py                   # 同一确定性评分器（原样复用）
  adapters/                    # own / MiniMind2 / Nanochat候选 / lm-eval
  evidence.py                  # 独立历史证据导入
  cross_report.py              # 两/三实验报告可比性检查与汇总
```

三实验共享代码，配置不同：EXP001 104.03M、context512、vocab6400；EXP002 候选184.83M、context2048、vocab65536；EXP003 候选560.71M、context2048、vocab65536。Profile 的 model 必须等于对应预训练 YAML，整份 YAML SHA256 亦固定；以后正式参数变动必须先审核、版本化 profile 与训练配置，重新锁定 registry，不能让旧身份静默继承新配置。EXP001 原权重 SHA256、step10705/18262、参考 Base、Tokenizer、B09/C09 路径及归档哈希已迁入 profile。旧 `build_registry` EXP001 参数方式保留。

- E01 冻结一次公共标准题库：固定 seed42、zero-shot、同一512 Token评分窗口，ARC-Easy test上限100、C-Eval五个 val 科目各上限20。冻结真实文档、任务配置、sample ID、版本及评估源码。不是全量榜单。保留整个冻结文件；源码/依赖改变不得冒充同一协议。
- E02 使用同一套 model registry。EXP002/003 模板 `status=pending`，明确拒绝执行；仅未来来源已核实、实际训练通过后使用 `reviewed_formal_assets` manifest。原有训练准入不因 manifest 而解除。可缺参考 Chat，但不能代用其他模型；报告标明 PARTIAL。
- C09/D06 `--registry` 从本实验 own_sft 自动导出专属资产/上下文策略；100题及评分器不变。报告绑定 registry 哈希；E04 校验归档协议和逐轮评分，直接复用本实验正式 own_sft native 输出。旧 EXP001 显式权重参数方式仍可用。
- E03 和 E04 plain-text 使用共同512 Token上限；native chat 记录各模型原生模板与实际 context，不把 512 和 2048 的原生条件假装完全相同。原生多轮严格历史；超长/未生成保留计分分母。
- E05 共同 synthetic 32/128/256 Token与共同短/中/长文本、固定32/64生成，单设备；保留真实输入长度。不同硬件或不同时长不能直接归因模型大小。更长上下文附加条件需新协议，不能污染共同条件。
- E06 复用 EXP001 B09/C09；后续同结构 B09 TAR（内部SHA256清单、reference_identity、comparison）及原生 C09 JSON 通过 manifest 显式绑定导入。缺少证据保持 `E_PARTIAL_EVIDENCE`。原 B09 BPB 不跨不同文本集合比较。
- E07 `workflow07_cross_experiment_report` 核验 E06 的报告 SHA256 清单；同冻结标准协议/环境才并列 MCQ，同公共数据规则才并列生成；性能要求同冻结协议、工作负载与环境。只列至少两个实验有观测的共同角色/条件/指标，不补零、没有混合总分。原生上下文、实际输入长度另列；是系统级比较，不是参数量因果推断。不同文本 BPB、不同训练 PPL 从跨实验指标表排除。若需要三模型统一 BPB，应未来另冻结共同文本并统一可评分集合；本次没有重跑 B09，也未新增一套 BPB 算法。

## 2. 未来资产清单格式（示意，不是可执行身份）

将 `assets.template.json` 复制到独立运行目录，不覆盖仓库内 pending 模板。先确认对应训练完成、真实文件与来源，再填写。以下是 own 角色字段说明：

```text
experiment_id: exp002 或 exp003
status: reviewed_formal_assets
provenance: 实际正式训练发布/验收/参考来源记录
models:
  own_base:
    kind: own
    stage: base
    step: 实际最终 global_step（正整数）
    context: 该正式 profile 的 context_length
    model_config: 对应 profile 内完整 own_model_config 对象
    weights: {path: 实际本地文件, sha256: 实际64位SHA256}
    tokenizer: {path: 实际本地文件, sha256: 实际64位SHA256}
  own_sft:
    kind: own
    stage: sft
    step: 实际最终 global_step
    context: 同上
    model_config: 同上
    weights: 同上（SFT checkpoint）
    tokenizer: 同上（必须与 own_base 同身份）
    dataset_sha256: 实际 SFT 数据 manifest SHA256
  reference_base: （见下节；或者 status=unavailable, reason=...）
  reference_chat: （见下节；或者 status=unavailable, reason=...）
historical:
  B09: {path: 该实验真实归档TAR, sha256: 实际SHA256} # 可选
  C09: {path: 该实验真实评估JSON, sha256: 实际SHA256} # 可选
```

`--assets` 接收 JSON，不是上面的说明文字。自己的实际 checkpoint metadata（step、模型配置、Tokenizer、SFT task/template/parent/dataset）在 E02 load、C09/D06、Serving 启动时核验；Base/SFT 不能混用、不能不同词表。参考角色必须指定 `kind=reference`、`stage=base/sft`、`family=nanochat`、`context`、`repo`、`revision`（完整权重仓库commit）、`weights`、`tokenizer`、`config`（每个都含 path+sha256）、`layout`、`source_dir`、`source_revision`、`tokenizer_format`、`tokenizer_provenance`。仍需真实来源证据，不以文件哈希代替官方 provenance。

## 3. Nanochat Adapter 的明确边界

候选适配 `d6d86cb` 时代的原生 `GPT/GPTConfig`、`KVCache`。已核对 [gpt.py](https://github.com/karpathy/nanochat/blob/d6d86cb/nanochat/gpt.py)、[engine.py](https://github.com/karpathy/nanochat/blob/d6d86cb/nanochat/engine.py)、[tokenizer.py](https://github.com/karpathy/nanochat/blob/d6d86cb/nanochat/tokenizer.py)、[checkpoint_manager.py](https://github.com/karpathy/nanochat/blob/d6d86cb/nanochat/checkpoint_manager.py)。本地 trusted checkout 要求完整 commit、干净工作树；仅接受 `layout=nanochat_d6d86cb_native`，`config` 为包含 model_config 的 JSON 或直接 GPTConfig，权重为 tensor-only 原生 state dict（weights_only=True），不自动下载或执行远程代码。

安全 tokenizer 格式：`hf_tokenizer_json` 或 `tiktoken_json`。后者的 JSON 精确字段 `name`, `pat_str`, `mergeable_ranks`（`[[base64字符串, int rank], ...]`）, `special_tokens`（name -> id）。原生 pickle 不在本适配器中反序列化；若权重发行仅提供 pickle，后续须从可信源审阅并离线导出安全等价格式，保存原始及转换身份、核对词表/编码一致性，不得自行猜词表。参考 Chat 使用原生 role 标记，system 合并第一 user（两换行），不执行 Engine 内的工具/计算器；生成只采样指定 ordinary/stop token。Native GPT 的 RoPE buffers 按原源码保留 BF16，参数和主要计算 FP32/TF32 off，报告标注该差异。模型参数、权重布局、缓存与真实输出仍待正式验收。

EXP002 的 `sh-lee/nanochat-d12-base` 可能含 course_patch，EXP003 参考 revision 尚未锁定；如果实际源码/结构不符合上述 API，必须按实际版本增加适配，不强制转换、不自动用其他版本替代。未执行真实 Nanochat 权重加载；新增专项是配置/模板/模拟缓存验证，不是 d12/d20 正式验收。Nanochat CORE/ChatCORE 官方扩展留至对应正式实验确定版本与官方协议后，避免重新实现榜单。

## 4. 通用执行接口

当前 EXP001 按 `Evaluation/README.md` 原有命令运行；优先完成 MacBook 回归、浏览器复验、外部库 smoke、真实备份及历史源码身份。EXP002/003 未开始正式训练，不运行下列正式命令。下例 `EID/ASSETS/P/R/RUN/JOINT/PY` 均须设置为真实路径与对应实验，`P` 可复用完全相同的冻结公共 E01 文件。

```bash
# Future example: after formal training/assets have actually passed
EID=exp002
# ASSETS=... (reviewed local asset manifest)
# PY=... (dedicated evaluation interpreter)
# P=... R=... RUN=... (new immutable output paths)
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow01_freeze_protocol --output "$P"
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow02_reference_models \
  --experiment "$EID" --assets "$ASSETS" --smoke-device cuda:0 --output "$R"
"$PY" -m Workflows.Phase_D_Chat_Pipeline.workflow02_c09_d06_joint \
  --registry "$R" --device cuda:0 --output-root "$RUN/joint"
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow03_evaluate_base \
  --protocol "$P" --registry "$R" --model-id own_base --device cuda:0 --output "$RUN/standard_own_base.json"
# JOINT=... (exact completed joint run path)
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow04_evaluate_chat \
  --registry "$R" --model-id own_sft --mode native_chat --joint-run "$JOINT" --output "$RUN/native_own_sft.json"
# E05/E06 same interfaces as EXP001, use the correct registry and explicit result artifacts.
# E07 (after at least two E06 reports exist, using actual paths):
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow07_cross_experiment_report \
  --reports "$REPORT_EXP001" "$REPORT_EXP002" --output-dir "$CROSS_OUTPUT"
```

Phase F 保留旧 EXP001 flags；未来启动及正式 smoke 可用 `--registry "$R"`，不能同时传旧 checkpoint/tokenizer flags。浏览器每次请求先通过经鉴权的 `/v1/models` 发现唯一服务模型 ID；HTTP benchmark 使用 `--model-id exp002-sft` 或 `exp003-sft`。Serving 的 Top-K 6400、max output128 是本候选共同服务限制，不代表模型词表/上下文上限。Serving 环境不增加 lm-eval 等评估依赖。启动仍默认 loopback 私有访问。

Phase C 的训练/数据核心已经配置驱动。本次保留 EXP001 专属 `workflow02_prepare_formal_sft.py`、`workflow01_verify_before_c08.py`、既有正式模板及训练身份不变；未来 EXP002/003 的正式语料、训练预算、独立授权及 C08 准备适配仍须确认后实施，不能把 EXP001 的冻结资产或语料套到未来实验。此次通用化是评估/对话验收/部署入口，不是未来正式训练已就绪。

## 5. 本次实际交付验证

- 177 项联合 CPU 回归：160 passed / 17 skipped / 0 failed，13.94s。15缺 tiktoken、1缺 lm_eval、1缺 transformers；新增13项通用化相关测试（含参数化实例与通用 API）。原139/139及旧 D-Lite-V 164项是历史，不重写。
- C09/D06 prepare-only：100 cases / 120 planned turns；`03cbff58f75d6291d2565ba14c0d06b10977690d1604b13103e888376c3b7f3a`。
- Node JS syntax PASS；真实本地 Uvicorn HTTP FakeWorker `exp003-sft` 模型发现、错误模型拒绝、三档并发每档4请求成功（仅功能，无性能主张）。
- 新版真实 Chromium smoke 已尝试，容器策略 `ERR_BLOCKED_BY_ADMINISTRATOR`；新版 UI 不能标 PASS。MacBook 已有 Playwright 与 Chromium，可直接重跑新版 smoke。原 139/139 及旧浏览器日志保留历史。
- 未实测：真实依赖安装/题库冻结、真实参考权重与 GPU、正式 C09/D06 自动生成、E03–E06 正式结果、跨真实实验报告、正式 F04。未改变训练算法或正式权重。夸克最终回验、历史训练源码身份/冻结仍待确认。

证据目录：`Verification_Evidence/D_Lite_V_Universal_130013_CPU/`。前一交付目录 `D_Lite_V_130013_CPU/` 仅为通用化前候选历史记录。
