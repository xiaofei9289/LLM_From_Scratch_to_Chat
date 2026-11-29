# Stage00 Minimal — 语料获取与下载策略（当前设计）

## 设计目标

小白化、直接、易读、无冗余、无过度防御。语料下载仍在 Stage00；现有库负责网络传输、缓存、并行下载，项目只控制文件身份和实验流程。不再维护通用 HTTP 下载器、自定义 HF URL 解析、单文件下载专用接口、Manifest 自动发现、自研线程池或重试循环。

## 使用方式

只支持两种输入：本地文件/目录，或显式 Hugging Face 配置。文件列表由 `resolve_sources()` 确定，供 Tokenizer 和 Dataset 共享。Reader、Split、Audit 不变。正式语料使用仓库 commit SHA + 每个文件的 SHA256，正式脚本另检查字节数。

```yaml
preparation:
  source:
    train_source:
      repo_id: jingyaogong/minimind_dataset
      revision: f66c92ca277fe7a71a217a1d1e8d43a84684f934
      files:
        pretrain_hq.jsonl: 82b19375460d44feb15937ea3712121b5292271cf18eb87407b6d3e27427c18b
    val_ratio: 0.01
    download:
      mode: auto
```

此为接口示例，不是正式 EXP001 重训配置。正式流程继续使用冻结的语料选择和四集合划分。已有本地数据使用 `train_source: /path/to/train.jsonl` 和 `val_source: /path/to/val.jsonl`；不要将历史 `use_manifest` 或 `hf://` 输入直接传给新配置。历史配置若需重新准备，应在副本中迁移，原始证据不变。

`download_corpus()` 对缺失文件统一调用 `huggingface_hub.snapshot_download()`，无需区分单文件/批量。使用同一 repo、revision、精确文件列表和 SHA256：已存在文件先校验，缺失文件在同一磁盘临时目录下载，全部校验后用硬链接发布，不覆盖旧文件。保留原有 `storage_dir/huggingface/<repo-revision SHA256>/filename` 布局，便于复用已验证的旧语料。批次失败的临时文件不作自定义续传；镜像可能重新下载缺失批次。

下载模式：`auto`（默认，官方网络异常后回退 HF-Mirror）、`official`、`mirror`、`local`（仅复用已有完整文件）。支持 `LLM_CORPUS_DOWNLOAD_MODE`、`LLM_CORPUS_MAX_WORKERS`、`LLM_CORPUS_ETAG_TIMEOUT` 或 `download` 配置；显式配置优先。不对鉴权、版本不存在、文件内容错误自动换源。Hub 错误没有可识别的网络原因时直接报错，可手动使用 mirror；镜像不是另一份语料。

```bash
# 云端新准备目录示例；不要覆盖 EXP001 冻结报告。
LLM_CORPUS_ROOT=/root/rivermind-data/llm_experiments_minimal \
LLM_CORPUS_DOWNLOAD_MODE=auto bash download_formal_corpus.sh exp002
```

正式下载脚本继续保留原始 REMOTE 数据清单，按仓库批量下载，核验后生成原有格式的报告（含 download_endpoint）；若同名验收清单已存在，停止并要求新的准备目录，不覆盖历史记录。报告 `source` 字段保留历史 URI 字符串作为身份标签，Workflow08 对固定预期字符串直接比对，不提供通用 URI 下载兼容层。历史 `source_manifest.json` 的 `mutable_hf_urls` 字段仍保留供旧验收记录读取；新输入不允许未固定的远程来源。C08 下载接口改用结构化参数，但历史报告 SOURCE 标签保持不变；旧训练计划必须使用其原冻结源码，不能用当前源码重写计划。

四个 Phase A 现行真实语料 Workflow 固定至 B07 已验收的 WikiText revision `b08601e04326c79dfdd32d625aee71d232d685c3` 与 SHA256 `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`（基线内 B07_A2 prepared_cpu/gpu source_manifest.json），避免旧 main 分支 HTTP 下载；未重新执行真实网络验证。旧 Phase A 历史结果不改写。

## 实际交付验证与边界

- 091953 原版 Sources 287 行；HF Mirror 436 行；Slim 201 行；Minimal 129 行。原始模型配置、冻结数据清单、Reader/Split/Audit、Step01–07、Evaluation、Serving 不变。
- 2026-11-29 用户报告 HF Mirror 中间版专项49 passed、Phase A/B 306 passed / 2 CUDA skipped；日志保留。Slim 交付侧曾报告50 passed、1 deselected；用户未确认已在 Mac 应用或测试。不能把历史结果视为 Minimal 的验收。
- Minimal 交付环境实测：76 passed、4 skipped（缺 tiktoken）、1 deselected（缺 PyArrow）；范围 Stage00 专项、B09/B10/B12、Phase C。网络下载使用模拟，正式选取8/84/244个文件由模拟验证。无正式数据下载或训练。
- MacBook 完整 Phase A/B/C 回归与真实国内网络下载待验收。只在新的准备目录使用新版本，不要求重跑 EXP001 或改写冻结资产。

## MacBook Minimal Regression Acceptance — 2026-11-29

- Replacement identity: 31/31 PASS.
- corpus01_sources.py: 129 lines (original: 287).
- Phase A/B/C: 314 passed, 2 skipped in 51.06s.
- Both skipped tests require CUDA.
- Git diff check: PASS.
- Evidence: Verification_Evidence/Stage00_Minimal_20261129/macbook_regression.log.
- Status: LOCAL_PASS_GPU_AND_NETWORK_PENDING.
- Historical EXP001 frozen releases remain unchanged.
