# B07-A.3 一键正式数据准备（候选数据版本）

适用源码基准：`LLM_From_Scratch_to_Chat_20261126_162254.zip`，以及之后仅更新的 Development Notes/脚本。将本包解压到项目根目录。会替换已有 `workflow05_prepare_experiment_data.py`（新增可选 `existing_tokenizer`，默认行为保持不变），新增 `workflow08_prepare_formal_corpus.py` 和启动脚本；下载脚本与先前交付版本相同。不要覆盖自己另行修改过的 Workflow，先比较差异。

```bash
cd /workspace/LLM_From_Scratch_to_Chat
set -o pipefail
bash run_formal_data_preparation.sh 2>&1 | tee formal_data_preparation.log
```

默认使用 `/root/rivermind-data/llm_experiments/formal_preparation/formal_v001`，复用已经下载并验证的文件。可设置 `LLM_CORPUS_ROOT` 更改数据根目录。只做数据准备，不启动 GPT 模型训练。不要在 torchrun 中执行。

## 执行顺序

1. 复用首批8个文件（固定 revision、size、SHA256），完成 MiniMind 四组内容哈希划分（99/0.5/0.25/0.25%，seed42）。Train 重复保留，Eval 精确去重。
2. EXP001：确定性散列抽样覆盖完整 Train；5M、10M 字符候选自研 BPE（6400词表），固定 Calibration 前1M字符上测试 roundtrip、压缩率、耗时和 RSS；只在达到完整词表的候选中按最高 bytes/token 选择，平局选择较小字符预算。此规则是候选筛选，不证明下游模型质量。
3. 通过现有 workflow05 审计、复用选中的 tokenizer.json，编码全部 Train/Val，生成 Memmap、索引和指纹。EXP001 暂定 2 × usable_train_tokens，实际 steps 按现有 config loader 解析。
4. 下载剩余236个 FineWeb-Edu 训练分片（完整244个原始文件，包括 MiniMind），所有文件校验。扫描全部240个训练分片，清理三组独立评估分片中的训练文本重复；按 Validation→Calibration→Test 优先级去除评估集之间及内部重复。两组英文实验共用清理后的评估文本，训练分片仍分别是前80/240片，保留训练原始文本及内部重复。
5. EXP002、EXP003 各自跨全部训练分片等字符配额的确定性散列抽样，自研 BPE 10M/20M字符候选，65536词表，按相同规则筛选；分别编码和验证。EXP002、EXP003 保留原配置目标训练 tokens。所有 split 采用精确全文 UTF-8 哈希语义，不检查近似/子串重复。原始 Reader 会过滤空字符串和非字符串，本工具不统计原始无效记录数；MiniMind 和 heldout 去除纯空白，FineWeb 原始 Train 保持不变。
6. 现有 workflow07 `check_plan` 做静态计划检查、重新检查原始输入和 Dataset 指纹、模型参数量及候选训练预算；只记录磁盘估算，不以历史容量作为设计约束。实际磁盘耗尽或 BPE 进程失败等真实错误仍会停止。最终正式训练配置、四卡 BF16、性能和数据许可未验收。

## 重跑与可选参数

同一 run-id 的配置/脚本策略必须一致。完成验收的实验重新核验后复用，未完成的实验保留失败目录并创建新的尝试目录，不能从任意 BPE merge 或半成品 Dataset 续跑。原始文件缓存永远先校验后复用，不自动删除损坏文件。若 HF 限流或下载失败，解决网络/权限/额度问题后重跑相同命令。脚本不绕过服务限制。

```bash
# 仅 MiniMind（可随后用相同 run-id 继续全部）
bash run_formal_data_preparation.sh --only-minimind
# 如需加测 20M/40M，使用新 run-id，原始文件仍共享
bash run_formal_data_preparation.sh --run-id formal_v002 --mini-budgets 5000000,10000000,20000000 --fine-budgets 10000000,20000000,40000000
```

默认每个实验两次完整 BPE 候选训练，纯 Python BPE 和 SQLite 审计耗时未实测，可能较长。若没有候选满足完整词表，明确停止，不偷偷缩减词表或改用第三方训练器。训练耗时/RSS与压缩率仅在当前 CPU 环境、指定样本上有意义。

## 产物及迁移

- `formal_preparation/formal_v001/EXP00x_accepted.json`：每组数据验收及候选预算，记录 prepared 目录、数据来源和证据。
- `formal_preparation/formal_v001/final_summary.json`：三组数据通过后汇总。
- `formal_preparation/formal_v001/tokenizers_and_reports.zip`：小型备份包，包含各组 tokenizer.json、配置与报告，不包含完整 Dataset、原始语料或抽样文本，不能单靠此包直接训练。
- 每组实际 `prepared/` 包含 tokenizer.json、dataset/、source_manifest.json、corpus_audit.json、dataset_stats.json、prepared_experiment.yaml 和 _SUCCESS。
- `prepared_experiment.yaml` 含云端绝对路径，仅为候选配置。完整迁移时应带上来源文件、四组文本/评估文本、对应 prepared 目录及审计证据；保留原路径或一致地重新绑定路径并核验，现有 check_plan 会检查 source_manifest 中的源文件身份。不得直接宣称已完成迁移验收。临时数据盘在释放前应备份。

## 本地验证范围

Bash 语法检查、Python 编译检查、模拟 JSONL 四组划分与抽样预算、模拟 240 个分片的评估集精确去重测试通过。未在云端执行完整下载、真实 PyArrow、BPE 或 Dataset 构建；本地运行环境缺少 tiktoken/PyArrow，未运行完整项目回归。正式语料许可和最终下游模型质量需要独立确认。
