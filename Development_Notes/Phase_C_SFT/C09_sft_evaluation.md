# C09 — EXP001 正式 SFT 评估与 D06 联合验收

> **最新通用化候选（130013）**：D-Lite-V Universal，全自动评分；100/120题库及规则不变，共享协议+三个独立 profile/registry，C09/D06 可用 `--registry`，Phase E 新增 E07 跨实验报告；Serving 支持 registry 和动态模型发现。此次177项回归160通过/17依赖跳过，JS/真实HTTP FakeWorker PASS，新版浏览器因容器访问策略待Mac复验，真实参考权重/GPU未验。下方通用化前的实现与数值仅作历史，详见 [最新通用化契约](../Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md) 与 [待验收清单](../Pending_Verification.md)。

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

## 现行 C09 定量与生成协议

C09.02 原 JSON 及指纹保持不变；正式 NLL/PPL 已归档。C09.03 与 D06 使用一次 v2 联合生成、自动逐轮规则检查和原始行为记录，100案例/120轮，无人工/LLM评审。`C09_D06_INTERFACE_PASS_AUTOMATED_EVALUATION_COMPLETE` 是接口与评估流程完成而非分数阈值。当前正式生成未执行。详见 [v2 联合验收](../Phase_D_Chat_Pipeline/D06_C09_joint_acceptance.md)。C09.01 备份门槛不变。

## 历史 C09 记录（旧评分条款不再生效）

## 最新 C09.02 实测归档

源 JSON：`Verification_Evidence/C09_EXP001/assistant_evaluation.json`，SHA256 `8eb66d4190bf9c807ad9f17ffcbb2937666ff72a20d7bc6f898ab26fbb7fd93d`；本次直接读取快照原件，并与用户 scp / json.tool 输出核对一致。云端临时源 `/tmp/C09_EXP001_ATDake/assistant_evaluation.json`；MacBook 已有副本，云端持久化及后续异地覆盖仍需确认。

```json
{
  "checkpoint_step": 18262,
  "checkpoint_sha256": "18c2137e78a40b1c81329bd8fb60d0143208b08eabe60e781fc326369b9af38b",
  "tokenizer_sha256": "f22703d1d4cec612a421a268bf1161f6ec30839b7126a05a301f1c62f3ad17a3",
  "evaluation_dataset_sha256": "8fb702fe38d21ed3acadaffd1dfeacb1be8b8f6008587f8799c8cb9537373594",
  "template_version": "messages_v1_system_into_user_assistant_end",
  "precision": "fp32",
  "assistant_loss": 1.9959423281987552,
  "assistant_ppl": 7.359134481466114
}
```

PPL 与 exp(NLL) 数值一致。正式验证集为此前准备的5668样本；该 JSON 不独立报告有效监督 token 计数或实际样本计数，不补造。C09.02 已完成；C09.03/D06 正式生成及人工评分尚未执行。Base PPL 与 Assistant PPL 不可直接用于 SFT 改进归因。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> 2026-11-28；维护输入基准 `LLM_From_Scratch_to_Chat_20261128_111133.zip`。C08 已完成训练，C09.01 本地备份 PASS，夸克增量备份进行中；C09.02 已完成（见文首最新结果）；C09.03/D06 PENDING。旧命令保留供复现。

## 1. 目标与边界

不重新训练 EXP001，不重新准备 formal_001，不新开独立 Performance Pilot。复用 `post07_sft_evaluate.py` 做独立全量 FP32 Assistant NLL/PPL，复用 C-Lite Chat Workflow 做正式模型集成和生成评估，人工审核共用同一批生成结果。Phase E 标准 Benchmark/综合模型能力与系统性能另行验收，Phase F 部署延后。C09 不把 Base 原始文本 PPL 与 SFT Assistant PPL 直接比较。

## 2. C09.01 — 异地备份与源码冻结（当前）

已报告：OpenList 旧 daemon 状态异常，已通过 `nohup ./openlist server` 恢复连接；现有 Quark mount PASS；旧333文件/63分卷、Base 最终归档通过旧回读证据复用；最新日志 SCAN `llm_experiments`。没有新归档最终 PASS。不要中断正在运行的脚本或修改正在扫描的资产。

```bash
WORK=/root/rivermind-data/independent_backup_staging/exp001_incremental
cat "$WORK/run_status.json"
cat "$WORK/source_identity.json"
cat "$WORK/receipt.json"
```

等待实际状态 `EXP001_INCREMENTAL_READBACK_PASS`；未生成的文件不视为失败或通过。复核 `backup_plan.json`、`remote_audit.json`、receipt 指向的远端 `restore_catalog.json` 及本地 catalogs，确认最终权重、Tokenizer、数据、配置、训练源码、证据对应的可恢复位置与 SHA256；默认只复用旧回读而不重新下载。备份范围之外或排除项目不自动覆盖；BASE 根目录的 SFT TAR 如需精确原件另行上传与回验。独立备份与实际全量灾难恢复演练不同。

`source_identity.json` 的 `matches_training_plan=true` 才说明被检查的源码指纹匹配 C08 plan（范围是 Step* Python、准备 workflow、正式策略 YAML、pyproject 与 uv.lock，不是整个 Git 工作树）。若 false，当前源码仍须保留但不得标记为真实训练版本；从已有发布/快照恢复候选并用同一 `source_digest()` 核验，不修改 plan。确认匹配及异地备份后，归档至持久 `source_releases/EXP001_SFT_formal_001/`（避免覆盖既有归档）：

```bash
(
  set -e
  RELEASE=/root/rivermind-data/source_releases/EXP001_SFT_formal_001
  mkdir -p "$(dirname "$RELEASE")"
  mkdir "$RELEASE"
  tar --exclude=.git --exclude=.venv --exclude=__pycache__       --exclude=.pytest_cache --exclude='*.egg-info'       -czf "$RELEASE/source.tar.gz" -C /root LLM_From_Scratch_to_Chat
  cd "$RELEASE"
  sha256sum source.tar.gz > SHA256SUMS
  sha256sum -c SHA256SUMS
)
```

上例仅适用于当前树经核验匹配历史训练 plan、未创建归档目录的情况；若已存在先检查，不覆盖。保留历史训练配置、数据及环境记录；新增归档可在下一次增量备份独立覆盖。现有归档完整性与训练身份分别验证。无需永久维护 Evaluation 目录；完成上述门槛后，在原项目目录同步 MacBook 最新维护源码（123110 + 已补齐联合验收文件 + 最新实测证据与笔记；以实际新完整快照为准），不覆盖持久数据、正式 run、Checkpoint 或虚拟环境；不重新执行旧 `prepare/check`。

## 3. C09.02 — 全量 Assistant NLL/PPL

云端实际训练完成，独立定量评估已执行并归档；以下命令仅作历史复现参考，不是当前待办。验证集5668条来自正式数据准备结果；当前 CLI 校验数据身份、模板与 Tokenizer，并遍历验证集，使用 FP32 及有效监督 Token 加权。以真实 manifest 和报告为准。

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
DATA="$BASE/sft_datasets/exp001_minimind2_mini512_v001/dataset"
EVAL="$BASE/sft_verification/C09_EXP001_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$EVAL"
uv run --no-sync python -m Step06_post_training.post07_sft_evaluate     --checkpoint "$CKPT" --tokenizer "$TOKENIZER" --dataset "$DATA"     --device cuda --batch-size 16 --output "$EVAL/assistant_evaluation.json"
cat "$EVAL/assistant_evaluation.json"
```

必须核对 `checkpoint_step=18262`、`checkpoint_sha256=18c2137e78a40b1c81329bd8fb60d0143208b08eabe60e781fc326369b9af38b`、`tokenizer_sha256=f22703d1d4cec612a421a268bf1161f6ec30839b7126a05a301f1c62f3ad17a3`、`evaluation_dataset_sha256`（实际 manifest 所载身份）、`template_version=messages_v1_system_into_user_assistant_end`、`precision=fp32`、有限的 `assistant_loss` 与 `assistant_ppl`。实际输出 JSON 必须新建（禁止覆盖）。验证命令接口已查阅 111133 源码，未实际执行。`batch-size 16` 是建议的单卡评估参数，并非冻结训练 batch；如显存不足可减小，不修改训练配置。

## 4. D06 / C09.03 — 正式模型集成与联合生成评估

MacBook 历史41/41 + Tiny smoke 及最新139/139联合回归通过，固定24案例/29计划轮次协议验证通过。当前正式运行采用恢复后的 `workflow02_c09_d06_joint`，不再单独重复旧 workflow01 的三条 smoke。先完成备份、历史源码身份核验与同步；使用同一正式 checkpoint。命令及严格协议见 [D06/C09 联合验收](../Phase_D_Chat_Pipeline/D06_C09_joint_acceptance.md)。

技术预期状态 `C09_D06_INTERFACE_PASS_QUALITY_REVIEW_PENDING`，不是实测 PASS；保存原始生成、报告及29轮评分表，不将程序返回视为质量通过。

人工审核：逐案例保存 prompt、实际回答、预期/判定依据、通过/未通过、缺陷；说明采样随机性、能力上限与失败模式。固定历史测试不裁剪，连续多轮使用真实生成回答并自动裁剪历史；超长输入可能使整个评估退出，事前检查 case 预算。保留所有失败记录，不能只展示成功案例。与 Base 的文本续写能力比较需要独立合理协议，不能直接套同一 Chat 模板并将不同目标 PPL 作因果结论。C09/D06 质量门槛需操作者明确结论，未设数值阈值，不补造自动 PASS。

## 5. 最终归档与放行

C09 定量结果、正式生成 JSON、实际 prompts、Workflow 报告/日志、CLI smoke、人工评分与结论、最终 Checkpoint/Tokenizer/Dataset/Template 身份、外部备份 receipt/restore catalog 与训练源版本归档。完成后更新路线图、开发日志和待验收清单；Phase E/F 待独立验收。本文只依据上传快照、已有脚本与用户实际报告编制，没有执行新训练/评估或夸克操作。
