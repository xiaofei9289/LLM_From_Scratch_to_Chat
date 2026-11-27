# B07-A.3 — Workflow10 跨版本续跑（formal_v001 → formal_v002）

## 1. 适用基准与范围

适用于 `LLM_From_Scratch_to_Chat_20261126_203925.zip` 已应用 `B07_DP_P0_P1_Parallel_Data_Preparation_203925.zip` 的项目。依据用户上传的 `cloud_sync_from_gpuhome_20261126_214043.zip`（云端证据，不含完整 raw / dataset 二进制），旧任务 `formal_v001` 停在 `PAUSED_AFTER_EXP002`，EXP001/002 已 accepted，EXP003 未完成。

只新增三个文件：

- `Workflows/Phase_B_Base_Model_Scaling/workflow10_resume_formal_preparation.py`
- `Test/test_phase_B/test_phaseb12_formal_resume.py`
- `README_Workflow10.md`

不需要替换 Workflow05/08/09，不新增依赖，不改训练 YAML、uv.lock 或原来的 policy。此工具是本次迁移专用入口，而非通用迁移框架。旧路径必须仍可访问；不适用于已经释放数据盘或迁移到不同绝对路径的实例。不要删除原目录、原 Accepted 标记、原 policy 或旧 EXP003 半成品。

## 2. 迁移的安全边界

1. 使用从真实云端证据归档计算出的四个 SHA256 信任锚，固定旧 `policy.json`、两份 Accepted 和完整 raw manifest。当前模板必须与旧 policy 的模板内容一致。若旧证据被改写（即使只是 JSON 格式或时间戳变化），也会拒绝；不要手工修改哈希绕过，请重新核查实际文件和证据来源。
2. 调用现有 Workflow08 `verify_raw()` 重新读取全部244个原始文件并计算 SHA256；检查固定仓库、commit、文件名和角色。不会重新下载。
3. 从旧 Accepted 的证据清单定位 split report，验证 MiniMind 四个 split 和 FineWeb 三个 clean held-out 文件真实哈希，检查 FineWeb report 恰好覆盖固定顺序的240个 train shards。这里复用旧污染扫描的已验收结果，不是重新执行240分片的污染扫描；精确全文哈希范围保持不变。
4. 调用现有 Workflow07 `check_plan()` 重算源文件、完整 Tokenizer 和 Dataset 指纹，检查 `_SUCCESS`、词表、索引配置与候选训练计划，核对旧 Accepted 的7项证据及稳定计划字段。动态剩余磁盘字段不用于历史等价比较。此处仅为 data/plan 检查，不是四卡 GPU 验收。
5. 目标 Run 使用独立 `policy.json`（绑定旧证据、新源码、模板、并行参数）。旧 Accepted 在新目录生成等值 JSON，仍引用 `formal_v001` 的实际数据目录；不复制大文件、不改旧文件。使用与原 shell 相同的 `.formal_data_preparation.lock` 排他锁；勿同时执行 Workflow08 或其他写入任务。
6. 复用 Workflow08 `prepare_one()` 仅准备 EXP003：按 240 shard 做确定性抽样、独立 BPE 训练（10M/20M chars）、校准选择、并行审计和编码、有序合并、原有全局索引与验收。保留原模板、固定 seed 和候选训练预算。EXP002 Tokenizer 不会被直接用于 EXP003 正式建库。
7. EXP003 完成后重新验证旧数据与 raw 文件、EXP003 指纹、新旧计划与 policy，才发布 `final_summary.json`。同时生成 `migration_report.json` 和轻量 `tokenizers_and_reports.zip`。归档不包含完整 Dataset 和 Raw 文件。

## 3. 部署与专项测试

在本地项目根目录解压更新包，保留目录结构，然后同步三个新增文件至云端对应路径。确认 P0/P1 优化包已同步且旧任务已停止。无需再次安装依赖。

```bash
cd /workspace/LLM_From_Scratch_to_Chat
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb12_formal_resume.py -v -ra
```

期望 8 passed / 0 failed / 0 skipped。可再运行全量回归：

```bash
uv run --no-sync python -m pytest Test -q -ra
```

按此前云端221 passed、2 skipped 加上新8项，若代码与测试收集无其他变化，预计229 passed、2 skipped；这是目标，不是已完成的云端测试。两项 RTX2080Ti 的原生 BF16 skip 仍须正式服务器验证。

## 4. 先执行只读检查（必须先看 PASS）

建议在 tmux 中执行，完整哈希校验会读取几十 GB 数据，可能需要数分钟，取决于磁盘速度；不会重建语料或 Dataset。

```bash
cd /workspace/LLM_From_Scratch_to_Chat
set -o pipefail
uv run --no-sync python -u \
    -m Workflows.Phase_B_Base_Model_Scaling.workflow10_resume_formal_preparation \
    --run-id formal_v002 --check-only \
    2>&1 | tee workflow10_check_only.log
```

预期：`PASS: legacy artifacts verified; no data preparation started.`

`--check-only` 不创建目标运行目录、不发布 Accepted 或 Summary，只打开已有数据根目录中的锁文件（缺失时创建锁文件）。默认数据根为 `/root/rivermind-data/llm_experiments`，若已设 `LLM_CORPUS_ROOT`，应指向原数据根。旧证据中的绝对路径不能随意重绑定。

若出现报错，请保留日志并停止。不要删除旧 policy、重新生成 uv.lock、修改信任锚或手工复制 Accepted 来绕过检查。若目标 run 已有同名非空无 policy 的目录，应使用新的合法 Run ID，而非删除旧数据。

## 5. 正式续跑 EXP003（只读检查通过后）

新建 tmux 会话（如果尚不存在）：`tmux new -s formal_resume`。

```bash
cd /workspace/LLM_From_Scratch_to_Chat
set -o pipefail
uv run --no-sync python -u \
    -m Workflows.Phase_B_Base_Model_Scaling.workflow10_resume_formal_preparation \
    --run-id formal_v002 \
    2>&1 | tee -a formal_v002_resume.log
```

默认参数：

| 参数 | 默认值 |
|---|---:|
| audit-workers | 7 |
| encoding-workers | 7 |
| encoding-threads | 8 |
| sampling-workers | 8 |
| shard cache | 始终启用（formal_v002/shard_cache） |

本轮真实 8 train shards benchmark 的 7x8 是已测最快：Audit+Dataset 258.024s → 63.056s（4.09x），不是完整240分片含BPE的实测加速；8个抽样进程尚未单独调优。无需再跑 Workflow09 才能使用这个配置。

同一 Run ID 必须保持相同代码和参数。若 Ctrl+C 中断，确认所有子进程已停止后，重新执行同一条命令。已继承的旧产物会重新验证；已完整 accepted 的 EXP003 会复用；未完成的 EXP003 由 Workflow08 在新 attempt 中重新开始抽样/BPE，只有输入、Tokenizer、代码及产物指纹一致的审计/编码分片可以复用缓存。不要认为任意步骤都可逐步恢复。不要将 `formal_v002` 交给 Workflow08 的通用 CLI（policy schema 不同）。

## 6. 最终收集

成功输出：`PASS: all three accepted; no GPT training. .../formal_v002/final_summary.json`

```bash
RUN=/root/rivermind-data/llm_experiments/formal_preparation/formal_v002
ls -lh "$RUN"/{policy.json,migration_report.json,EXP001_accepted.json,EXP002_accepted.json,EXP003_accepted.json,final_summary.json,tokenizers_and_reports.zip}
```

请保留 `workflow10_check_only.log`、`formal_v002_resume.log`、三组 Accepted、`migration_report.json`、`final_summary.json` 与轻量报告压缩包。正式训练前另需备份全部实际 Dataset 与必要来源，特别是云数据盘释放时不会保留。迁移报告明确标注 EXP001/002 路径仍在旧目录，因此禁止删除 formal_v001。新旧任务均未冻结正式 GPU 训练配置。

## 7. 本地验收与尚未完成的工作

- 本地语法检查与 CLI `--help` 已通过。
- 新增迁移专项 8 passed（3.60s）：合成244个原始文件、真实小型 Memmap/Index 文件及实际 Workflow07 指纹验证；模拟 Workflow08 `prepare_one` 以验证只调 EXP003、幂等复用、旧目录不变、只读检查、旧证据/raw/held-out/dataset 损坏拒绝、policy 变化拒绝、失败不发布 summary、继承标记变化拒绝。
- 已与实际证据归档核对：两个 Accepted 的 raw 记录与244文件完整 manifest 按角色拆分完全相同；旧三个模板 SHA256 与当前源码一致；两组 source manifest 的文件顺序及 tokenizer trials 记录与 Accepted 匹配。四个信任锚取自该归档的原始字节。
- 本地缺少 tiktoken、PyArrow；没有重跑全量回归，没有在真实完整云端产物上执行 `--check-only` 或正式 EXP003，也没有实测完整建库耗时。用户必须先执行云端专项测试和只读验证。8项专项不代替真实数据/BPE/多进程准备的端到端验收。
- Development Notes 已有此前的 4.09x benchmark 及 Workflow10 待开发记录；本包不覆盖笔记，待云端专项/只读/EXP003 结果后再更新实际验收状态。
