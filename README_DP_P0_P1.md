# B07 数据准备性能优化补丁（DP01–DP05）

基准：`LLM_From_Scratch_to_Chat_20261126_203925.zip`。本包包含8个 Python 文件、4份完整更新笔记和本说明；解压至**独立项目副本**的根目录。没有删除文件，不修改 `pyproject.toml` / `uv.lock`，不改变模型或训练配置。不要覆盖仍运行 `formal_v001` 的项目目录，也不要用旧 run ID 运行新版 workflow08。

## 1. 实现范围

- DP01：`ProcessPoolExecutor` + 现有 Reader 分片扫描，原始 SHA256 哈希片段缓存。FineWeb 污染检查重算交集；全局审计仍用 SQLite 批量插入及全局去重。保留所有原始训练文档、评估优先级和精确全文匹配语义。
- DP02：每个进程初始化一次冻结 Tokenizer，调用现有 tiktoken 批量编码和 TokenBinWriter；显式 train/val 且无限额时可用；其他情况回退原始串行路径。
- DP03：固定源文件顺序拼接 token bin，调整 uint64 offsets，复用原 Writer metadata 和全局 Index Builder；不得按 Worker 完成顺序合并或单独构建训练索引。
- DP04：稳定缓存目录，按内容 SHA256、源格式、分片位置、读取规则、相关源码、编码词表指纹及 dtype 确定缓存身份；验证每个缓存文件长度及 SHA256，损坏重建；临时目录完成后原子发布。原始哈希缓存与 eval 无关，eval 改变时重新求交集。仅支持单协调器独占缓存目录（正式 shell 已有 flock）。硬中断可能遗留 `.part_*` 临时目录，确认没有运行中的进程后可清理。分片级恢复覆盖扫描及编码，不支持在单个 shard 内恢复；BPE、抽样、最终合并及索引未实现内部断点，未验收实验重启时仍可能重复抽样和 BPE；只在词表指纹相同时复用编码缓存。已 accepted 实验仍沿用原有复用路径。缓存不是对外数据产物，迁移训练时不要求携带。
- DP05：独立 benchmark，固定语料与词表，冷启动进程且不使用分片缓存。输出审计/编码/合并/建索引耗时、吞吐、文件 SHA256、dataset fingerprint、加速比；标准库 resource 在 Linux 提供父进程与已退出子进程最大 RSS、CPU 时间（不是进程树同时峰值，也不是实时 CPU 利用率或磁盘 IO）。操作系统 page cache 未清空，重复测试时应说明测试顺序。
- DP06 自研 BPE Merge 不改。

## 2. 验收（先做，禁止直接正式运行）

```bash
uv lock --check
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb11_parallel_data_preparation.py -v
uv run --no-sync python -m pytest Test -q
```

新增测试在制作环境实际执行：6 passed, 3 skipped（缺 tiktoken / PyArrow）。其中模拟编码器测试不等同真实 tiktoken。原有三组相关测试：31 passed、1 failed、3 errors，失败/错误全部为缺少 PyArrow / tiktoken 的导入异常；没有完成完整回归。Python 3.13.5、CPU PyTorch 2.10.0 环境不是正式锁定环境。真实 Parquet + tiktoken、多进程 Dataset 指纹一致性、真实 Worker 失败边界需在项目 uv 环境全部通过后才能验收；不能仅凭本包编译成功认定已通过。

## 3. 性能对照（先跑小样本）

`--config` 使用已完成实验的 prepared_experiment.yaml；`--tokenizer` 使用同目录 tokenizer.json。下面两处路径请替换为实际 EXP002/EXP003 产物；建议先4–8个分片（EXP001 单个 train JSONL 不适合检验分片并行）。不要把性能测试放到仍在运行正式数据准备的同一服务器上抢 CPU/磁盘。

```bash
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow09_benchmark_data_preparation \
  --config /path/to/prepared/prepared_experiment.yaml \
  --tokenizer /path/to/prepared/tokenizer.json \
  --output-dir /root/rivermind-data/data_perf_v001 \
  --max-train-shards 8 --profiles 1x8 4x4 7x4
```

Benchmark 目录必须是新目录；所有配置必须匹配首个串行结果，否则停止。可增加 `4x8 7x8 14x4 28x2`，但逻辑 CPU 不等同物理核，Arrow/OS 自有线程与进程额外开销也要考虑；选择最快且资源合理的实测配置。`--profiles` 首项必须是 `1x8`。Benchmark 只构建临时数据，成功后清理，输出报告留存；它不修改原始正式产物。

## 4. 新版正式准备（可选，不是本轮必做）

如果 formal_v001 已完整成功，不需要为加速而重新生成全部正式数据。若需要全流程优化版，使用全新 run ID；首次会重新做实验，不能直接迁移旧 accepted marker，因为有独立 provenance/policy。

```bash
set -o pipefail
bash run_formal_data_preparation.sh \
  --run-id formal_parallel_v001 \
  --audit-workers 8 --encoding-workers 7 --encoding-threads 4 \
  --sampling-workers 8 --resume-shards \
  2>&1 | tee -a formal_parallel_v001.log
```

以上 8/7/4/8 是保守候选参数，非测得的最优值。相同命令、相同代码和数据根路径才能恢复同一 run ID。无参数仍保持串行默认。`--resume-shards` 缓存在 `formal_parallel_v001/shard_cache/{audit,encoding}`，缓存和最终数据需要额外磁盘空间。先检查 `df -h`，缓存不应与运行中作业共享。旧 `formal_v001` 不受本包修改（前提是使用独立项目目录）。

## 5. 验收标准

- 串行/并行审计统计、eval 清理、抽样结果相同；真实 Token IDs、offsets、metadata、全局三个索引及 dataset SHA256 完全一致。
- 中断/失败不发布最终 `_SUCCESS`；同身份已完成片段复用，损坏和身份变化重建。
- 完整 pytest 在正式环境通过，并记录真实 Parquet benchmark 耗时、内存、加速；没有实际加速数据之前，不承诺几倍加速。
