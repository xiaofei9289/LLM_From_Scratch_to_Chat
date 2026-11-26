# Structure Refactoring — 历史交付记录

> 以下为此前交付说明原文，保留历史验证边界，不表示此次文档整理重新执行了测试。

# Structure Refactoring — 调整与替换说明

基准：`LLM_From_Scratch_to_Chat_20261126_092134.zip`。在 B06.4 后、B06.10 前进行独立的工程结构整理。补丁不涉及模型、训练算法、DDP、BF16、Checkpoint、实验配置或依赖版本的改变。

## 1. 应用步骤（Windows PowerShell）

1. 在项目根目录确认 `git status --short`，先提交或备份自己的未提交修改。请勿直接覆盖更新于 092134 的文件。
2. 将补丁 ZIP 解压至项目根目录（ZIP 无外层项目目录），允许覆盖同名文件。包含 21 个新增/迁入文件和 18 个替换文件，共 39 个项目文件。
3. 确认新文件存在后，删除下列三个旧文件；若旧目录中还有自定义文件，先保留并检查，不递归删除目录。下面命令只删除明确的旧文件：

```powershell
Remove-Item -LiteralPath 'Step02_data/dataset.py'
Remove-Item -LiteralPath 'Workflows/Phase_A_Base_Pipeline/step00_01environment_validation/check_environment.py'
Remove-Item -LiteralPath 'Workflows/Phase_A_Base_Pipeline/step00_02corpus/workflow01_verify_corpus.py'
```

两个旧 Workflow 目录若确认为空，可以手动删除。无需删除 datasets、outputs、checkpoint、.venv、.git 或 uv.lock。不要保留旧模块作为兼容别名，以免误导；项目外自定义脚本如使用旧导入路径需同步修改。

## 2. 调整内容

- 4/5：新增 18 个空 `__init__.py`（核心包、资源包、Workflow、Test），保留原有 `__init__.py` 内容。`pyproject.toml` 改为 `namespaces = false`；不改包范围及 YAML package-data；Test 不进入安装包。预留空目录不建包。
- 6：本次 ZIP 没有 archive/，不操作归档或 Git 历史。
- 7：`Step02_data/dataset.py` → `Step02_data/data07_prepare_dataset.py`，原文件内容逐字节一致。`data05_get_dataset.py` 仅把遗留首行注释换为模块 docstring。同步 7 个 Python 文件中的旧模块引用（包括迁移后的环境检查、3 个其他 Workflow 和 3 个测试）。
- 8：保留 Phase B Workflow 扁平布局；README 新增 Phase A / B 组织规则和对应关系表。
- 9：`step00_01environment_validation/check_environment.py` → `environment_validation/workflow01_check_environment.py`，只更新内部模块检查列表；`step00_02corpus/workflow01_verify_corpus.py` → `step00_corpus/workflow01_verify_corpus.py`，内容不变。目录层级深度不变，ROOT 定位无需改动。
- 同步 README 和相关开发文档，保留明确标记的旧路径历史命令和历史实验结果；外部 Nanochat 的 dataset.py 链接不改。README/B06 的维护基准更新为 092134，B06.10 仍是下一任务。

## 3. 新入口与本地验收

```powershell
uv lock --check
uv sync --locked --inexact
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 5
uv run --no-sync python -m pytest Test --collect-only -q
uv run --no-sync python -m pytest Test -q
```

若未安装 pytest，可使用 `uv run --with pytest python -m pytest Test -q`。全量 pytest 包含 CPU 多进程验证；真实多 GPU 测试保持暂缓。不要因 CUDA 跳过项而认定验收失败，也不要把跳过项认定为通过。

可选真实语料 Corpus 验证（可能下载语料/生成验证产物）：

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step00_corpus.workflow01_verify_corpus
```

新数据准备入口仍是原来的 Workflow，调用新的 Step02 模块：

```python
from Step02_data.data07_prepare_dataset import prepare_dataset
```

建议回归通过后单独提交 Git：`git add -A` 前先确认没有其他无关改动，提交信息可为 `refactor: normalize packages and workflow paths`。

## 4. 本轮验证证据与限制

- setuptools 82.0.1：原版本普通包发现 5 个、namespace 发现 29 个；调整后普通包发现 25 个（不安装预留空目录）。
- Wheel 成功构建：检查全部 92 个应安装的 Python / YAML 文件均存在，Test 未进入 Wheel。3 个实验 YAML 保留。
- 全部实际 Python 源文件 AST 解析通过；新环境验证入口 `--help` 正常；旧模块路径在现行 Python/Markdown 中无残留（历史旧命令除外）。
- Phase B 配置、并行基础、混合精度及 Phase A 模型/训练回归：85 passed, 2 skipped。
- Phase A 数据回归：12 passed, 3 deselected；三个排除测试依赖缺失的 tokenizer 组件。
- 两次独立局部测试合计 97 passed、2 skipped；不是一次全量结果。
- 全量收集：157 tests collected，3 个收集错误（缺少 tiktoken）。当前环境另缺 pyarrow，且 Python 3.13.5 / PyTorch 2.10.0+cpu 与项目锁定环境不同。完整项目测试、uv 锁定环境复验以及真实 CUDA/NCCL 验收待进行。更广泛的包含 DDP 的局部运行超时，未计入通过结果；本轮不声明 DDP 回归通过。
- 数据回归出现 Python 3.13 multiprocessing fork 的两条 DeprecationWarning，未导致失败。本次未修改 multiprocessing 实现。

## 5. 文件清单

### 新增 / 迁入（21）
- `Experiment_Settings/__init__.py`
- `Experiment_Settings/config_loader/__init__.py`
- `Experiment_Settings/pretraining_configures/__init__.py`
- `Step02_data/data07_prepare_dataset.py`
- `Step03_model/__init__.py`
- `Step03_model/model00_configure/__init__.py`
- `Step03_model/model01_components/__init__.py`
- `Step04_training_pipeline/pipeline09_parallelism/__init__.py`
- `Step05_inference_pipeline/__init__.py`
- `Test/__init__.py`
- `Test/test_phase_B/__init__.py`
- `Workflows/Phase_A_Base_Pipeline/__init__.py`
- `Workflows/Phase_A_Base_Pipeline/end_to_end/__init__.py`
- `Workflows/Phase_A_Base_Pipeline/environment_validation/__init__.py`
- `Workflows/Phase_A_Base_Pipeline/environment_validation/workflow01_check_environment.py`
- `Workflows/Phase_A_Base_Pipeline/step00_corpus/__init__.py`
- `Workflows/Phase_A_Base_Pipeline/step00_corpus/workflow01_verify_corpus.py`
- `Workflows/Phase_A_Base_Pipeline/step03_model/__init__.py`
- `Workflows/Phase_A_Base_Pipeline/step04_training/__init__.py`
- `Workflows/Phase_A_Base_Pipeline/step05_inference/__init__.py`
- `Workflows/Phase_B_Base_Model_Scaling/__init__.py`

### 替换（18）
- `Development_Notes/Phase_A_Base_Pipeline/Step00_corpus.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step01_tokenizer.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step02_data.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step03_model.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step04_training_pipeline.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step05_inference_pipeline.md`
- `Development_Notes/Phase_B_Base_Model_Scaling/B00_overview.md`
- `Development_Notes/Phase_B_Base_Model_Scaling/B03_corpus_selection.md`
- `Development_Notes/Phase_B_Base_Model_Scaling/B06_training_configuration.md`
- `README.md`
- `Step02_data/data05_get_dataset.py`
- `Test/test_phase_A/test_end_to_end.py`
- `Test/test_phase_A/test_step02_corpus_integration.py`
- `Test/test_phase_A/test_step02_data.py`
- `Workflows/Phase_A_Base_Pipeline/end_to_end/workflow01_verify_end_to_end.py`
- `Workflows/Phase_A_Base_Pipeline/step02_data/workflow01_prepare_dataset.py`
- `Workflows/Phase_A_Base_Pipeline/step02_data/workflow02_verify_data.py`
- `pyproject.toml`

### 应删除旧文件（3）
- `Step02_data/dataset.py`
- `Workflows/Phase_A_Base_Pipeline/step00_01environment_validation/check_environment.py`
- `Workflows/Phase_A_Base_Pipeline/step00_02corpus/workflow01_verify_corpus.py`
