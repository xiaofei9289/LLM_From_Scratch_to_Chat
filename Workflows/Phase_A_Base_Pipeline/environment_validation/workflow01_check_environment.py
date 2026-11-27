"""阶段就绪验证：支持 Step00 至 Step05，不安装或更新依赖。"""

import argparse
import importlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[3]
# 累积检查：每个阶段在上游阶段基础上新增所需依赖。
PACKAGES = {"requests": "requests", "pyarrow": "pyarrow.parquet", "pytest": "pytest"}
TOKENIZER_PACKAGES = {"regex": "regex", "tiktoken": "tiktoken"}
DATA_PACKAGES = {"numpy": "numpy", "torch": "torch"}


def report(ok, name, detail):
    """打印检查结果，并返回是否通过。"""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def check_command(name, command):
    """运行 uv 检查命令，保留原始诊断信息。"""
    result = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, errors="replace"
    )
    detail = (result.stdout + result.stderr).strip()
    return report(result.returncode == 0, name, detail or "OK")


def check_environment(step):
    print(f"=== Step{step:02d} - Environment Verification ===")
    print(f"Project: {ROOT}")
    print(f"Interpreter: {sys.executable}\n")
    results = []

    # 1. Python 和项目虚拟环境
    results.append(report(sys.version_info >= (3, 12), "Python", sys.version.split()[0]))
    # uv 支持将项目虚拟环境放在数据盘；相对路径按项目根目录解析。
    expected_env = (ROOT / os.environ.get("UV_PROJECT_ENVIRONMENT", ".venv")).resolve()
    results.append(report(
        Path(sys.prefix).resolve() == expected_env and (expected_env / "pyvenv.cfg").is_file(),
        "Project virtual environment", f"{sys.prefix} (expected: {expected_env})",
    ))

    # 2. 项目配置、锁文件和 uv
    project_file = ROOT / "pyproject.toml"
    lock_file = ROOT / "uv.lock"
    results.append(report(project_file.is_file(), "pyproject.toml", str(project_file)))
    results.append(report(lock_file.is_file(), "uv.lock", str(lock_file)))
    config = {}
    if project_file.is_file():
        try:
            with project_file.open("rb") as file:
                config = tomllib.load(file)
        except (OSError, tomllib.TOMLDecodeError) as error:
            results.append(report(False, "Project configuration", str(error)))

    uv = shutil.which("uv")
    if uv:
        results.append(check_command("uv version", [uv, "--version"]))
        if project_file.is_file() and lock_file.is_file():
            results.append(check_command("Lockfile consistency", [
                uv, "lock", "--check", "--offline", "--no-python-downloads",
                "--python", sys.executable,
            ]))
        results.append(check_command("Installed dependency consistency", [
            uv, "pip", "check", "--python", sys.executable,
        ]))
    else:
        results.append(report(False, "uv", "Not installed or not on PATH"))

    # 3. 检查当前阶段依赖：已安装、可以正常导入
    versions = {}
    packages = PACKAGES.copy()
    if step >= 1:
        packages.update(TOKENIZER_PACKAGES)
    if step >= 2:
        packages.update(DATA_PACKAGES)
    for package, module in packages.items():
        try:
            version = importlib.metadata.version(package)
            importlib.import_module(module)
        except Exception as error:
            results.append(report(False, package, f"{type(error).__name__}: {error}"))
        else:
            versions[package] = version
            results.append(report(True, package, f"{version} (import OK)"))

    # 4. 检查 pyproject.toml 声明的版本要求。
    # packaging 是 pytest 的依赖，用它解析版本约束，无需自己实现比较算法。
    try:
        from packaging.requirements import Requirement
        from packaging.specifiers import SpecifierSet
    except ImportError:
        results.append(report(False, "Version constraints", "packaging unavailable; install pytest"))
    else:
        project = config.get("project", {})
        required_python = project.get("requires-python", "")
        python_version = sys.version.split()[0]
        if required_python:
            results.append(report(SpecifierSet(required_python).contains(python_version),
                                  "Python version constraint", f"{python_version}; required {required_python}"))
        dependencies = project.get("dependencies", []) + config.get("dependency-groups", {}).get("dev", [])
        for item in dependencies:
            if not isinstance(item, str):
                continue
            requirement = Requirement(item)
            name = requirement.name.lower()
            if name in versions and (not requirement.marker or requirement.marker.evaluate()):
                version = versions[name]
                results.append(report(requirement.specifier.contains(version),
                                      f"{name} version constraint", f"{version}; required {requirement.specifier or 'any'}"))

    # 5. 汇总环境检查结果
    print(f"\nChecks: {sum(results)}/{len(results)} passed")
    if all(results):
        print("Environment Verification: PASSED")
        return results

    print("Environment Verification: FAILED")
    print("Review the FAIL entries. No dependencies were installed or updated.")
    print("If needed, run uv sync or uv add --dev pytest, then check again.")
    print("If offline lock checking fails due to missing cache, retry uv lock --check with network access.")
    return results


def check_imports(step):
    """检查当前阶段及上游核心模块能否正常导入。"""
    print(f"\n=== Step{step:02d} - Import Verification ===")

    # 直接运行脚本时，Python 默认从脚本目录查找模块。
    # 将项目根目录加入搜索路径，确保导入当前项目中的源码。
    sys.path.insert(0, str(ROOT))
    modules = [
        "Step00_corpus.corpus00_config",
        "Step00_corpus.corpus01_sources",
        "Step00_corpus.corpus02_reader",
        "Step00_corpus.corpus03_split_train_val",
    ]
    if step >= 1:
        modules += [
            "Step01_tokenizer.tokenizer00_config",
            "Step01_tokenizer.tokenizer01_bpe_core",
            "Step01_tokenizer.tokenizer02_tokenizer",
            "Step01_tokenizer.tokenizer03_train_bpe",
            "Step01_tokenizer.tokenizer04_train_tokenizer",
        ]
    if step >= 2:
        modules += [
            "Step02_data.data00_config",
            "Step02_data.data01_preparation",
            "Step02_data.data02_binary_writer",
            "Step02_data.data03_indexed_corpus",
            "Step02_data.data04_index_builder",
            "Step02_data.data05_get_dataset",
            "Step02_data.data06_data_loader",
            "Step02_data.data07_prepare_dataset",
        ]
    if step >= 3:
        modules += [
            "Step03_model.model00_configure.model00_config",
            "Step03_model.model01_components.component01_embedding",
            "Step03_model.model01_components.component02_norm",
            "Step03_model.model01_components.component03_rope",
            "Step03_model.model01_components.component04_attention",
            "Step03_model.model01_components.component05_mlp",
            "Step03_model.model01_components.component06_kv_cache",
            "Step03_model.model02_transformer_blocks.transformer_block",
            "Step03_model.model03_GPT_model.gpt_model",
        ]
    if step >= 4:
        modules += [
            "Step04_training_pipeline.pipeline01_configure",
            "Step04_training_pipeline.pipeline02_loss",
            "Step04_training_pipeline.pipeline03_optimizer",
            "Step04_training_pipeline.pipeline04_scheduler",
            "Step04_training_pipeline.pipeline05_checkpoint",
            "Step04_training_pipeline.pipeline06_evaluator",
            "Step04_training_pipeline.pipeline07_trainer",
            "Step04_training_pipeline.pipeline08_pretrain",
        ]
    if step >= 5:
        modules += [
            "Step05_inference_pipeline.inference00_config",
            "Step05_inference_pipeline.inference01_loader",
            "Step05_inference_pipeline.inference02_sampling",
            "Step05_inference_pipeline.inference03_generator",
            "Step05_inference_pipeline.inference04_engine",
            "Step05_inference_pipeline.inference05_run",
        ]
    results = []
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception as error:
            results.append(report(False, module, f"{type(error).__name__}: {error}"))
        else:
            results.append(report(True, module, "import OK"))

    print(f"\nImports: {sum(results)}/{len(results)} passed")
    print(f"Import Verification: {'PASSED' if all(results) else 'FAILED'}")
    return results


def main(step):
    # 环境不满足要求时，不再进行模块导入验证。
    environment_results = check_environment(step)
    if not all(environment_results):
        print("\nImport Verification: SKIPPED (environment check failed)")
        print("Readiness Verification: FAILED")
        return 1

    import_results = check_imports(step)
    results = environment_results + import_results
    print(f"\nTotal Checks: {sum(results)}/{len(results)} passed")
    if all(results):
        print("Readiness Verification: PASSED")
        stage = {0: "Corpus", 1: "Tokenizer", 2: "Data Pipeline", 3: "GPT Model", 4: "Training Pipeline", 5: "Inference Pipeline"}[step]
        print(f"Ready for Step{step:02d} {stage} testing.")
        return 0

    print("Readiness Verification: FAILED")
    print("Review the failed imports before running tests.")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the environment and module imports for a development step.")
    parser.add_argument("--step", type=int, choices=[0, 1, 2, 3, 4, 5], default=0, help="0: Corpus; 1: Tokenizer; 2: Data Pipeline; 3: GPT Model; 4: Training Pipeline; 5: Inference Pipeline (cumulative).")
    args = parser.parse_args()
    sys.exit(main(args.step))
