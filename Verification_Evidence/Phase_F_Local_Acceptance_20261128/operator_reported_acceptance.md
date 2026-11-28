# 2026-11-28 MacBook 本地技术验收 — 操作者报告摘录

**证据性质：** 根据本对话中用户粘贴的终端输出整理；不是重新执行的 Workflow，不是原始 pytest/XML、浏览器日志或正式 GPU report。原件保留在用户 MacBook。输入 ZIP `LLM_From_Scratch_to_Chat_20261128_123110.zip` 及补齐包已实际读取；本次未访问 MacBook/云端，未重新运行测试。

## 1. C09 及固定协议

- C09 原 JSON `Verification_Evidence/C09_EXP001/assistant_evaluation.json`，SHA256 `8eb66d4190bf9c807ad9f17ffcbb2937666ff72a20d7bc6f898ab26fbb7fd93d`（从输入 ZIP 实际计算）；终端输出数值与原件一致。
- `C09_D06_PROTOCOL_PREPARED: 24 cases; 29 planned turns; 22994664431c505e221fddd4bdf4700ada3b548ffa76c164e992178122a6e8a3`
- 固定 prompts 文件的 SHA256 已独立核对一致；未执行正式模型生成。

## 2. MacBook 独立 Serving 环境

路径 `$HOME/.venvs/llm-serving`；CPython3.12.13，`uv sync --locked --group dev --no-install-project` 后 `uv pip install -r Serving/requirements.txt`。安装前后 certifi 2026.10.23 → 2026.5.20、idna 3.20 → 3.17；38包兼容检查通过。Playwright 安装前 freeze 已保存；浏览器依赖安装后完整 freeze/check 待操作者补充。

## 3. 原始 report.json 的用户终端摘录

路径 `Verification_Evidence/Phase_F_Deployment/20261128T043911_912976Z/report.json`，run ID `20261128T043911_912976Z`。

```json
{
  "versions": {
    "torch": "2.15.0",
    "tiktoken": "0.14.0",
    "fastapi": "0.128.2",
    "uvicorn": "0.48.0",
    "pydantic": "2.13.5",
    "httpx": "0.28.1",
    "pytest": "9.2.0"
  },
  "pytest": {
    "tests": 139,
    "failures": 0,
    "errors": 0,
    "skipped": 0
  },
  "pytest_exit": 0,
  "status": "F_CPU_PASS_GPU_PENDING",
  "formal_smoke": null
}
```

```text
139 passed, 1 warning in 22.74s
F_CPU_PASS_GPU_PENDING /Users/xiaofei/01-LLM/project/LLM_From_Scratch_to_Chat/Verification_Evidence/Phase_F_Deployment/20261128T043911_912976Z
```

Warning: AnyIO pytest plugin imports CallSpec2 alias deprecated for pytest10; current run passes. No source modification required for this warning.

## 4. Browser smoke（用户终端摘录）

Playwright1.65.2 / greenlet3.5.6；Chrome for Testing159.0.8154.6 (Chromium v1255)、FFmpeg v1013、Chrome Headless Shell v1255，mac-arm64 安装成功。

```bash
set -o pipefail
"$PY" -m Test.test_phase_F.browser_smoke 2>&1 | tee "$EVID/browser_smoke.log"
```

```text
Benchmark saved: /var/folders/g6/8rtgds5j33l4ryq106pkhpcc0000gn/T/tmpes3wkid7/bench.json
BROWSER_FAKE_WORKER_WIRE_SMOKE_PASS: multi-turn, Unicode, escaped HTML, abort/retry, reset, separate sessions
HTTP_BENCHMARK_FAKE_WORKER_FUNCTIONAL_PASS (no performance claim)
```

临时 bench.json 未提供，不假设仍存在或将其视为真实性能报告。浏览器测试基于 FakeWorker，正式模型质量、真实 GPU 性能未知。

## 5. 综合结论

建议汇总 `F_CPU_AND_BROWSER_PASS_GPU_PENDING`。原始状态 `F_CPU_PASS_GPU_PENDING` 不覆盖。C09.02完成；C09/D06正式生成、E01–E06实施/正式评估、历史源码归档及夸克增量最终回验、真实单/双 GPU部署和F04性能仍待验收。
