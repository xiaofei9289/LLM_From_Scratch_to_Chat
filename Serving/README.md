# C-Lite+ Serving

Serving 从已冻结的模型 registry 读取 `own_sft`，按设备加载 FP32 模型。验收和启动使用同一份 registry。

## 1. 安装

在修订版项目根目录执行。使用独立的 Serving 环境。

```sh
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/llm-serving"
uv sync --locked --group dev --no-install-project
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip install --python "$PY" -r Serving/requirements.txt
uv pip check --python "$PY"
```

## 2. 登记重训后的 Base、SFT 和 Tokenizer

复制 [EXP001 资产清单模板](../Experiment_Settings/evaluation_protocols/exp001/assets.template.json) 到本次部署目录。

```sh
RUN_DIR="$PWD/outputs/serving_exp001"
mkdir -p "$RUN_DIR"
cp -n Experiment_Settings/evaluation_protocols/exp001/assets.template.json "$RUN_DIR/assets.json"
REGISTRY="$RUN_DIR/model_registry.json"
```

填入 Base 和 SFT Checkpoint 的绝对路径、SHA256 和 `global_step`，以及同一个 Tokenizer 的绝对路径和 SHA256。将 SFT Checkpoint 中的 `dataset_sha256` 填入 `own_sft`。模板中的模型结构和上下文窗口来自 EXP001 评估配置。如果本次只部署自己的 SFT，可以保留两个参考模型的 `unavailable` 标记。

用 `shasum -a 256` 查询文件哈希。把下面示例的路径换成实际 SFT Checkpoint，可读取所需的训练元数据；Base Checkpoint 的步数用同样的方法读取。

```sh
"$PY" - /path/to/sft_checkpoint.pt <<'PYTHON'
import sys
import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
for key in ("global_step", "dataset_sha256", "tokenizer_sha256"):
    print(key, checkpoint.get(key))
PYTHON
```

核对实际训练和验收记录后，填写 `provenance` 并将状态改为 `reviewed_formal_assets`。用新路径输出 registry。登记时的 CPU 加载检查会核对权重、词表和 SFT 的父 Checkpoint。

```sh
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow02_reference_models \
  --experiment exp001 --assets "$RUN_DIR/assets.json" \
  --smoke-device cpu --output "$REGISTRY"
```

## 3. 验证并启动

先在 CPU 上检查加载、预热、完整 JSON 响应和 SSE 响应，再使用同一份 registry 启动。

```sh
"$PY" -m Workflows.Phase_F_Deployment.workflow01_verify_serving \
  --registry "$REGISTRY" --devices cpu --output-root "$RUN_DIR/serving_check"

"$PY" -m Workflows.Phase_F_Deployment.workflow02_launch_server \
  --registry "$REGISTRY" --devices cpu --port 8000
```

在目标 CUDA 主机上先用 `CUDA_VISIBLE_DEVICES=0` 和 `--devices cuda:0` 做接口检查，再按实际可见设备启动，例如 `CUDA_VISIBLE_DEVICES=0,1` 和 `--devices cuda:0,cuda:1`。服务默认绑定 `127.0.0.1`。使用 Bearer key 时，在服务端进程的环境中设置 `LLM_SERVING_API_KEY`，客户端用相同的 key。用 `curl -fsS http://127.0.0.1:8000/readyz` 检查就绪状态。

支持 `/healthz`、`/readyz`、`/v1/models`、`/v1/chat/completions` 及同源静态 UI。健康检查不披露密钥或资产绝对路径。API 请求只接受 JSON，严格字段与角色检查；默认最大 64 新 token，硬上限128，context512，完整轮次裁剪，输入正文限制65536 bytes、消息数128、等待容量4、排队30s、从入队至响应的总预算120s（不含收 body；body 另设超时），输出缓冲16事件、停滞15s。时间限制为协作取消，不能抢占 GPU kernel。认证仅在配置 key 时启用，建议总是启用。未认证401、无效400、未知模型404、过大413、非 JSON 415、满队列429、服务失败503、超时504/408，断连/取消内部499。生成开始后错误走 SSE error/断开，不能伪装成功。

示例 JSON（`stream:false` 返回完整文本，`stream:true` 返回 SSE）：

```json
{"model":"exp001-sft-104m","messages":[{"role":"user","content":"你好"}],"temperature":0,"max_tokens":64,"seed":42,"stream":true,"stream_options":{"include_usage":true}}
```

`temperature=0` 映射 greedy；省略 seed/显式 null 随机；top_k 可选。只支持 n=1，不支持 top_p、tools、任意 stop strings、logprobs、multimodal 等；未知字段拒绝。`prompt_tokens` 为实际模板渲染/裁剪后的 token 数，`completion_tokens` 为真实采样数（**包含 assistant_end 若采样到**），不可见停止 token 不出现在文本。`finish_reason` 为真实 stop/length；取消不发布正常 finish。SSE 先 role、后 content、finish、可选 usage 空 choices chunk、最后 `[DONE]`；usage chunk 附非标准扩展 `serving_metrics`（设备、排队/生成时间、裁剪、峰值 allocated 显存等）。计时包含缓冲等待，不等同纯模型 decode。无持久请求日志、没有完整 OpenAI SDK/OpenWebUI/Dify 兼容性承诺。

## 4. HTTP 性能评估

正式 F04 性能测试不与训练/备份并行；E05 仍单卡引擎直接测试。服务已 ready、无其他请求时，在另一终端运行以下命令（设置同一环境变量 key，并通过 `/v1/models` 确认模型 ID）。

```bash
"$PY" -m Workflows.Phase_F_Deployment.workflow03_benchmark_serving \
  --model-id exp001-sft-104m --workers 1 --concurrency 1 2 4 --requests 16 --max-tokens 64 \
  --output /tmp/exp001_serving_n1.json
```

双卡重新启动后改 `--workers 2 --output /tmp/exp001_serving_n2.json`；负载固定，预热，按并发度分批封闭循环，输出所有请求状态、成功率可由 success/requests 算出、实际采样 tokens/s、requests/s、TTFT（首个非空可见内容，空答无 TTFT）、排队/时延 P50/P95、每卡峰值 allocated bytes。无预设2倍加速；保存原始证据，再按协议分析。此工具是候选测量入口，不自动宣布性能 PASS，不宣称已完成 E05。

## 5. UI 验收

通过真正浏览器验证中文/英文、HTML 作为文本显示、用户 A/B 历史独立、Reset 保留 system、停止后不提交半截回答、错误重试、拒绝超长当前输入。`Test/test_phase_F/browser_smoke.py` 提供可选 Playwright + 本地 Uvicorn 的 FakeWorker 测试（绝不作为真实模型质量或 GPU 性能证据）。需在另一个开发环境自行安装 Playwright 和 Chromium 后，从项目根目录执行 `python -m Test.test_phase_F.browser_smoke --chromium /path/to/chromium`；可省略路径使用 Playwright 安装的 Chromium。交付容器浏览器访问 loopback 被管理员策略阻止，实际 UI 验收仍待 MacBook；JS 语法通过，实际 HTTP socket、断连回收、benchmark 功能已用 FakeWorker 测试通过。

## 6. 局限与恢复

服务是受控实验而非生产 SLA；无自动 worker 重启/请求重放、无 TLS/反代内置、无跨请求 KV Cache、无 TP/continuous batching。致命 Worker 失败使整个池 not-ready，新请求拒绝；现有请求可清理退出。队列/任务只保留在内存。退出先取消等待/运行任务，30秒 Worker 清理超时则需进程管理器结束进程；不会声称尚运行的 GPU 已释放。完整浏览器功能、正式单/双卡长时间稳定性、跨设备容差、F04 性能与真实部署放行待核验。保持历史训练源码和正式资产不变。
