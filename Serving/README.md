# C-Lite+ Serving — 使用说明

**Universal update (2026-11-28):** old EXP001 CLI remains supported; `workflow02_launch_server --registry /actual/frozen_registry.json` and `workflow01_verify_serving --registry ...` select the experiment's verified `own_sft`. Future EXP002/003 reviewed asset registry required; no training authorization inferred. UI discovers the one served model from authenticated `/v1/models`; `workflow03_benchmark_serving --model-id exp002-sft` selects the corresponding model. Browser smoke fixture now uses synthetic `exp003-sft`; re-run it locally. HTTP FakeWorker wire and JS syntax PASS; current Chromium container blocked navigation, so prior MacBook browser evidence is historical. Common API Top-K 6400 and 128 max generated tokens remain service limits, not model vocab/context. See E07 contract for all future asset constraints.

本目录实现 EXP001 私有实验服务候选。Phase D C-Lite 保持原名；Serving 复用 Step03/05/06/07，单 ASGI 进程、每设备完整 FP32 模型副本、每 Worker 专用执行线程、一个有界 FIFO 等待队列。没有 DDP、vLLM、TP、跨请求动态批处理或持久服务器会话。

## 1. 安装：独立环境，不污染训练环境

从最新维护源码的项目根目录运行（不是历史训练源码归档）。先完成夸克异地备份与历史训练源码身份核验；本次 Step05/07 扩展改变 C08 源码摘要，不重写旧 plan、不重新 prepare/check、不重训。MacBook 本地可先安装与测试。

```bash
cd /Users/xiaofei/01-LLM/project/LLM_From_Scratch_to_Chat
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/llm-serving"
uv sync --locked --group dev --no-install-project
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" -r Serving/requirements.txt
uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
"$PY" -m Workflows.Phase_F_Deployment.workflow01_verify_serving
```

`requirements.txt` 是本次交付环境已装的 Serving 直接/传递依赖精确版本清单（Windows 条件项除外）；并非重新求解的跨平台带哈希 uv.lock。训练 `pyproject.toml` 与 `uv.lock` 原样保留，基础依赖由原 lock 安装，Serving pins 通过 `uv pip install` 在独立环境安装；不要在这个环境再 `uv sync`，否则可能移除 Serving 依赖。新平台安装及兼容性需用户实测；不能安装时保存解析错误，不要修改冻结训练环境。Serving 从源码根目录执行，未配置 wheel 发布。可选浏览器测试依赖 Playwright，不纳入必需运行环境。

验收 Workflow 覆盖 Phase A Step03/05、C/D、F；正常生成报告和 JUnit。交付侧 25 项新增 F 测试通过，联合回归 124 pass / 15 skip；真实 tiktoken 相关 15 项在交付环境无法执行，MacBook 预期收集 139 项，以实际输出为准。只运行 F 专项：`"$PY" -m pytest Test/test_phase_F -q`。若想在现有训练环境只回归 C/D，仍可使用原来的 `uv run --no-sync python -m pytest Test/test_phase_C Test/test_phase_D -q`；无需安装 Serving 包。

## 2. 云端真实模型接口 Smoke

必须先完成异地备份、历史源码冻结和当前维护源码同步；云端另建 Serving 环境（与训练隔离）：

```bash
cd /root/LLM_From_Scratch_to_Chat
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT=/root/rivermind-data/venvs/llm_serving
uv sync --locked --group dev --no-install-project
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" -r Serving/requirements.txt
uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
BASE=/root/rivermind-data
CKPT="$BASE/experiments/exp001_minimind_104m/EXP001_SFT_formal_001/checkpoints/checkpoint_step_18262.pt"
TOKENIZER="$BASE/b08_exp001/results/run_tokenizer.json"
CUDA_VISIBLE_DEVICES=0 "$PY" -m Workflows.Phase_F_Deployment.workflow01_verify_serving \
  --checkpoint "$CKPT" --tokenizer "$TOKENIZER" --devices cuda:0 \
  --output-root "$BASE/sft_verification/Phase_F_Deployment"
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m Workflows.Phase_F_Deployment.workflow01_verify_serving \
  --checkpoint "$CKPT" --tokenizer "$TOKENIZER" --devices cuda:0,cuda:1 \
  --output-root "$BASE/sft_verification/Phase_F_Deployment"
```

先单卡通过再双卡；Workflow 不会自动宣布质量或生产部署通过。正式 smoke 绑定现有 C09/D06 protocol SHA256、step18262、context512、SFT template。每个 worker 读回原 checkpoint/tokenizer，检查 dtype/设备和预热；模型加载仍使用现有 loader，完整 checkpoint 在 CPU 反序列化，不将优化器移动到 GPU。实际 GPU kernel 并行、跨卡输出容差、显存稳定、重启与正式用户质量审核均需实测。Workflow 是 ASGI 进程内 smoke，不等于外部 HTTP 访问验收。

## 3. 启动私有服务

EXP001 依照 C09/D06 与 E06 的操作者放行记录执行。

默认只接受显式 loopback IP；不要在公网直接开放。建议设置 Bearer key（交互输入不回显，不写入文件）。使用单 Uvicorn worker，不使用 `--workers 2` 复制服务。双卡仅更改 `CUDA_VISIBLE_DEVICES` 和 `--devices`。

```bash
read -rsp 'Serving API key: ' LLM_SERVING_API_KEY; echo
export LLM_SERVING_API_KEY
CUDA_VISIBLE_DEVICES=0 "$PY" -m Workflows.Phase_F_Deployment.workflow02_launch_server \
  --checkpoint "$CKPT" --tokenizer "$TOKENIZER" --devices cuda:0 --port 8000
```

停止后可使用 `CUDA_VISIBLE_DEVICES=0,1` 和 `--devices cuda:0,cuda:1` 启动双 Worker。另一个终端 `curl -fsS http://127.0.0.1:8000/readyz`，应看到 ready=true。通过现有云端 SSH 连接建立本地端口转发，例如将原 SSH 命令加上 `-N -L 8000:127.0.0.1:8000`（使用实际主机、端口、认证）；Mac 浏览器打开 `http://127.0.0.1:8000/`，输入服务端设置的 API key。不要将 Cookie/API key 写入笔记、Git 或备份；不用时在 shell `unset LLM_SERVING_API_KEY`。

支持 `/healthz`、`/readyz`、`/v1/models`、`/v1/chat/completions` 及同源静态 UI。健康检查不披露密钥或资产绝对路径。API 请求只接受 JSON，严格字段与角色检查；默认最大 64 新 token，硬上限128，context512，完整轮次裁剪，输入正文限制65536 bytes、消息数128、等待容量4、排队30s、从入队至响应的总预算120s（不含收 body；body 另设超时），输出缓冲16事件、停滞15s。时间限制为协作取消，不能抢占 GPU kernel。认证仅在配置 key 时启用，建议总是启用。未认证401、无效400、未知模型404、过大413、非 JSON 415、满队列429、服务失败503、超时504/408，断连/取消内部499。生成开始后错误走 SSE error/断开，不能伪装成功。

示例 JSON（`stream:false` 返回完整文本，`stream:true` 返回 SSE）：

```json
{"model":"exp001-sft-104m","messages":[{"role":"user","content":"你好"}],"temperature":0,"max_tokens":64,"seed":42,"stream":true,"stream_options":{"include_usage":true}}
```

`temperature=0` 映射 greedy；省略 seed/显式 null 随机；top_k 可选。只支持 n=1，不支持 top_p、tools、任意 stop strings、logprobs、multimodal 等；未知字段拒绝。`prompt_tokens` 为实际模板渲染/裁剪后的 token 数，`completion_tokens` 为真实采样数（**包含 assistant_end 若采样到**），不可见停止 token 不出现在文本。`finish_reason` 为真实 stop/length；取消不发布正常 finish。SSE 先 role、后 content、finish、可选 usage 空 choices chunk、最后 `[DONE]`；usage chunk 附非标准扩展 `serving_metrics`（设备、排队/生成时间、裁剪、峰值 allocated 显存等）。计时包含缓冲等待，不等同纯模型 decode。无持久请求日志、没有完整 OpenAI SDK/OpenWebUI/Dify 兼容性承诺。

### EXP002

2026-12-02 决定取消 EXP002 的部署质量门槛。部署放行依据目标环境的技术验收。[五模型评估归档](../Verification_Evidence/EXP002/English_Candidate_V001/Cloud_Sync/EXP002_Mac_Sync_20261202T101108_531122Z/payload/archives/EXP002_formal_sft640_dual_gpu_evaluation_20261202T054137_y42celf3_dual_gpu_v2.tar.gz)中的质量结论 `FAIL` 继续作为实验记录。

English SFT 640 的直接父权重是 Mid-training 685。当前 [registry 校验](../Evaluation/model_registry.py)要求 SFT 的直接父权重为 Base。技术验收需先支持并核验 Base → Mid → SFT 的权重身份，再在目标 GPU 上验证加载、`/readyz`、JSON/SSE 请求和重启恢复。

## 4. HTTP 性能评估

正式 F04 性能测试不与训练/备份并行；E05 仍单卡引擎直接测试。服务已 ready、无其他请求时，在另一终端运行以下命令（设置同一环境变量 key，不在命令行写 key）。

```bash
"$PY" -m Workflows.Phase_F_Deployment.workflow03_benchmark_serving \
  --workers 1 --concurrency 1 2 4 --requests 16 --max-tokens 64 \
  --output /tmp/exp001_serving_n1.json
```

双卡重新启动后改 `--workers 2 --output /tmp/exp001_serving_n2.json`；负载固定，预热，按并发度分批封闭循环，输出所有请求状态、成功率可由 success/requests 算出、实际采样 tokens/s、requests/s、TTFT（首个非空可见内容，空答无 TTFT）、排队/时延 P50/P95、每卡峰值 allocated bytes。无预设2倍加速；保存原始证据，再按协议分析。此工具是候选测量入口，不自动宣布性能 PASS，不宣称已完成 E05。

## 5. UI 验收

通过真正浏览器验证中文/英文、HTML 作为文本显示、用户 A/B 历史独立、Reset 保留 system、停止后不提交半截回答、错误重试、拒绝超长当前输入。`Test/test_phase_F/browser_smoke.py` 提供可选 Playwright + 本地 Uvicorn 的 FakeWorker 测试（绝不作为真实模型质量或 GPU 性能证据）。需在另一个开发环境自行安装 Playwright 和 Chromium 后，从项目根目录执行 `python -m Test.test_phase_F.browser_smoke --chromium /path/to/chromium`；可省略路径使用 Playwright 安装的 Chromium。交付容器浏览器访问 loopback 被管理员策略阻止，实际 UI 验收仍待 MacBook；JS 语法通过，实际 HTTP socket、断连回收、benchmark 功能已用 FakeWorker 测试通过。

## 6. 局限与恢复

服务是受控实验而非生产 SLA；无自动 worker 重启/请求重放、无 TLS/反代内置、无跨请求 KV Cache、无 TP/continuous batching。致命 Worker 失败使整个池 not-ready，新请求拒绝；现有请求可清理退出。队列/任务只保留在内存。退出先取消等待/运行任务，30秒 Worker 清理超时则需进程管理器结束进程；不会声称尚运行的 GPU 已释放。完整浏览器功能、正式单/双卡长时间稳定性、跨设备容差、F04 性能与真实部署放行待核验。保持历史训练源码和正式资产不变。
