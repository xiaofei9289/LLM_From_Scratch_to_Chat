# Phase F — Deployment（C-Lite+ Serving 部署架构）

## 当前权威状态（2026-11-28 · EXP001 v3 技术验收完成）

> 本节优先于下方全部历史状态、旧待办及候选验收门槛；历史内容原样保留。技术验收已完成，归档结项尚待独立备份及冻结核对。不得将本次 PASS 理解为模型质量达标、生产就绪或其他实验的训练授权。

- 正式验收源码：`0e099e4e1d26c76e081a9756b09f773dc997fbb9`，源码发布 ZIP SHA256 `ed7a6ebadf8e12d48164b0f186070569c7394f1ba083cbe08bce36a444c3528b`。后续纯文档提交不替代此正式运行身份。
- 原始验收包：`EXP001_Final_Acceptance_v3_20261128T091956_145633Z.tar.gz`，SHA256 `f32fdd42078a9bf8549fa76dd84e6230cbc3c63167bbab85dacd8186d6fbae28`；MacBook 下载校验 PASS，内部75/75文件校验、29/29阶段 PASS、12/12条件完整。完成时间 2026-11-28 09:48:09 UTC（UTC+8 17:48:09）。
- `EXP001_E_F_TECHNICAL_COMPLETE`；Phase E `E_AUTOMATED_EVALUATION_COMPLETE`；Phase F `F_GPU_SMOKE_AND_HTTP_MEASURED_ALL_REQUESTS_SUCCESS`。未重新训练，临时服务已停止。
- C08 历史训练源码身份 `UNRECOVERED`，仅 EXP001 已记录有限评估例外，不修改历史身份，不继承到 EXP002/003。E07 需要另一组正式实验；真实模型浏览器 DOM、生产长稳及 GPU kernel 同时性未验收。

真实单/双卡 smoke 各140项通过；HTTP/SSE 96/96请求成功，1/2/4并发各16请求/配置。并发4 aggregate tokens/s 单卡60.32、双卡71.31；TTFT P95 2379.39/737.70 ms。仅受控 loopback 服务验收，不是生产 SLA，不宣称真实模型浏览器 DOM 已验。

---

## 历史记录（以下保留原文，不作为当前执行清单）


> **最新通用化候选（130013）**：D-Lite-V Universal，全自动评分；100/120题库及规则不变，共享协议+三个独立 profile/registry，C09/D06 可用 `--registry`，Phase E 新增 E07 跨实验报告；Serving 支持 registry 和动态模型发现。此次177项回归160通过/17依赖跳过，JS/真实HTTP FakeWorker PASS，新版浏览器因容器访问策略待Mac复验，真实参考权重/GPU未验。下方通用化前的实现与数值仅作历史，详见 [最新通用化契约](../Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md) 与 [待验收清单](../Pending_Verification.md)。

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

## 最新本地技术验收（2026-11-28）

- C-Lite+ 源码已合并，恢复 C09/D06 后用户 MacBook 执行 `workflow01_verify_serving`：139 passed, 1 warning in 22.74s；0 failure/error/skip。报告 `F_CPU_PASS_GPU_PENDING`，`formal_smoke=null`。替代交付侧124/15 skip作为最新本地结果。
- Python3.12.13；Torch2.15.0、tiktoken0.14.0、FastAPI0.128.2、Uvicorn0.48.0、Pydantic2.13.5、HTTPX0.28.1、pytest9.2.0；`uv pip check` 38 packages compatible（安装浏览器工具之前）。独立 Serving 安装调整 certifi 2026.5.20、idna3.17；不改原训练锁。
- Playwright1.65.2、greenlet3.5.6；Chromium v1255 / Chrome for Testing159.0.8154.6（mac-arm64）；实际浏览器 FakeWorker 多轮、Unicode、escaped HTML、abort/retry、reset、separate sessions 全部通过。`HTTP_BENCHMARK_FAKE_WORKER_FUNCTIONAL_PASS (no performance claim)`。
- 建议汇总状态 `F_CPU_AND_BROWSER_PASS_GPU_PENDING`；非原 Workflow 输出。F03本地浏览器通过，不等于真实模型 Web 部署通过。真实 CUDA 单/双卡、正式权重 API/质量、负载、长期稳定性、第三方兼容均待验。无 GPU 性能数字。
- 原始证据路径 `Verification_Evidence/Phase_F_Deployment/20261128T043911_912976Z/`：`report.json`、`serving_freeze.txt`、`browser_smoke.log` 已由操作者报告；`serving_browser_freeze.txt` 及安装浏览器后 pip check 尚待补充。不得覆盖原报告。独立摘录见 `Verification_Evidence/Phase_F_Local_Acceptance_20261128/operator_reported_acceptance.md`。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> **2026-11-28 实施候选更新：** 当前 F01–F04 代码候选已交付；下方设计约束为架构依据。真实 GPU 与浏览器、性能仍待验收。 [实现与验收](F01_F04_implementation_and_verification.md)。


> **2026-11-28 架构决策：C-Lite+ 已选定。** 替代之前 F00 的 C-Lite 单卡固定方案；Phase D 的 C-Lite Chat Pipeline 保持原名与实现。此段为历史设计决策，实际代码候选见文首；不是正式 GPU 验收或部署放行。基于 111133 + 用户确认已合并的 `EXP001_C09_D06_Phase_E_F_All_In_One_111133.zip`，不改 Step00–07、联合评估协议、依赖锁或历史训练资产。

## 1. 架构选择与边界

保持自研 GPT、Tokenizer、Inference Engine、ChatEngine；使用 FastAPI + Pydantic + Uvicorn，UI 与第三方客户端通过同一 API。借鉴 Nanochat 的每卡完整模型副本与 WorkerPool，借鉴 MiniMind2 的 OpenAI 风格接口，借鉴 CS336 后训练场景的推理服务职责分离，而非引入 vLLM 替代自研生成循环。

参考版本（与此前比较一致）：

- [Nanochat `scripts/chat_web.py`，d6d86cb](https://github.com/karpathy/nanochat/blob/d6d86cb/scripts/chat_web.py)：模型副本、asyncio.Queue 分配空闲 worker、FastAPI 生命周期、SSE。该版本不是完整 OpenAI API；不照搬事件循环内同步 GPU 生成、无限等待或原始对话日志。
- [MiniMind2 `scripts/serve_openai_api.py`，7da201a](https://github.com/jingyaogong/minimind/blob/7da201a944a90ed49daef8a0265c959288dff83a/scripts/serve_openai_api.py)：JSON/SSE 与 `/v1/chat/completions`；[独立 Streamlit demo](https://github.com/jingyaogong/minimind/blob/7da201a944a90ed49daef8a0265c959288dff83a/scripts/web_demo.py) 直接加载模型。本项目只保留一个服务入口，不复制字符级截断、独立 UI 模型加载或未验证的结束原因。
- CS336 Spring 2025 Assignment 5：训练/评估/rollout 与推理职责分离，vLLM 是实验工具；本次不重新验证用户个人仓库，也不宣称其具备终端用户部署功能。

```mermaid
flowchart TD
 U[Web UI / API Client] --> A[FastAPI + Pydantic]
 A --> V[鉴权 / 请求上限 / 语义校验]
 V --> Q[有界 FIFO 等待队列]
 Q --> P[GPU WorkerPool]
 P --> W0[Worker 0 / GPU 0]
 P --> W1[Worker 1 / GPU 1 可选]
 W0 --> C0[ChatEngine + 完整 GPT 副本]
 W1 --> C1[ChatEngine + 完整 GPT 副本]
 C0 --> R[JSON / SSE 统一响应]
 C1 --> R
 R --> U
```

每个 worker 内部复用 Step06 训练一致模板、Step07 Context、Step05 Prefill/Decode/Sampling/KV Cache、Step03 GPT。独立请求的 RNG、KV Cache、生成状态不能共享。单卡是 N=1 的特例；双卡是两个独立模型副本处理不同请求的 Data Parallel Inference，不是训练 DDP，不使用梯度同步、NCCL、TP 或 PP，也不意味着单请求延迟降低。首版每 worker 同时只运行一个生成请求，不实现不同 prompt 的 Continuous Batching/PagedAttention。

## 2. 模块边界与目标目录

| 文件 | 职责 |
|---|---|
| `Serving/config.py` | 不可变运行配置：资产身份、设备列表、精度、请求上限、超时、安全配置 |
| `Serving/worker.py` | 每个设备一个模型实例、独立执行线程、真实 token 元数据、取消和预热 |
| `Serving/worker_pool.py` | 有界 FIFO、空闲 worker 选择、排队取消/超时、执行许可回收、故障状态 |
| `Serving/service.py` | 服务生命周期、请求预检/配置映射、统一 JSON/流式生成结果、指标 |
| `Serving/schemas.py` | Pydantic 请求与响应模型、严格字段及错误类型 |
| `Serving/api.py` | FastAPI app factory/lifespan、路由、鉴权、SSE、健康检查 |
| `Serving/static/{index.html,app.js,style.css}` | 无模型副本的 Web UI、浏览器独立消息历史 |
| `Serving/README.md` | 安装、启动、访问、接口支持、故障处理 |
| `Serving/__init__.py` | 包入口，导入时不加载模型或解析 CLI |

后续独立 Serving 环境及锁文件、`Test/test_phase_F/`、`Workflows/Phase_F_Deployment/` 随实际实现建立；不创建 Python 空壳。若需安装包包含 Serving 和静态文件，在独立 Serving 构建配置中解决，或明确从项目根目录运行；不隐式修改正式训练 pyproject/uv.lock。现有 `ChatEngine.chat()` / `stream()` 接口与 C09/D06 兼容性必须保持。

## 3. F01–F04 路线与门槛

| 阶段 | 实施产出 | 验收门槛 |
|---|---|---|
| F01 Inference Service | config、worker、worker_pool、service，真实元数据与取消接口 | CPU fake/Tiny Model；真实单卡→双卡；N=1/2 共用实现；模型身份、预热、有界队列、故障及取消回收 |
| F02 API Server | schemas、api，OpenAI 风格子集 | 非流式/流式一致、真实 usage/finish、请求校验、鉴权、队列满及断连、健康检查 |
| F03 Web Chat UI | 单一 API 的静态 UI | 单轮多轮、历史隔离、停止、Reset、SSE UTF-8、错误恢复、HTML 注入防护 |
| F04 Deployment | 独立锁定依赖、启动说明、证据 Workflow | 正式权重、私有访问、单/双卡端到端、并发/故障/资源测试、重启及独立证据 |

先在 MacBook CPU 完成功能验证；云端单卡正式 smoke 后再使用双卡，不为部署重复训练。F01 技术开发可在本地推进；正式服务放行需要 C09/D06 联合验收及 Phase E 操作者质量结论，性能预算根据 E05 实测确定。详细执行契约见 [F01–F04](F01_F04_implementation_contract.md)。

## 4. API 契约（已实现候选，OpenAI-style subset，不宣称完整兼容）

| 方法/路径 | 职责 |
|---|---|
| GET `/healthz` | 进程存活；不暴露路径、密钥或内部异常 |
| GET `/readyz` | 模型已加载、资产验证及预热完成；未就绪返回503 |
| GET `/v1/models` | 返回发布的单一 model ID `exp001-sft-104m` |
| POST `/v1/chat/completions` | messages + 采样参数，支持 stream=false/true |

请求示例：

```json
{"model":"exp001-sft-104m","messages":[{"role":"system","content":"请简短回答。"},{"role":"user","content":"你好"}],"max_tokens":64,"temperature":0.8,"top_k":20,"seed":42,"stream":true}
```

- `messages` 遵守现有可选 system + user/assistant 交替，末尾必须 user；服务不持久保存对话，UI/客户端每次提交自己的完整历史。禁止 system 注入内部密钥；模型 system 实现是合并进 user，并非安全隔离。
- `max_tokens` 映射 `max_new_tokens`，默认64、硬上限由512 context与部署配置共同限制；token 预算预检，按完整轮次裁剪，保留 system/current user。另设 HTTP body、消息数、字符数上限，避免巨大请求在 tokenizer 前消耗过多 CPU。
- 现有 `greedy` 参数与 temperature>0 约束：对 API 的 temperature=0 映射 greedy=True，内部仍用合法正温度；其余 temperature>0 采样。top_k 为自定义扩展，seed 可选；明确暂不支持 top_p、tools、function calling、logprobs、n>1、multimodal、任意 stop strings。未知参数拒绝或按明确约定处理，不能静默声称支持。
- 非流式：`id/object/created/model/choices[].message`；流式：SSE `data: {...}\n\n`，首 chunk role，后续 delta.content，终止 chunk 及 `data: [DONE]`。旧 ChatEngine 文本接口保留；F01 候选新增 `prepare_chat/stream_prepared` 真实采样计数、EOS/length 元数据；usage 中包含采样停止 token，文本不包含。不能用重新编码的文本猜测精确使用量或将任意终止记为 stop。终止 chunk 必须含真实 finish_reason；错误或取消不得伪造正常终止。详见 [F01–F04 实施契约](F01_F04_implementation_contract.md)。
- 预检错误 HTTP400/422，模型不存在404，未认证401，队列满429，未就绪503；内部500不暴露敏感信息。流式响应 headers 已发后无法改状态码，发送明确错误事件/中断，不伪造正常 finish。

## 5. 并发、取消与会话

单 ASGI 进程、一个 Uvicorn worker、N 个推理 worker。每个 GPU 对应一个固定执行线程及完整模型副本；CPU smoke 使用一个 worker。GPU 运算、同步迭代器、生成器关闭都在 worker 线程内执行，event loop 不执行阻塞模型计算。一个有界 FIFO 管理等待请求（默认建议 4 个等待位）；空闲 worker 集合管理执行槽位，不建立第二个无界任务队列。执行中最多 N 个请求。队列满立即 429；排队超时、断开或取消移除/跳过请求，不分配 GPU。分配和取消竞争由调度器统一处理。已分配请求的取消只发出信号，worker 完成当前 kernel、在 token 边界检查并关闭生成器后，才能归还执行许可。慢客户端使用有界输出缓冲及写入超时；断连后解除阻塞、清理生成器，禁止无限积累。每请求持有唯一执行槽，最终只释放一次。

WorkerPool 不因一个 worker 失败而在后台盲目重试用户请求。普通请求异常清理后可复用健康 worker；致命 CUDA/模型异常隔离失败 worker，拒绝新请求并使 readiness 降级（首版要求所有配置 worker 就绪）；由操作员重启。服务关闭停止新请求、取消等待任务并协作退出活动生成，超时交由进程管理器终止，不伪造 GPU 已释放。

UI 或客户端携带自身完整 messages；服务无持久会话状态。只有成功终止的完整回答才提交 assistant 历史；空答、断连、取消、错误保留用户输入供重试。Reset 保留可选 system。UI 使用 textContent，SSE 按事件分帧解析，默认不记录 prompt/response。System 是合并进 user 的模型行为约定，不是安全边界。

## 6. 环境、发布身份与访问

独立 Serving 环境锁定 FastAPI/Uvicorn/Pydantic 与 PyTorch/CUDA，F01 实施时实际核验依赖版本；不改训练环境。所有 worker 启动读取同一只读权重、Tokenizer、模板，并核对 SHA256、step、model config、实际 device 与 dtype。EXP001 当前目标为 step18262，context512，先 FP32 且 TF32 关闭；见 C08 与 C09/D06 已锁定的身份，不为 F00 创建新的模型发布凭证。配置允许 `cpu`（开发 smoke）、单卡 `cuda:0`、多卡 `cuda:0,cuda:1`；启动前校验可见逻辑设备索引、不可重复，不能静默回退 CPU。`CUDA_VISIBLE_DEVICES` 映射后使用逻辑编号。部署不加载优化器到 GPU、不启动训练进程；现有 loader 会在 CPU 反序列化完整 checkpoint，启动内存开销需实测。

默认仅 `127.0.0.1`，SSH tunnel 或平台私有入口。公网接入不是本期目标；必须有 TLS、认证、限流、CORS 白名单、秘密管理才能扩展。访问 token 不写 Git/日志/备份。HTTP body 在解析前设限；候选通过 usage 扩展返回运行时设备/排队/生成时间、裁剪、峰值 allocated 显存；benchmark 记录端到端 TTFT。默认不记录原始对话，尚无持久化请求日志。独立启动一个 Uvicorn 进程，不用 `--workers N` 代替 WorkerPool。

## 7. 验收与性能边界

| 检查 | 通过标准 |
|---|---|
| 资产/启动 | 所有 worker 同一 SHA/step/template；坏资产、重复 GPU 或不可用设备拒绝启动 |
| API 合约 | 正确/非法 messages、token 预算、采样、model、auth、未知参数；状态码明确 |
| 流式 | 固定 greedy JSON/拼接 SSE 一致，真实 EOS/length、UTF-8、实际 token usage |
| 队列 | N=1/2、FIFO、满队列429、排队超时/取消；同 worker 无重叠、不同 worker 可重叠 |
| 异常/取消 | 预检/生成异常、断连、慢消费者、服务关闭，不泄漏 worker 或线程；取消后下一请求成功 |
| 多用户 | 独立历史、KV Cache/RNG，无串话；单/双卡相同确定性协议在预先定义容差内 |
| 性能 | 单卡 E05 基线与 Serving 单/双卡另报；固定负载记录请求/s、tokens/s、P50/P95 TTFT/时延、队列等待、峰值显存与完成率 |
| Web/恢复 | 多轮、停止、Reset、错误、注入防护；重启后身份重验与 ready |

E05 是单模型引擎级可比测试，不以双卡 aggregate throughput 替代原 E05；F04 的 HTTP/排队/多 worker 性能另建协议，避免备份/训练并行时做正式计时。部署放行仅为受控实验服务，不等同生产级 SLA 或专业医疗能力。vLLM、量化、跨请求 KV Cache、动态 batching、TP/PP、持久会话、Redis/K8s 等均非本期任务。
