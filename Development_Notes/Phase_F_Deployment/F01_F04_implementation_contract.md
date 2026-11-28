# F01–F04 — C-Lite+ 实施契约与验收设计

> **最新通用化候选（130013）**：D-Lite-V Universal，全自动评分；100/120题库及规则不变，共享协议+三个独立 profile/registry，C09/D06 可用 `--registry`，Phase E 新增 E07 跨实验报告；Serving 支持 registry 和动态模型发现。此次177项回归160通过/17依赖跳过，JS/真实HTTP FakeWorker PASS，新版浏览器因容器访问策略待Mac复验，真实参考权重/GPU未验。下方通用化前的实现与数值仅作历史，详见 [最新通用化契约](../Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md) 与 [待验收清单](../Pending_Verification.md)。

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

## 最新本地技术验收（2026-11-28）

- C-Lite+ 源码已合并，恢复 C09/D06 后用户 MacBook 执行 `workflow01_verify_serving`：139 passed, 1 warning in 22.74s；0 failure/error/skip。报告 `F_CPU_PASS_GPU_PENDING`，`formal_smoke=null`。替代交付侧124/15 skip作为最新本地结果。
- Python3.12.13；Torch2.15.0、tiktoken0.14.0、FastAPI0.128.2、Uvicorn0.48.0、Pydantic2.13.5、HTTPX0.28.1、pytest9.2.0；`uv pip check` 38 packages compatible（安装浏览器工具之前）。独立 Serving 安装调整 certifi 2026.5.20、idna3.17；不改原训练锁。
- Playwright1.65.2、greenlet3.5.6；Chromium v1255 / Chrome for Testing159.0.8154.6（mac-arm64）；实际浏览器 FakeWorker 多轮、Unicode、escaped HTML、abort/retry、reset、separate sessions 全部通过。`HTTP_BENCHMARK_FAKE_WORKER_FUNCTIONAL_PASS (no performance claim)`。
- 建议汇总状态 `F_CPU_AND_BROWSER_PASS_GPU_PENDING`；非原 Workflow 输出。F03本地浏览器通过，不等于真实模型 Web 部署通过。真实 CUDA 单/双卡、正式权重 API/质量、负载、长期稳定性、第三方兼容均待验。无 GPU 性能数字。
- 原始证据路径 `Verification_Evidence/Phase_F_Deployment/20261128T043911_912976Z/`：`report.json`、`serving_freeze.txt`、`browser_smoke.log` 已由操作者报告；`serving_browser_freeze.txt` 及安装浏览器后 pip check 尚待补充。不得覆盖原报告。独立摘录见 `Verification_Evidence/Phase_F_Local_Acceptance_20261128/operator_reported_acceptance.md`。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> **2026-11-28 实施候选更新：** 本契约已对应实际代码候选；具体签名、依赖及实测边界以实现记录和 Serving README 为准。 [实现与验收](F01_F04_implementation_and_verification.md)。


> 2026-11-28。依据已选定的 [F00](F00_overview.md)，本文件是实施约束，不代表模块已实现或测试已通过。保持 Phase D 的 C-Lite 接口与 C09/D06 固定协议不变。先完成现有联合验收；可以在 MacBook 设计/开发候选，云端正式部署须有 C09/D06 与 Phase E 放行证据。

## F01.1 — 生成接口最小扩展

现有 `Step07_chat/chat01_engine.py` 的 `ChatEngine.chat()` 返回字符串，`stream()` 返回文本片段；`_prepare()` 渲染现有模板、使用 `prepare_chat_context()` 处理预算，返回 token IDs 与生成选项。`Step05_inference_pipeline/inference03_generator.py` 的 `stream_batch_token_ids()` 在 EOS 时结束该行，不把 EOS 对外输出；`stream_token_ids()` 复用 B=1 路径。服务不应复制这些生成循环，也不应重新编码回答字符串来计算真实 token 用量。

拟新增公共的准备请求/生成元数据接口（具体签名在 F01 冻结）：

| 结构 | 建议字段/语义 |
|---|---|
| PreparedChat | prompt IDs、实际 prompt token count、裁剪的完整轮次数、max_new_tokens、已验证采样选项；只读请求级状态 |
| GenerationDelta | UTF-8 安全文本增量；不保证每一 token 都产生可见字符 |
| GenerationResult | 原始输出 token 数、采样的停止 token 是否存在、finish_reason (`stop` / `length`)、prompt token 数、完整文本 |
| Cancellation | thread-safe Event；在进入 prefill 之前及每次 decode/采样迭代的边界检查；取消不返回正常完成结果 |

旧 `chat/stream` 返回类型、签名、采样与 seed 行为保持兼容；新接口与旧接口复用同一底层循环与 UTF-8 decoder，不出现第二套算法。最小改动可考虑给生成循环增加可选观察/取消参数并在 EOS 分支明确记录，默认行为不变；最终以回归测试证明。输入计数是实际渲染并裁剪后的 prompt IDs（含实际模板控制 token）；输出计数在协议中明确包含采样停止 token 或单列其计数（F01 冻结，文档注明）；不将未生成 token 或预留预算计入。只有正常迭代完成后才发布真实终止信息。`temperature=0` 转为 greedy，非零温度仍遵守现有 ChatEngine 正值检查；不增加 top_p 或任意 stop strings。取消后不刷新/发送残余不完整 UTF-8 片段。空回答可能是 EOS 首次出现，技术终止真实但不能作为质量通过；UI 不提交空 turn。

F01 如果修改 Step05/07 文件，历史训练源码摘要会改变。必须先保留/校验 C08 冻结训练源码、旧 plan 和旧 checkpoint；新候选使用新维护快照身份，不重写历史摘要，不重跑旧 formal_001 prepare/check。C09/D06 和 Phase C/D 回归是新候选准入条件；既有证据不自动证明新版本通过。

## F01.2 — Worker 与 WorkerPool

推荐采用 Python 标准库线程与 asyncio，避免 CUDA fork、Ray、分布式通信；不在 import 时初始化 GPU。每 worker 一个固定 device、一份完整模型、一个专用单线程执行器或线程；模型初始化/预热/生成/生成器关闭均在该执行上下文。由服务拥有 worker 生命周期，调度器只管理空闲/忙碌状态及唯一请求所有权，不把 GPU 对象传给 UI。使用 CUDA 时在 worker 显式设置设备；不同线程不能依赖主线程的 autocast/inference_mode 状态，进入实际执行线程时正确设置推理上下文。

```mermaid
stateDiagram-v2
 [*] --> STARTING
 STARTING --> IDLE: identity + warmup PASS
 STARTING --> FAILED: initialization failed
 IDLE --> BUSY: dispatch one request
 BUSY --> IDLE: generator closed / clean exit
 BUSY --> FAILED: fatal device error
 IDLE --> STOPPED: service shutdown
 BUSY --> STOPPED: cancel and drain
 FAILED --> STOPPED: shutdown
```

请求状态（由同一个 event loop 内的调度器串行转换）：

```text
NEW -> QUEUED -> ASSIGNED -> RUNNING -> DONE / REQUEST_ERROR
           |          |          |
           +--------> CANCEL_REQUESTED -> CANCELLED (only after actual cleanup)
```

- 立即可用的 worker 可直接分配；否则进入有界等待队列，默认4（不计 N 个执行中请求）。队列满直接拒绝；FIFO 只承诺等待请求的分配顺序，不承诺完成顺序。排队 deadline 用 monotonic clock；超时任务不会启动。取消的等待任务必须及时移除或安全回收等待位，不允许通过保留 tombstone 变相永久占用容量。
- 每 worker 同时仅一个请求；`ASSIGNED` 必须有唯一所有者，若在分配瞬间取消，则仍由该 worker/调度器执行清理并只释放一次；避免 Future 已取消时再次 set_result。不能仅在 API handler 的 finally 无条件归还 worker，因为 GPU 可能仍在运行。
- 预检：HTTP body/message count/字段先在 API 层验证；需要真实 tokenizer 的模板/context 预算检查在已分配 worker 内执行并复用准备结果，避免额外 tokenizer 并发或重复编码。预检错误在发送 SSE 响应头前返回 HTTP400/422，并回收 worker；等待阶段可取消。
- Worker 与 ASGI event loop 之间使用有界结果缓冲和线程安全通知。建议初始 16 个增量事件容量（非最终性能参数）；写入需有超时/取消检查，消费者消失时不堵死 producer。同步 `next()` 与 `close()` 不在不同线程同时调用。终止/错误另用明确状态，不能因缓冲满丢掉结束信号。
- 取消：排队取消立即结束；运行中设置 Event，完成当前不可中断的 GPU kernel 后停止下一步、在同一线程关闭生成器；实际退出并清理资源后归还许可。慢客户端同样处理。普通异常不致命时释放健康 worker；致命 device error 将 worker 标记 FAILED，停止新请求并降级 ready，不自动重放用户输入。
- shutdown：停止接收请求，取消等待与运行任务，等待 worker 清理（建议上限 30 秒，F01 实测调整），由进程管理器处理超过截止仍未退出的进程；不强行在另一线程关闭生成器或报告已回收。单 GPU/双 GPU 共用同一逻辑，不分别写 scheduler。

建议运行参数（候选，F01 用实测冻结）：

| 参数 | 初始值/约束 |
|---|---|
| devices | `cpu`（仅开发）；`cuda:0`（单卡）；`cuda:0,cuda:1`（双卡） |
| model_id | `exp001-sft-104m` |
| context_length | 从 checkpoint 验证 512，不覆盖模型 config |
| max_new_tokens | 默认64；硬上限建议128（实际预算始终必须小于 context） |
| max_waiting | 4 |
| queue_timeout_seconds | 30 |
| max_request_seconds | 120（排队与生成/传输总预算由实现明确计时，GPU kernel 取消非实时） |
| stream_buffer_events | 16 |
| output_stall_timeout_seconds | 15 |
| host | 127.0.0.1 |
| uvicorn_workers | 1 |
| precision | FP32，TF32 disabled 初始基线 |

这些是部署运行配置，不修改 SFT 配置或 C09 的固定生成协议。先锁定实际依赖版本；服务环境不使用训练 `uv sync` 去安装新增依赖。不能将 `torch.cuda.device_count()` 全部自动选为生产 GPU，设备由显式配置决定。

## F02 — API 与服务边界

基于 F00 的 `/healthz`、`/readyz`、`/v1/models`、`/v1/chat/completions` 子集。`/readyz` 只有所有配置 worker 完成身份/预热且未进入 shutdown 才返回 ready；满负载不等于未就绪，容量不足用429。健康检查不得返回敏感路径/密钥。请求 ID、model ID、流式 chunk ID 在一条请求中一致；首 chunk role、后续 content、真实 finish_reason、`[DONE]`；错误/断开不伪造正常结束。`usage` 采用 F01 计数定义；如支持 `stream_options.include_usage` 必须实际验证，否则拒绝该字段而非静默忽略。鉴权使用环境/秘密管理，错误响应不泄漏模型内部、绝对路径或凭据；API 默认私有访问。对外兼容 OpenWebUI/Dify/SDK 需逐客户端实际 smoke，不把路由名等同于全协议兼容。

F02 依赖 F01 最小元数据与取消接口通过。SSE 与 JSON 共享同一服务路径（非流式收集同一事件流），不额外定义一套生成逻辑。ASGI event loop 不同步执行 prefill/decode；在提交 HTTP 头之前完成可预检错误。鉴权、body limit、队列限额、错误处理、超时必须在非流式与流式路径一致。

## F03 — Web UI

原生 HTML/CSS/JS，通过同源 API 调用，不使用 Streamlit 直接加载第二份模型。浏览器持有自己的消息列表；每轮传完整合法历史，服务按 token 预算裁剪；显示用户内容及模型内容使用 `textContent` 或明确验证的安全 Markdown 渲染。Fetch 流使用 UTF-8 TextDecoder 与 SSE framing 跨 chunk 处理；AbortController 用于停止，服务必须检测断连并协作取消。只在收到正常终止并形成非空回答后提交 turn；取消/错误时保留用户输入、可重试，禁止将失败的半截 assistant 作为未来历史。Reset 清理当前对话（可保留 system），每个浏览器会话状态互相隔离。

## F04 — 验收矩阵与证据

| ID | 层级 | 测试用例 / 证据 |
|---|---|---|
| F01-T01 | CPU | fake worker N=1/2；启动失败、设备冲突、FIFO、等待容量、无重叠与跨 worker 并行（用屏障/事件，不依赖不稳定 sleep） |
| F01-T02 | CPU | queue cancel/timeout、assignment race、active cancel、生成异常、关闭；检查 lease 只释放一次，后续请求可用 |
| F01-T03 | Tiny GPT | 实际模板、真实 UTF-8、多 token Unicode、EOS 首次/中途、length、usage、legacy chat/stream 一致；确认取消停在真实 token 边界 |
| F01-T04 | 回归 | Phase A 的模型/推理、Phase C、Phase D 含联合协议；未运行和 skip 不算通过 |
| F01-G01 | GPU 单卡 | 正式 checkpoint SHA/step/template、实际 device/precision、预热、固定 greedy 单流、连续请求显存/资源稳定 |
| F01-G02 | GPU 双卡 | 两副本身份一致、各设备实际分配、并行请求进入执行、独立 RNG/cache；同 worker 无重叠；记录跨设备可比容差 |
| F02-T01 | CPU/API | schema、auth、body limit、错误码、模型选择、队列满、stream/JSON一致、结束元数据、取消及慢消费者 |
| F03-T01 | UI | 中文/英文、多轮、Reset、Abort、SSE 分帧、XSS、会话隔离、错误重试 |
| F04-G01 | 云端 | 私有入口、真实模型 API/Web、单/双卡并发、断连与重启、资源上限、版本身份 |
| F04-P01 | 云端 | 固定请求负载 C=1/2/4（建议）、N=1/2、同一模型与协议；每档预热后重复，分别报告 queue/TTFT/总时延 P50/P95、实际输出 tokens/s、请求/s、成功/取消/拒绝率、每卡显存；不预设2倍加速 |

验收阶段状态拟用 `F01_CPU_PASS_GPU_PENDING`、`F01_SINGLE_GPU_PASS_DUAL_GPU_PENDING`、`F01_WORKERPOOL_TECHNICAL_PASS`、`F02_API_PASS`、`F03_WEB_PASS`、`F04_PRIVATE_DEPLOYMENT_PASS`；仅在对应实测充分时使用。正式部署前还需 E06 操作者结论，技术通过不等于质量放行。

计划证据结构（实现时创建）：

```text
Verification_Evidence/Phase_F_Deployment/<run_id>/
  environment.json
  model_identity.json
  serving_config.json   # 脱敏，不含 token
  pytest.log / pytest.xml
  single_gpu_report.json
  dual_gpu_report.json
  http_contract_report.json
  concurrency_results.csv
  performance_protocol.json
  report.json
  SHA256SUMS
```

F04 不能与夸克备份或训练并行进行正式性能测量。E05 继续用单卡直接引擎协议；F04 另外测 HTTP、调度、队列、N=1/N=2，报告两类指标不可混为一谈。避免不必要的性能框架、NCCL、Docker/Kubernetes、自研 HTTP 或通用任务调度器；用最小代码达成明确的 F01–F04 验收目标。
