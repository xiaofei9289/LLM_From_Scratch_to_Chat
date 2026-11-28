# F01–F04 C-Lite+ 代码候选实现与验收记录

> **最新通用化候选（130013）**：D-Lite-V Universal，全自动评分；100/120题库及规则不变，共享协议+三个独立 profile/registry，C09/D06 可用 `--registry`，Phase E 新增 E07 跨实验报告；Serving 支持 registry 和动态模型发现。此次177项回归160通过/17依赖跳过，JS/真实HTTP FakeWorker PASS，新版浏览器因容器访问策略待Mac复验，真实参考权重/GPU未验。下方通用化前的实现与数值仅作历史，详见 [最新通用化契约](../Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md) 与 [待验收清单](../Pending_Verification.md)。

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

## 最新本地技术验收（2026-11-28）

- C-Lite+ 源码已合并，恢复 C09/D06 后用户 MacBook 执行 `workflow01_verify_serving`：139 passed, 1 warning in 22.74s；0 failure/error/skip。报告 `F_CPU_PASS_GPU_PENDING`，`formal_smoke=null`。替代交付侧124/15 skip作为最新本地结果。
- Python3.12.13；Torch2.15.0、tiktoken0.14.0、FastAPI0.128.2、Uvicorn0.48.0、Pydantic2.13.5、HTTPX0.28.1、pytest9.2.0；`uv pip check` 38 packages compatible（安装浏览器工具之前）。独立 Serving 安装调整 certifi 2026.5.20、idna3.17；不改原训练锁。
- Playwright1.65.2、greenlet3.5.6；Chromium v1255 / Chrome for Testing159.0.8154.6（mac-arm64）；实际浏览器 FakeWorker 多轮、Unicode、escaped HTML、abort/retry、reset、separate sessions 全部通过。`HTTP_BENCHMARK_FAKE_WORKER_FUNCTIONAL_PASS (no performance claim)`。
- 建议汇总状态 `F_CPU_AND_BROWSER_PASS_GPU_PENDING`；非原 Workflow 输出。F03本地浏览器通过，不等于真实模型 Web 部署通过。真实 CUDA 单/双卡、正式权重 API/质量、负载、长期稳定性、第三方兼容均待验。无 GPU 性能数字。
- 原始证据路径 `Verification_Evidence/Phase_F_Deployment/20261128T043911_912976Z/`：`report.json`、`serving_freeze.txt`、`browser_smoke.log` 已由操作者报告；`serving_browser_freeze.txt` 及安装浏览器后 pip check 尚待补充。不得覆盖原报告。独立摘录见 `Verification_Evidence/Phase_F_Local_Acceptance_20261128/operator_reported_acceptance.md`。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

2026-11-28。输入基准：111133 完整维护快照 + 用户已确认合并 All-in-One C09/D06/E/F + C-Lite+ 设计更新。此次一次性交付部署代码及笔记（含前次设计文件），不是正式模型部署放行。无需重做旧 run 或重新训练。实现见 [Serving README](../../Serving/README.md)，设计契约见 [F01–F04](F01_F04_implementation_contract.md)。

## 1. 关键变更与逻辑

- Step05 `inference03_generator.py`：给唯一底层 token loop 增加可选 `cancel_check`、`on_sample(row, token)`。在 prefill/采样/decode 之间的边界检查协作取消，`GenerationCancelled` 表示非正常完成；旧默认行为和采样路径不变。
- Step07 `chat01_engine.py`：`prepare_chat()` 返回不可变 PreparedChat（prompt IDs、已验证选项、裁剪轮次数）；`stream_prepared()` 使用新鲜 GenerationMetadata，原始采样停止符计入 completion_tokens、文本不包含停止符；复用原 UTF-8 decoder，正常耗尽后记录 stop/length，取消时不刷新未完成的 UTF-8。旧 `chat()`、`stream()`、`_prepare()` 保持接口。`generation_seconds` 为含缓冲等待的生成墙钟时间，不是纯 decode 计时。
- F01：`config.py` 固定正式资产 SHA256/step/context/设备；`worker.py` 每设备一个模型、副本独立线程，预热/生成/清理同线程，GPU 同步后才释放；`worker_pool.py` 单 event loop 管理 FIFO 等待容量、deadline、取消与 worker 所有权，thread-safe 有界输出 buffer。每 GPU 一个执行槽；CPU 仅开发，模拟多卡不等于实际 GPU 并行。致命错误 fail-closed，不自动重试。
- F02：`schemas.py` 严格 Pydantic 请求；`api.py` 同一服务处理 JSON 与 SSE，身份与额度、Body 限制、预检 HTTP 错误、真实 usage/finish，SSE 断连与发送超时关闭迭代器。`stream_options.include_usage` 支持，usage chunk 附 serving_metrics 扩展。接口是 OpenAI-style subset，不承诺所有客户端兼容。
- F03：静态 HTML/CSS/JS，浏览器各自消息历史，Fetch SSE 增量解码，安全 textContent，AbortController、Reset 和失败重试。只在收到正常结束且非空回答后提交 turn。
- F04：3 个 Workflows（回归+可选正式 smoke、私有启动、HTTP benchmark），从源码根目录运行。单卡和多卡使用同一实现；正式性能比较与 E05 单模型基准分开。

```mermaid
flowchart LR
 A[Web / Client] --> B[FastAPI/Pydantic]
 B --> C[InferenceService]
 C --> D[Bounded FIFO / WorkerPool]
 D --> W0[Worker 0 thread]
 D --> W1[Worker 1 thread optional]
 W0 --> E0[ChatEngine + GPT replica]
 W1 --> E1[ChatEngine + GPT replica]
 E0 --> R[Text events + true terminal metadata]
 E1 --> R
 R --> B
```

## 2. 依赖及历史版本

不修改训练 `pyproject.toml` / `uv.lock`。采用独立 Serving 环境，原基础 lock + `Serving/requirements.txt` 明确版本清单（当前环境实际版本核对通过），从项目根目录运行而非安装 wheel。新环境解析/平台安装仍需用户验证；不能用 `uv sync` 覆盖已安装的 Serving 依赖。改变 Step05/07 Python 源码会改变 C08 source_digest；夸克备份与历史源码身份未确认前不要覆盖云端训练工作树。旧数据、checkpoint、训练配置、C09/D06 协议（24案例/29轮）、Step00–04/06 不变。C09/D06 旧结果不自动继承新版代码的真实模型验收，先复验新候选；不重复已经在相同协议下完成且证据充分的模型评估。

## 3. 交付侧实际验证

- Phase F 新增 25 项 pytest 全部通过：EOS 首次/中途、length、UTF-8、真实 Tiny GPT 兼容、取消、FIFO、队列满、超时、等待位释放、运行中取消不提前释放执行槽、模拟双 Worker、故障降级、启动失败清理、严格 HTTP schema/认证/body、JSON/SSE 对照、ASGI disconnect、真实 Tiny GPT over HTTP ASGI。Tiny 使用测试字节 tokenizer，未加载 EXP001 最终权重。
- 联合回归 Phase A Step03/05 + Phase C/D/F：139 收集，124 passed，15 skipped，0 failures/errors。15 skipped 均为 tiktoken 未安装。Python 3.13.5 / PyTorch 2.10.0+cpu，非用户正式 CUDA/Python 3.12 环境。证据见 `Verification_Evidence/Phase_F_C_Lite_Plus_CPU/`。
- 实际 Uvicorn loopback HTTP socket + FakeWorker：JSON/static、流式断连后 lease 回收、benchmark 三档并发共12个请求成功（仅功能验证，非模型吞吐）。JS `node --check` 通过。依赖清单与交付环境当前安装版本匹配。
- Chromium 页面导航被容器策略 `ERR_BLOCKED_BY_ADMINISTRATOR` 阻止。浏览器 UI 的真实交互未通过验收，也不推断 UI 有缺陷；提供可选 browser_smoke.py，MacBook 复验。真实 CUDA 单/双卡、真实 Tokenizer、正式模型、真实用户质量、稳定性与性能未运行。

交付期历史状态：`F_CPU_CANDIDATE_SKIPS_PENDING`；F01/F02 CPU 候选通过已执行测试，F03 已实现/浏览器待验，F04 启动/benchmark 实现候选、正式部署待验。没有 GPU 性能结论。实际测试日志优先于描述；新一轮 MacBook 无 skip 回归后才可标完整 CPU PASS。

## 4. 交付时执行顺序（历史，现以文首及 Pending_Verification 为准）

1. MacBook 覆盖完整补丁；另建 Serving 环境，验证依赖，运行 `workflow01_verify_serving`。真实 tokenizer 相关跳过项应消除；收集数量 139，以实际为准。原 C09/D06 生成评估入口不变。
2. 夸克增量备份完成、正式训练源码身份核验/归档后同步最新维护源码到云端。C09.02 全量评估、C09/D06 联合验收及 E01–E06 仍按独立门槛执行。
3. 从同一版本的维护源码执行 F01/F02 正式单 GPU smoke，随后双 GPU smoke；核对资产/设备/精度/计数和正常释放。不能因模拟调度通过宣称双卡 CUDA 加速。
4. 浏览器功能测试、实机 HTTP 访问/断连、过载、慢消费者、错误及重启；记录独立证据。C09/D06 + E06 放行后才部署为私有服务。F04 另做固定并发负载性能，保存报告，不与备份/训练并行；不修改模型权重。

## 5. 尚未覆盖的边界

单进程、非生产级；没有自动重启、故障重放、动态批处理、量化、TLS 或外部反向代理。协作取消不打断运行中的 kernel；超时清理由进程管理器处理。`/readyz` 所有 worker ready 才通过，满负载用429，故障后拒绝新请求。服务无持久对话日志，`serving_metrics` 为运行时结果，正式请求日志系统可后续添加。真实设备并发/显存、第三方客户端协议兼容、跨平台依赖安装以及全部浏览器交互需现场验证。
