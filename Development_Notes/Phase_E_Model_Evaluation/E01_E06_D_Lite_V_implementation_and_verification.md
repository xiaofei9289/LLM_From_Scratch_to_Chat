# E01–E06 D-Lite-V 实施与验收记录

## 当前执行状态（2026-11-28，143923 + D-Lite-V Universal 已入库）

- 输入基准 `LLM_From_Scratch_to_Chat_20261128_130013.zip`（SHA256 `c6022c2b5c78a189bd86e75e725dfbae829f98e37bd2e983ae3163c8361c8a0f`）。已直接应用 `D_Lite_V_Universal_All_In_One_130013.zip`（取代未应用的旧 D-Lite-V 补丁），并打包维护快照 `LLM_From_Scratch_to_Chat_20261128_143923.zip`（620 条目，13,078,515 bytes，CRC PASS；SHA256 `b92a76615659aed98cc83d8296b9aacaa7afc43ec1d9b57353a9fea00353786e`）。合并入库 Commit `6185b65`（`6185b650d1192079dc277d6a1e46e9273f5508de`）。Step00–07、训练配置、训练锁、历史原始验收证据不变。
- EXP001 Base 10705/10705、SFT 18262/18262 已完成；B09 共同3480篇 BPB 自研0.823391593 / 参考0.836429926；C09.02 NLL 1.9959423281987552 / PPL 7.359134481466114。已有定量结果不重跑，PPL与不同文本BPB不得直接跨实验比较。全面取消人工评分和 LLM-as-a-Judge，历史盲评仅归档，工程授权及备份治理保留。
- D-Lite-V Universal：共享100案例/120轮，固定自动评分器；共享标准任务、512 Token评分条件及共同引擎负载；三个独立 profile、registry；后续候选资产模板默认 pending。C09/D06 `--registry`、E01–E06 通用、E07跨实验报告，Serving `--registry` / 动态发现 model ID；不复制模型核心。Nanochat d6d86cb 原生 Adapter 为候选，真实参考版本、权重/Tokenizer/patch 兼容性尚待验证。未来正式 C08 专用准备流程、扩展长上下文/官方 CORE 等仍需实际资产与独立授权。
- 最新交付环境回归177项：160 passed、17 skipped、0 failures（15缺 tiktoken、1缺 lm_eval、1缺 transformers），13.94秒。13新增通用化测试实例。真实本地 HTTP FakeWorker 新模型ID及三档 benchmark 功能 PASS，JS syntax PASS；新版真实 Chromium 访问被容器策略拒绝，MacBook 必须复验，非性能结果。旧139/139及原浏览器证据与旧164项候选日志保持历史。
- 尚未执行正式模型 v2、真实题库冻结、真实依赖接口、正式参考权重/GPU、E03–E07 实测结果。Phase F C-Lite+ 已有实现，新增通用入口仍待 MacBook 与真实 CUDA 验收。夸克增量最终回读、C08训练源码身份/归档未确认，不得覆盖原云端目录。EXP002/003 不继承任何正式训练或部署授权。

### 唯一当前执行清单

- [x] EXP001 正式 Base/SFT 训练、B09 自动量化、C09.02 独立定量；历史 MacBook139/139及旧浏览器证据已归档。
- [x] 确认 D-Lite-V Universal，交付一次性候选代码及新版自动评分、通用配置、模型适配、E07报告、Serving 模型发现。
- [x] 本地已应用并入库 All-in-One（Commit `6185b65` / 打包 `143923`）；[ ] MacBook `--prepare-only` 100/120、Serving 环境177项联合回归（预计2外部库 skip、实际为准）、新版浏览器 smoke（FakeWorker exp003-sft）仍待复验。
- [ ] 独立 Evaluation 环境安装/`uv pip check`，Phase E+joint 专项（43收集，包含2外部库接口）；保存实际依赖freeze与报告。
- [ ] 云端夸克最终回验、恢复目录覆盖范围、真实历史 C08 source_digest 身份及独立归档；完成后同步维护源码。
- [ ] EXP001 E02 正式资产确认，C09/D06 v2 正式生成一次，E01实际数据冻结；E03标准选择题、E04复用本实验native结果、E05空闲GPU、E06自动报告。参考 Chat 精确 full_sft 104M 待确认，不用替代权重；缺证据为 PARTIAL，不设置人为质量分数阈值。
- [ ] 正式 F04 单卡/双卡、HTTP 并发及真实模型性能验收；EXP001 结项。未来 EXP002/003 独立训练/正式SFT准备、参考资产核定、通用入口验收、E07共同条件跨实验报告。

执行说明：`Evaluation/README.md`；通用化契约：`Development_Notes/Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md`。下方旧设计、状态、人工门槛、命令和测试计数均为历史，若冲突以上述清单为准。

## 证据与来源

- `Verification_Evidence/D_Lite_V_130013_CPU/report.json`、`pytest.log`、`pytest.xml`、`protocol.log`：实际本轮CPU候选。
- upstream lm-eval v0.4.9.2 evaluator/API及ARC/C-Eval task YAML：核对源码而非外部依赖实跑。https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.9.2
- MiniMind2参考严格加载结构由归档 B09 原脚本/参考身份记录迁移；仍需实际模型验证，严禁自动把未知Chat当成正确配对。
- 新v2冻结题目SHA256 `03cbff58f75d6291d2565ba14c0d06b10977690d1604b13103e888376c3b7f3a`；原v1及历史训练产物不变。

合并入库记录：Commit `6185b65`（`6185b650d1192079dc277d6a1e46e9273f5508de`）；打包 `LLM_From_Scratch_to_Chat_20261128_143923.zip`（13,078,515 bytes，620 条目，CRC PASS；SHA256 `b92a76615659aed98cc83d8296b9aacaa7afc43ec1d9b57353a9fea00353786e`）。含 D-Lite-V Universal 评估候选、本地验收笔记与 CPU 证据；不含 1.2G SFT 最终备份 tar；不等于正式 GPU/外部依赖接口/质量放行或夸克增量备份 PASS。
