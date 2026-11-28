# EXP001 — 技术验收与归档结项记录

## 当前权威状态（2026-11-28 · EXP001 v3 技术验收完成）

> 本节优先于下方全部历史状态、旧待办及候选验收门槛；历史内容原样保留。技术验收已完成，归档结项尚待独立备份及冻结核对。不得将本次 PASS 理解为模型质量达标、生产就绪或其他实验的训练授权。

- 正式验收源码：`0e099e4e1d26c76e081a9756b09f773dc997fbb9`，源码发布 ZIP SHA256 `ed7a6ebadf8e12d48164b0f186070569c7394f1ba083cbe08bce36a444c3528b`。后续纯文档提交不替代此正式运行身份。
- 原始验收包：`EXP001_Final_Acceptance_v3_20261128T091956_145633Z.tar.gz`，SHA256 `f32fdd42078a9bf8549fa76dd84e6230cbc3c63167bbab85dacd8186d6fbae28`；MacBook 下载校验 PASS，内部75/75文件校验、29/29阶段 PASS、12/12条件完整。完成时间 2026-11-28 09:48:09 UTC（UTC+8 17:48:09）。
- `EXP001_E_F_TECHNICAL_COMPLETE`；Phase E `E_AUTOMATED_EVALUATION_COMPLETE`；Phase F `F_GPU_SMOKE_AND_HTTP_MEASURED_ALL_REQUESTS_SUCCESS`。未重新训练，临时服务已停止。
- C08 历史训练源码身份 `UNRECOVERED`，仅 EXP001 已记录有限评估例外，不修改历史身份，不继承到 EXP002/003。E07 需要另一组正式实验；真实模型浏览器 DOM、生产长稳及 GPU kernel 同时性未验收。

### 当前结项执行清单（唯一有效）

- [x] EXP001 Base/SFT 正式训练（10705/18262 steps）、B09/C09.02 定量、C09/D06 自动联合验收。
- [x] 四模型身份/加载、E00 容量检查、E01–E06 正式评估，12项完整；F 单/双卡真实 smoke、HTTP/SSE 96/96 请求成功。
- [x] v3 MacBook D/E 74 + F 26 测试通过；正式发布及云端部署完成。
- [x] 最终证据归档下载与 SHA256 核验；正式 Final Report 已编制，操作者报告本地归档 SHA256 检查通过。
- [ ] 应用本次纯文档补丁，核对文件与 Git 状态并提交（不改变正式验收源码身份）。
- [ ] 生成最新项目完整快照及清单；将正式验收 v3 源码发布、报告、最终证据、参考 SFT/Tokenizer/Jinja 与新增必要恢复资产纳入独立备份；核对既有备份覆盖范围，不重复上传已验证内容。
- [ ] 完成新增独立备份回读与身份核验，记录恢复范围及回执，确认重要训练资产均有独立副本。
- [ ] 操作者确认 EXP001 正式冻结及结项；确认无运行任务、备份完成后才释放云实例。

EXP002/003 及 E07 为后续独立实验；不阻塞 EXP001 本次技术结项，不继承其授权。模型质量改善、Tokenizer 分语言诊断、推理 profiling、continuous batching 和生产部署是独立后续研究，不重跑 EXP001 作为默认步骤。

## 证据索引与保留边界

- 本地归档根：`~/01-LLM/Archives/LLM_From_Scratch_to_Chat/EXP001/`；`Acceptance_Evidence/` 保存 v3 原始 TAR 与外层 SHA256；`Final_Report/` 保存正式报告及 SHA256。原始档案不修改。
- v3 正式源码发布：`~/Downloads/LLM_Source_Releases/EXP001_EF_v3_0e099e4e1d26_20261128T091702Z/`。云端同名 release 位于 `/root/rivermind-data/source_releases/`。
- 云端证据：`/root/rivermind-data/sft_verification/EXP001_Final_Acceptance_v3_20261128T091956_145633Z/` 及同名归档；参考 SFT 资产 `/root/rivermind-data/exp001_reference_staging/`。新增证据、源码及参考资产独立网盘备份仍待确认。
- 本次报告与原始压缩包独立保存，文档副本进入 Git，不将权重、大型备份 TAR 或原始验收归档提交 Git。正式报告保留其版本及原有状态措辞；本记录更新操作者的归档进度。
- 结项状态建议（文档汇总标签，非程序输出）：`EXP001_TECHNICAL_COMPLETE_ARCHIVE_PENDING`。只有独立备份与操作者冻结确认完成后才可更新为正式结项。
