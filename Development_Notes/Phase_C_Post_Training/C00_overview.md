# 后训练总览

`Step06_post_training` 提供共享后训练入口，支持 Base → Mid → SFT 和 Base → SFT。

| 阶段 | 父权重 | 训练目标 |
| --- | --- | --- |
| Mid-training | 已完成的 Base checkpoint | 对有效目标 token 计算损失 |
| SFT | 已完成的 Base 或 Mid checkpoint | 对助手回复的有效目标 token 计算损失 |

阶段转换检查父权重的阶段、完成步数、SHA-256 和数据身份。每个新阶段从父模型权重开始建立自己的训练任务。暂停恢复使用当前任务的 checkpoint。

共享入口 `Step06_post_training.post08_post_training` 处于候选验收阶段。参数、真实资产复验及阶段转换细节见 [共享后训练阶段集成](C01_stage_pipeline_integration.md)。SFT 数据准备、原有训练入口与评估见 [SFT 总览](../Phase_C_SFT/C00_overview.md)。

[早期 D+ 设计](../History/Phase_C_D_Plus_Design.md) 保留阶段讨论原文。
