"""单层 Static KV Cache：首次写入时预分配固定容量，之后原地更新。"""

import torch


class KVCache:
    def __init__(self, max_seq_len: int):
        self.max_seq_len = max_seq_len
        self.length = 0
        self.key: torch.Tensor | None = None
        self.value: torch.Tensor | None = None

    def append(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """输入新 K/V，返回包含历史和新 Token 的有效 K/V。"""
        # K/V: [B, n_kv_heads, T, head_dim]
        if k.shape != v.shape:
            raise ValueError("K/V shape mismatch")

        batch_size, n_kv_heads, seq_len, head_dim = k.shape
        end_pos = self.length + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError("KV Cache capacity exceeded")

        # 首次写入时预分配；沿用实际 K/V 的设备与 dtype（包括 autocast）。
        shape = (batch_size, n_kv_heads, self.max_seq_len, head_dim)
        if self.key is None:
            self.key = k.new_empty(shape)
            self.value = v.new_empty(shape)
        # B、KV Heads 和 Head Dim 必须一致，防止静默广播写入。
        elif self.key.shape != shape:
            raise ValueError("KV Cache shape mismatch")

        # 后续直接写入新位置，不拼接或重新分配历史 Cache。
        self.key[:, :, self.length:end_pos, :] = k
        self.value[:, :, self.length:end_pos, :] = v
        self.length = end_pos

        # 未写入的空间不能参与 Attention。
        return self.key[:, :, :end_pos, :], self.value[:, :, :end_pos, :]

    @torch.inference_mode()
    def replicate(self, num_samples: int) -> None:
        """将单样本 Prefill Cache 扩展为多样本 Cache，只复制有效前缀。"""
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        if self.key is None or self.length == 0 or self.key.size(0) != 1:
            raise ValueError("replicate requires a populated single-sample Cache")
        if num_samples == 1:
            return

        # 分配独立可写的 Batch 存储空间，不能直接用 expand 作为 Cache。
        shape = (num_samples, *self.key.shape[1:])
        key = self.key.new_empty(shape)
        value = self.value.new_empty(shape)
        key[:, :, :self.length, :] = self.key[:, :, :self.length, :]
        value[:, :, :self.length, :] = self.value[:, :, :self.length, :]
        self.key, self.value = key, value
