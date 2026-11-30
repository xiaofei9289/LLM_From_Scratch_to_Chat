"""单层 Static KV Cache：首次写入时预分配固定容量，之后原地更新。"""

import torch


class KVCache:
    def __init__(self, max_seq_len: int):
        if type(max_seq_len) is not int or max_seq_len <= 0:
            raise ValueError("max_seq_len must be a positive integer")
        self.max_seq_len = max_seq_len
        self.length = 0
        self.key: torch.Tensor | None = None
        self.value: torch.Tensor | None = None

    def _validate_state(self) -> None:
        """检查公开 Cache 状态，避免在损坏状态上继续写入。"""
        if type(self.length) is not int or not 0 <= self.length <= self.max_seq_len:
            raise ValueError("KV Cache length is invalid")

        if self.key is None or self.value is None:
            if self.key is not None or self.value is not None or self.length != 0:
                raise ValueError("KV Cache state is incomplete")
            return

        if not isinstance(self.key, torch.Tensor) or not isinstance(self.value, torch.Tensor):
            raise ValueError("KV Cache state must contain tensors")
        if self.key.ndim != 4 or self.value.ndim != 4:
            raise ValueError("KV Cache tensors must be four-dimensional")
        if self.key.shape != self.value.shape:
            raise ValueError("KV Cache K/V shape mismatch")
        if self.key.size(2) != self.max_seq_len:
            raise ValueError("KV Cache storage capacity mismatch")
        if self.key.dtype != self.value.dtype:
            raise ValueError("KV Cache K/V dtype mismatch")
        if self.key.device != self.value.device:
            raise ValueError("KV Cache K/V device mismatch")
        if not self.key.is_floating_point() or not self.value.is_floating_point():
            raise ValueError("KV Cache tensors must use floating-point dtype")
        if any(size <= 0 for size in self.key.shape):
            raise ValueError("KV Cache dimensions must be positive")

    def append(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """输入新 K/V，返回包含历史和新 Token 的有效 K/V。"""
        # Validate all inputs and current state before mutating the cache.
        self._validate_state()
        if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
            raise ValueError("K/V must be tensors")
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError("K/V must be four-dimensional")
        if k.shape != v.shape:
            raise ValueError("K/V shape mismatch")
        if k.dtype != v.dtype:
            raise ValueError("K/V dtype mismatch")
        if k.device != v.device:
            raise ValueError("K/V device mismatch")
        if not k.is_floating_point() or not v.is_floating_point():
            raise ValueError("K/V must use floating-point dtype")
        if any(size <= 0 for size in k.shape):
            raise ValueError("K/V dimensions must be positive")

        batch_size, n_kv_heads, seq_len, head_dim = k.shape
        end_pos = self.length + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError("KV Cache capacity exceeded")

        # First write allocates storage with the input's dtype and device.
        shape = (batch_size, n_kv_heads, self.max_seq_len, head_dim)
        if self.key is None:
            key = k.new_empty(shape)
            value = v.new_empty(shape)
            self.key, self.value = key, value
        else:
            if self.key.shape != shape:
                raise ValueError("KV Cache shape mismatch")
            if self.key.dtype != k.dtype or self.value.dtype != v.dtype:
                raise ValueError("KV Cache dtype mismatch")
            if self.key.device != k.device or self.value.device != v.device:
                raise ValueError("KV Cache device mismatch")

        # Update only after every compatibility check has passed.
        self.key[:, :, self.length:end_pos, :] = k
        self.value[:, :, self.length:end_pos, :] = v
        self.length = end_pos

        # Unwritten capacity must never participate in Attention.
        return self.key[:, :, :end_pos, :], self.value[:, :, :end_pos, :]

    @torch.inference_mode()
    def replicate(self, num_samples: int) -> None:
        """将单样本 Prefill Cache 扩展为多样本 Cache，只复制有效前缀。"""
        self._validate_state()
        if type(num_samples) is not int or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if self.key is None or self.length == 0 or self.key.size(0) != 1:
            raise ValueError("replicate requires a populated single-sample Cache")
        if num_samples == 1:
            return

        # Allocate independent writable storage; do not use an expanded view.
        shape = (num_samples, *self.key.shape[1:])
        key = self.key.new_empty(shape)
        value = self.value.new_empty(shape)
        key[:, :, :self.length, :] = self.key[:, :, :self.length, :]
        value[:, :, :self.length, :] = self.value[:, :, :self.length, :]
        self.key, self.value = key, value
