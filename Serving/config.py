"""Serving configuration, fixed asset identity, no GPU work at import."""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import math
import re
import os

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'Experiment_Settings/evaluation_protocols/exp001_c09_d06/protocol.json'


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


@dataclass(frozen=True)
class ServingConfig:
    checkpoint: str
    tokenizer: str
    checkpoint_sha256: str
    tokenizer_sha256: str
    expected_step: int
    context_length: int
    devices: tuple[str, ...] = ('cpu',)
    model_id: str = 'exp001-sft-104m'
    max_new_tokens: int = 128
    default_new_tokens: int = 64
    max_waiting: int = 4
    queue_timeout: float = 30.0
    request_timeout: float = 120.0
    stream_buffer: int = 16
    stall_timeout: float = 15.0
    shutdown_timeout: float = 30.0
    max_body_bytes: int = 65536
    max_messages: int = 128
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self):
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise ValueError('Choose distinct explicit devices')
        if self.devices != ('cpu',) and not all(re.fullmatch(r'cuda:(0|[1-9][0-9]*)', d) for d in self.devices):
            raise ValueError('Use cpu alone or explicit cuda:N devices')
        for value in (self.checkpoint_sha256, self.tokenizer_sha256):
            if not re.fullmatch(r'[0-9a-f]{64}', value):
                raise ValueError('Expected SHA256 required')
        for value in (self.expected_step, self.context_length, self.max_new_tokens, self.default_new_tokens,
                      self.stream_buffer, self.max_body_bytes, self.max_messages):
            if type(value) is not int or value <= 0:
                raise ValueError('Positive integer config required')
        if not self.default_new_tokens <= self.max_new_tokens < self.context_length:
            raise ValueError('Invalid generation budget')
        if type(self.max_waiting) is not int or self.max_waiting < 0:
            raise ValueError('Invalid queue capacity')
        for value in (self.queue_timeout,self.request_timeout,self.stall_timeout,self.shutdown_timeout):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Positive finite timeout required')
        if not self.model_id or self.api_key == '':
            raise ValueError('Invalid model ID or API key')

    @classmethod
    def exp001(cls, checkpoint, tokenizer, devices, **kwargs):
        p = json.loads(PROTOCOL.read_text())
        return cls(checkpoint, tokenizer, p['checkpoint_sha256'], p['tokenizer_sha256'],
                   p['checkpoint_step'], p['context_length'], tuple(devices), **kwargs)

    def verify_assets(self):
        if sha256(self.checkpoint) != self.checkpoint_sha256 or sha256(self.tokenizer) != self.tokenizer_sha256:
            raise ValueError('Serving asset SHA256 mismatch')

    def public_identity(self):
        return dict(model_id=self.model_id, checkpoint_sha256=self.checkpoint_sha256,
                    tokenizer_sha256=self.tokenizer_sha256, checkpoint_step=self.expected_step,
                    context_length=self.context_length, devices=list(self.devices), precision='fp32', tf32=False)
