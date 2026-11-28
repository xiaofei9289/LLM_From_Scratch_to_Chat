"""One resident model per device, executed on one dedicated thread."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict

from Step05_inference_pipeline.inference03_generator import check_cancel
from Step07_chat.chat01_engine import ChatEngine, GenerationMetadata
from Step05_inference_pipeline.inference00_config import InferenceConfig


class Worker:
    def __init__(self, config, device):
        self.config, self.device = config, device
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'serving-{device}')
        self.engine = None
        self.failed = False
        self.device_initialized = False

    def initialize(self):
        import torch
        if self.device.startswith('cuda:'):
            torch.cuda.set_device(self.device)
        self.device_initialized = True
        self.config.verify_assets()
        cfg = InferenceConfig(checkpoint_path=self.config.checkpoint, tokenizer_path=self.config.tokenizer,
                              device=self.device, max_new_tokens=1, greedy=True, use_kv_cache=True)
        self.engine = ChatEngine(cfg)
        if (self.engine.checkpoint_step != self.config.expected_step or
                self.engine.model.config.context_length != self.config.context_length or
                self.engine.tokenizer.fingerprint != self.config.tokenizer_sha256):
            raise ValueError('Serving model identity mismatch')
        self.config.verify_assets()
        if any(p.dtype != torch.float32 or p.device != torch.device(self.device) for p in self.engine.model.parameters()):
            raise ValueError('Serving requires FP32 parameters on the configured device')
        with torch.inference_mode():
            self.engine.chat([{'role':'user','content':'Hi'}], max_new_tokens=1)
        if self.device.startswith('cuda:'):
            torch.cuda.synchronize(self.device)

    def run(self, job):
        """Return metadata only after generator is closed and CUDA work is drained."""
        import torch
        if self.device.startswith('cuda:'):
            torch.cuda.set_device(self.device)
        check_cancel(job.cancelled)
        prepared = self.engine.prepare_chat(job.messages, **job.options)
        check_cancel(job.cancelled)
        job.mark_ready({'prompt_tokens':len(prepared.prompt_ids),'dropped_turns':prepared.dropped_turns})
        meta = GenerationMetadata()
        if self.device.startswith('cuda:'):
            torch.cuda.reset_peak_memory_stats(self.device)
        try:
            with torch.inference_mode(), closing(self.engine.stream_prepared(prepared, meta, cancel_check=job.cancelled)) as stream:
                for chunk in stream:
                    job.emit(chunk)
            check_cancel(job.cancelled)
        finally:
            if self.device.startswith('cuda:'):
                torch.cuda.synchronize(self.device)
        result = asdict(meta)
        if self.device.startswith('cuda:'):
            result['peak_memory_bytes'] = torch.cuda.max_memory_allocated(self.device)
        return result

    def close(self):
        # Called in its own execution thread only after all requests drain.
        self.engine = None
        if self.device_initialized and self.device.startswith('cuda:'):
            import torch
            torch.cuda.set_device(self.device)
            torch.cuda.empty_cache()
