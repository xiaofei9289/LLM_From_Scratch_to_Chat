"""Own model: reuse Step05 loader/generator and Step07 chat metadata."""
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step05_inference_pipeline.inference01_loader import load_for_inference
from Step05_inference_pipeline.inference03_generator import stream_token_ids
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION
from Step07_chat.chat01_engine import ChatEngine
from .base import ModelAdapter
from dataclasses import asdict


class OwnAdapter(ModelAdapter):
    def __init__(self,entry,device):
        super().__init__()
        cfg=InferenceConfig(checkpoint_path=entry['weights']['path'],tokenizer_path=entry['tokenizer']['path'],device=device,greedy=True,max_new_tokens=64,seed=42,use_kv_cache=True)
        self.model,self.tokenizer,step=load_for_inference(cfg,require_sft_template=TEMPLATE_VERSION if entry['stage']=='sft' else None)
        if step!=entry['step'] or self.model.config.context_length!=entry['context'] or self.tokenizer.fingerprint!=entry['tokenizer']['sha256']: raise ValueError('Loaded own identity differs')
        if asdict(self.model.config)!=entry['model_config']: raise ValueError('Own loaded architecture mismatch')
        self.context=entry['context'];self.bos=self.tokenizer.encode_special('<|bos|>');self.eos=self.tokenizer.encode_special('<|assistant_end|>') if entry['stage']=='sft' else self.bos
        self.special=set(self.tokenizer.special_token_to_id.values());self.chat_engine=None
        if entry['stage']=='sft':
            self.chat_engine=ChatEngine.__new__(ChatEngine);self.chat_engine.config=cfg;self.chat_engine.model=self.model;self.chat_engine.tokenizer=self.tokenizer;self.chat_engine.checkpoint_step=step
    def chat_turn(self,messages,budget):
        if self.chat_engine is None:raise ValueError("Native Chat requires SFT checkpoint")
        from Step07_chat.chat01_engine import GenerationMetadata
        prepared=self.chat_engine.prepare_chat(messages,max_new_tokens=budget,trim_history=False);metadata=GenerationMetadata()
        return {"messages":messages,"response":"".join(self.chat_engine.stream_prepared(prepared,metadata)),"metadata":asdict(metadata)}
    def encode(self,text): return self.tokenizer.encode_ordinary(text)
    def decode(self,ids): return self.tokenizer.decode(ids)
    def logits(self,ids): return self.model(ids)
    def stream_ids(self,ids,budget,stop=False):
        # Stop token is excluded from visible output; timing runs disable EOS.
        return stream_token_ids(self.model,ids,max_new_tokens=budget,greedy=True,use_kv_cache=True,eos_token_id=self.eos if stop else None,forbidden_token_ids=sorted(self.special-({self.eos} if stop else set())))
