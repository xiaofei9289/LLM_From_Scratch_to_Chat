"""Explicit OpenAI-style subset. Reject unsupported parameters rather than ignore them."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from Step06_post_training.post01_conversation import normalize_messages


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class Message(StrictModel):
    role: Literal['system','user','assistant']
    content: str = Field(min_length=1, max_length=32768)


class StreamOptions(StrictModel):
    include_usage: bool = False


class ChatRequest(StrictModel):
    model: str = Field(min_length=1, max_length=128)
    messages: list[Message] = Field(min_length=1, max_length=128)
    temperature: float = Field(default=.8, ge=0, le=2)
    top_k: int | None = Field(default=None, ge=1, le=6400)
    seed: int | None = Field(default=None, ge=-(2**63), lt=2**64)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: Literal[1] = 1

    @model_validator(mode='after')
    def validate_conversation(self):
        normalize_messages(self.message_dicts(), for_generation=True)
        if self.stream_options is not None and not self.stream:
            raise ValueError('stream_options requires stream=true')
        return self

    def message_dicts(self):
        return [m.model_dump() for m in self.messages]

    def options(self, config):
        max_tokens = self.max_tokens if self.max_tokens is not None else config.default_new_tokens
        if max_tokens > config.max_new_tokens or len(self.messages) > config.max_messages:
            raise ValueError('Configured request limit exceeded')
        return dict(max_new_tokens=max_tokens, greedy=self.temperature==0,
                    temperature=self.temperature or 1., top_k=self.top_k, seed=self.seed)
