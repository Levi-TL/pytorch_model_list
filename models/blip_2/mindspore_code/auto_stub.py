# MindSpore 占位：与 decoupling_code/auto_stub.py 对应，提供相同接口。
# 返回最小可用的「语言模型」Cell，仅保证 Blip2ForConditionalGeneration 可实例化与 construct 可调用。

import mindspore
import mindspore.nn as nn
import mindspore.mint as mint

from .utils import CausalLMOutputWithPast, Seq2SeqLMOutput, BaseModelOutputWithPast


class _StubLM(nn.Cell):
    """占位 LM：construct 返回带 logits 的 output，满足 decoder-only 或 seq2seq 接口。"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        vocab_size = getattr(config, "vocab_size", 50272)
        hidden_size = getattr(config, "hidden_size", 768)
        self.embed_tokens = mint.nn.Embedding(vocab_size, hidden_size)
        self.lm_head = mint.nn.Linear(hidden_size, vocab_size, bias=False)
        self._encoder = None  # seq2seq 时可为 encoder 占位

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_encoder(self):
        return self._encoder

    @property
    def base_model(self):
        return self

    def construct(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        labels=None,
        return_dict=True,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden = inputs_embeds
        logits = self.lm_head(hidden)
        if not return_dict:
            return (logits,)
        return CausalLMOutputWithPast(logits=logits, past_key_values=None, hidden_states=None)


def from_config(config, _seq2seq=False):
    return _StubLM(config)


class AutoModelForCausalLM:
    @staticmethod
    def from_config(config):
        return from_config(config, _seq2seq=False)


class AutoModelForSeq2SeqLM:
    @staticmethod
    def from_config(config):
        return from_config(config, _seq2seq=True)
