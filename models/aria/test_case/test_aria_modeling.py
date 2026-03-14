# Aria decoupling modeling import and forward shape validation

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_aria import AriaConfig, AriaTextConfig
from decoupling_code import modeling_aria


def _small_text_config():
    return AriaTextConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_num_experts=4,
        moe_topk=2,
    )


class TestAriaModelingImport:
    def test_import_modeling_aria(self):
        assert hasattr(modeling_aria, "AriaModel")
        assert hasattr(modeling_aria, "AriaTextModel")
        assert hasattr(modeling_aria, "AriaTextForCausalLM")
        assert hasattr(modeling_aria, "AriaForConditionalGeneration")


class TestAriaTextModelForward:
    def test_aria_text_model_forward_output_shape(self):
        config = _small_text_config()
        model = modeling_aria.AriaTextModel(config)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

    def test_aria_text_model_inputs_embeds(self):
        config = _small_text_config()
        model = modeling_aria.AriaTextModel(config)
        model.eval()
        batch_size, seq_len = 2, 8
        embeds = torch.randn(batch_size, seq_len, config.hidden_size)
        with torch.no_grad():
            out = model(inputs_embeds=embeds, use_cache=False)
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)


class TestAriaTextForCausalLMForward:
    def test_aria_text_for_causal_lm_forward_output_shape(self):
        config = _small_text_config()
        model = modeling_aria.AriaTextForCausalLM(config)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, seq_len, config.vocab_size)


class TestAriaModelForward:
    def test_aria_model_text_only_forward(self):
        config = AriaConfig(text_config=_small_text_config())
        model = modeling_aria.AriaModel(config)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.text_config.hidden_size)

    def test_aria_model_vision_text_forward(self):
        config = AriaConfig(text_config=_small_text_config())
        vc = config.vision_config
        patch_size = vc.patch_size
        num_patches = 35 * 35
        query_num = config.projector_patch_to_query_dict[num_patches]
        h = w = int(num_patches**0.5) * patch_size
        model = modeling_aria.AriaModel(config)
        model.eval()
        batch_size = 2
        num_image_tokens_per_seq = query_num
        pixel_values = torch.randn(batch_size, 3, h, w)
        input_ids = torch.full(
            (batch_size, num_image_tokens_per_seq), config.image_token_index, dtype=torch.long
        )
        with torch.no_grad():
            out = model(input_ids=input_ids, pixel_values=pixel_values, use_cache=False)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (
            batch_size,
            num_image_tokens_per_seq,
            config.text_config.hidden_size,
        )


class TestAriaForConditionalGenerationForward:
    def test_aria_for_conditional_generation_forward(self):
        config = AriaConfig(text_config=_small_text_config())
        model = modeling_aria.AriaForConditionalGeneration(config)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, seq_len, config.text_config.vocab_size)
