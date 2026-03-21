# Copyright 2025 Chameleon MindSpore modeling tests
import sys
import os

# Add mindspore_code to path (use abspath to avoid issues)
mindspore_code_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mindspore_code"))
if mindspore_code_path not in sys.path:
    sys.path.insert(0, mindspore_code_path)

import pytest
import numpy as np

# Import directly from the modules (not through __init__)
import configuration_chameleon
import modeling_chameleon
import utils

ChameleonConfig = configuration_chameleon.ChameleonConfig
ChameleonVQVAEConfig = configuration_chameleon.ChameleonVQVAEConfig
ChameleonModel = modeling_chameleon.ChameleonModel
ChameleonForConditionalGeneration = modeling_chameleon.ChameleonForConditionalGeneration
ChameleonVQVAE = modeling_chameleon.ChameleonVQVAE
RMSNorm = modeling_chameleon.RMSNorm
ChameleonMLP = modeling_chameleon.ChameleonMLP
ChameleonAttention = modeling_chameleon.ChameleonAttention
ChameleonDecoderLayer = modeling_chameleon.ChameleonDecoderLayer
ChameleonRotaryEmbedding = modeling_chameleon.ChameleonRotaryEmbedding
BaseModelOutputWithPast = utils.BaseModelOutputWithPast
CausalLMOutputWithPast = utils.CausalLMOutputWithPast

try:
    import mindspore
    from mindspore import mint
    MINDSPORE_AVAILABLE = True
except ImportError:
    MINDSPORE_AVAILABLE = False


@pytest.mark.mindspore
@pytest.mark.skipif(not MINDSPORE_AVAILABLE, reason="MindSpore not available")
class TestChameleonConfig:
    """Tests for ChameleonConfig"""

    def test_default_config(self):
        """Test default configuration values"""
        config = ChameleonConfig()
        assert config.vocab_size == 65536
        assert config.hidden_size == 4096
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 32
        assert config.intermediate_size == 11008
        assert config.max_position_embeddings == 4096
        assert config.rms_norm_eps == 1e-05
        assert config.hidden_act == "silu"

    def test_custom_config(self):
        """Test custom configuration values"""
        config = ChameleonConfig(
            vocab_size=1000,
            hidden_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
        )
        assert config.vocab_size == 1000
        assert config.hidden_size == 512
        assert config.num_hidden_layers == 4
        assert config.num_attention_heads == 8

    def test_config_to_dict(self):
        """Test config to dict conversion"""
        config = ChameleonConfig()
        config_dict = config.to_dict()
        assert "vocab_size" in config_dict
        assert "hidden_size" in config_dict
        assert config_dict["vocab_size"] == 65536

    def test_vq_config(self):
        """Test VQ-VAE config"""
        config = ChameleonConfig()
        assert hasattr(config, 'vq_config')
        assert config.vq_config.embed_dim == 256
        assert config.vq_config.num_embeddings == 8192


@pytest.mark.mindspore
@pytest.mark.skipif(not MINDSPORE_AVAILABLE, reason="MindSpore not available")
class TestChameleonRMSNorm:
    """Tests for RMSNorm"""

    def test_rmsnorm_forward(self):
        """Test RMSNorm forward pass"""
        batch_size = 2
        seq_len = 10
        hidden_size = 64
        eps = 1e-6

        rmsnorm = RMSNorm(hidden_size, eps=eps)
        hidden_states = mindspore.Tensor(np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32))

        output = rmsnorm(hidden_states)

        assert output.shape == (batch_size, seq_len, hidden_size)

    def test_rmsnorm_weight_shape(self):
        """Test RMSNorm weight shape"""
        hidden_size = 64
        rmsnorm = RMSNorm(hidden_size)
        assert rmsnorm.weight.shape == (hidden_size,)


@pytest.mark.mindspore
@pytest.mark.skipif(not MINDSPORE_AVAILABLE, reason="MindSpore not available")
class TestChameleonMLP:
    """Tests for ChameleonMLP"""

    def test_mlp_forward(self):
        """Test MLP forward pass"""
        batch_size = 2
        seq_len = 10
        hidden_size = 64
        intermediate_size = 256

        config = ChameleonConfig(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act="silu",
            mlp_bias=False,
        )

        mlp = ChameleonMLP(config)
        hidden_states = mindspore.Tensor(np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32))

        output = mlp(hidden_states)

        assert output.shape == (batch_size, seq_len, hidden_size)


@pytest.mark.mindspore
@pytest.mark.skipif(not MINDSPORE_AVAILABLE, reason="MindSpore not available")
class TestChameleonAttention:
    """Tests for ChameleonAttention"""

    def test_attention_forward(self):
        """Test Attention forward pass"""
        batch_size = 2
        seq_len = 10
        hidden_size = 64
        num_heads = 8
        num_kv_heads = 8

        config = ChameleonConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            attention_bias=False,
            attention_dropout=0.0,
            max_position_embeddings=128,
        )

        attention = ChameleonAttention(config, layer_idx=0)
        hidden_states = mindspore.Tensor(np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32))
        position_ids = mint.arange(seq_len).reshape(1, -1).broadcast_to((batch_size, -1))

        # Create position embeddings
        rotary_emb = ChameleonRotaryEmbedding(config)
        position_embeddings = rotary_emb(hidden_states, position_ids)

        output, _ = attention(
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )

        assert output.shape == (batch_size, seq_len, hidden_size)


@pytest.mark.mindspore
@pytest.mark.skipif(not MINDSPORE_AVAILABLE, reason="MindSpore not available")
class TestChameleonDecoderLayer:
    """Tests for ChameleonDecoderLayer"""

    def test_decoder_layer_forward(self):
        """Test DecoderLayer forward pass"""
        batch_size = 2
        seq_len = 10
        hidden_size = 64
        num_heads = 8

        config = ChameleonConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            num_hidden_layers=4,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
        )

        decoder_layer = ChameleonDecoderLayer(config, layer_idx=0)
        hidden_states = mindspore.Tensor(np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32))
        position_ids = mint.arange(seq_len).reshape(1, -1).broadcast_to((batch_size, -1))

        # Create position embeddings
        rotary_emb = ChameleonRotaryEmbedding(config)
        position_embeddings = rotary_emb(hidden_states, position_ids)

        output, = decoder_layer(
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )

        assert output.shape == (batch_size, seq_len, hidden_size)


@pytest.mark.mindspore
@pytest.mark.skipif(not MINDSPORE_AVAILABLE, reason="MindSpore not available")
class TestChameleonModel:
    """Tests for ChameleonModel"""

    def test_model_forward_with_input_ids(self):
        """Test model forward with input_ids"""
        batch_size = 2
        seq_len = 10
        vocab_size = 1000
        hidden_size = 64

        config = ChameleonConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=8,
            num_key_value_heads=8,
            num_hidden_layers=2,
            intermediate_size=256,
            max_position_embeddings=128,
        )

        model = ChameleonModel(config)
        input_ids = mindspore.Tensor(np.random.randint(0, vocab_size, (batch_size, seq_len)).astype(np.int32))

        output = model(input_ids)

        assert isinstance(output, BaseModelOutputWithPast)
        assert output.last_hidden_state.shape == (batch_size, seq_len, hidden_size)

    def test_model_forward_with_inputs_embeds(self):
        """Test model forward with inputs_embeds"""
        batch_size = 2
        seq_len = 10
        hidden_size = 64

        config = ChameleonConfig(
            vocab_size=1000,
            hidden_size=hidden_size,
            num_attention_heads=8,
            num_key_value_heads=8,
            num_hidden_layers=2,
            max_position_embeddings=128,
        )

        model = ChameleonModel(config)
        inputs_embeds = mindspore.Tensor(np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32))

        output = model(inputs_embeds=inputs_embeds)

        assert output.last_hidden_state.shape == (batch_size, seq_len, hidden_size)

    def test_model_output_attentions(self):
        """Test model with output_attentions=True"""
        batch_size = 2
        seq_len = 10

        config = ChameleonConfig(
            vocab_size=1000,
            hidden_size=64,
            num_attention_heads=8,
            num_key_value_heads=8,
            num_hidden_layers=2,
            max_position_embeddings=128,
        )

        model = ChameleonModel(config)
        input_ids = mindspore.Tensor(np.random.randint(0, 1000, (batch_size, seq_len)).astype(np.int32))

        output = model(input_ids, output_attentions=True)

        assert output.attentions is not None

    def test_model_output_hidden_states(self):
        """Test model with output_hidden_states=True"""
        batch_size = 2
        seq_len = 10

        config = ChameleonConfig(
            vocab_size=1000,
            hidden_size=64,
            num_attention_heads=8,
            num_key_value_heads=8,
            num_hidden_layers=2,
            max_position_embeddings=128,
        )

        model = ChameleonModel(config)
        input_ids = mindspore.Tensor(np.random.randint(0, 1000, (batch_size, seq_len)).astype(np.int32))

        output = model(input_ids, output_hidden_states=True)

        assert output.hidden_states is not None
        assert len(output.hidden_states) == config.num_hidden_layers + 1


@pytest.mark.mindspore
@pytest.mark.skipif(not MINDSPORE_AVAILABLE, reason="MindSpore not available")
class TestChameleonForConditionalGeneration:
    """Tests for ChameleonForConditionalGeneration"""

    def test_causal_lm_forward(self):
        """Test causal LM forward pass"""
        batch_size = 2
        seq_len = 10
        vocab_size = 1000
        hidden_size = 64

        config = ChameleonConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=8,
            num_key_value_heads=8,
            num_hidden_layers=2,
            intermediate_size=256,
            max_position_embeddings=128,
        )

        model = ChameleonForConditionalGeneration(config)
        input_ids = mindspore.Tensor(np.random.randint(0, vocab_size, (batch_size, seq_len)).astype(np.int32))

        output = model(input_ids)

        assert isinstance(output, CausalLMOutputWithPast)
        assert output.logits.shape == (batch_size, seq_len, vocab_size)

    def test_causal_lm_with_labels(self):
        """Test causal LM with labels"""
        batch_size = 2
        seq_len = 10
        vocab_size = 1000

        config = ChameleonConfig(
            vocab_size=vocab_size,
            hidden_size=64,
            num_attention_heads=8,
            num_key_value_heads=8,
            num_hidden_layers=2,
            max_position_embeddings=128,
        )

        model = ChameleonForConditionalGeneration(config)
        input_ids = mindspore.Tensor(np.random.randint(0, vocab_size, (batch_size, seq_len)).astype(np.int32))
        labels = mindspore.Tensor(np.random.randint(0, vocab_size, (batch_size, seq_len)).astype(np.int32))

        output = model(input_ids, labels=labels)

        assert output.loss is not None

    def test_causal_lm_generate(self):
        """Test causal LM generate method"""
        batch_size = 1
        seq_len = 5
        vocab_size = 100
        max_new_tokens = 3

        config = ChameleonConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_hidden_layers=2,
            intermediate_size=64,
            max_position_embeddings=128,
        )

        model = ChameleonForConditionalGeneration(config)
        input_ids = mindspore.Tensor(np.random.randint(0, vocab_size, (batch_size, seq_len)).astype(np.int32))

        generated = model.generate(input_ids, max_new_tokens=max_new_tokens)

        assert generated.shape == (batch_size, seq_len + max_new_tokens)

    def test_get_input_embeddings(self):
        """Test get_input_embeddings"""
        config = ChameleonConfig(vocab_size=100, hidden_size=64)
        model = ChameleonForConditionalGeneration(config)
        embeddings = model.get_input_embeddings()
        assert embeddings is not None

    def test_get_output_embeddings(self):
        """Test get_output_embeddings"""
        config = ChameleonConfig(vocab_size=100, hidden_size=64)
        model = ChameleonForConditionalGeneration(config)
        lm_head = model.get_output_embeddings()
        assert lm_head is not None


@pytest.mark.mindspore
@pytest.mark.skipif(not MINDSPORE_AVAILABLE, reason="MindSpore not available")
class TestChameleonVQVAE:
    """Tests for Chameleon VQ-VAE"""

    def test_vqvae_config(self):
        """Test VQVAE config"""
        config = ChameleonVQVAEConfig()
        assert config.embed_dim == 256
        assert config.num_embeddings == 8192

    def test_vqvae_encode(self):
        """Test VQVAE encode"""
        config = ChameleonVQVAEConfig(
            in_channels=3,
            base_channels=32,
            latent_channels=64,
            embed_dim=64,
            num_embeddings=128,
        )
        model = ChameleonVQVAE(config)
        batch_size = 2
        height = 64
        width = 64
        pixel_values = mindspore.Tensor(np.random.randn(batch_size, 3, height, width).astype(np.float32))

        output = model.encode(pixel_values)

        assert output.last_hidden_state is not None
        assert output.image_tokens is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "mindspore"])
