"""Flaubert MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_flaubert import FlaubertConfig
from modeling_flaubert import FlaubertModel

@pytest.mark.mindspore
def test_mindspore_flaubert_config_default():
    """Test FlaubertConfig defaults in MindSpore"""
    config = FlaubertConfig()
    assert config.vocab_size == 30145
    assert config.emb_dim == 2048
    assert config.n_layer == 12

@pytest.mark.mindspore
def test_mindspore_flaubert_model_forward():
    """Test FlaubertModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = FlaubertConfig(
        vocab_size=100,
        emb_dim=64,
        n_layer=2,
        max_position_embeddings=32,
    )
    model = FlaubertModel(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.emb_dim)

@pytest.mark.mindspore
def test_mindspore_flaubert_with_language():
    """Test FlaubertModel with language embeddings"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = FlaubertConfig(
        vocab_size=100,
        emb_dim=64,
        n_layer=2,
        max_position_embeddings=32,
        use_lang_emb=True,
        n_langs=3,
    )
    model = FlaubertModel(config)
    
    # Should have language embeddings
    assert model.lang_embeddings is not None
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    langs = mnp.zeros((batch_size, seq_len), dtype=mindspore.int32)  # Language 0
    
    outputs = model(input_ids, langs=langs)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.emb_dim)
