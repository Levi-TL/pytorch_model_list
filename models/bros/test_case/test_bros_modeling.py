"""Bros modeling tests (includes config tests)"""
import sys
import os
import pytest
import torch

# Get absolute path to decoupling_code
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
decoupling_dir = os.path.join(base_dir, 'decoupling_code')

# Manually load utils module from decoupling_code
import importlib.util
spec = importlib.util.spec_from_file_location("bros_utils", os.path.join(decoupling_dir, 'utils.py'))
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)

# Manually load configuration and modeling
spec_cfg = importlib.util.spec_from_file_location("bros_configuration", os.path.join(decoupling_dir, 'configuration_bros.py'))
configuration_bros = importlib.util.module_from_spec(spec_cfg)
spec_cfg.loader.exec_module(configuration_bros)

spec_model = importlib.util.spec_from_file_location("bros_modeling", os.path.join(decoupling_dir, 'modeling_bros.py'))
modeling_bros = importlib.util.module_from_spec(spec_model)
spec_model.loader.exec_module(modeling_bros)

BrosConfig = configuration_bros.BrosConfig
BrosModel = modeling_bros.BrosModel
BrosForTokenClassification = modeling_bros.BrosForTokenClassification
BrosEmbeddings = modeling_bros.BrosEmbeddings
BrosLayer = modeling_bros.BrosLayer

# Config Tests
@pytest.mark.pytorch
def test_bros_config_default():
    """Test BrosConfig defaults"""
    config = BrosConfig()
    assert config.vocab_size == 30522
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 12
    assert config.dim_bbox == 8
    assert config.bbox_scale == 100.0

@pytest.mark.pytorch
def test_bros_config_custom():
    """Test custom config values"""
    config = BrosConfig(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=6,
    )
    assert config.vocab_size == 1000
    assert config.hidden_size == 256
    assert config.num_hidden_layers == 6

@pytest.mark.pytorch
def test_bros_config_save_load(tmp_path):
    """Test config save and load"""
    config = BrosConfig(hidden_size=512, num_hidden_layers=4)
    save_dir = tmp_path / "bros_config"
    config.save_pretrained(save_dir)
    
    loaded = BrosConfig.from_pretrained(save_dir)
    assert loaded.hidden_size == 512
    assert loaded.num_hidden_layers == 4

# Modeling Tests
@pytest.fixture
def small_config():
    """Small config for testing"""
    return BrosConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        max_position_embeddings=64,
    )

@pytest.mark.pytorch
def test_bros_model_forward(small_config):
    """Test BrosModel forward pass"""
    model = BrosModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_bros_embeddings(small_config):
    """Test BrosEmbeddings"""
    embeddings = BrosEmbeddings(small_config)
    embeddings.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        output = embeddings(input_ids)
    
    assert output.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_bros_layer(small_config):
    """Test BrosLayer"""
    layer = BrosLayer(small_config)
    layer.eval()
    
    batch_size, seq_len = 2, 8
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    with torch.no_grad():
        output = layer(hidden_states)
    
    assert output.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_bros_token_classification(small_config):
    """Test BrosForTokenClassification"""
    config = BrosConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        max_position_embeddings=64,
    )
    config.num_labels = 8  # Add num_labels for classification
    model = BrosForTokenClassification(config)
    model.eval()
    
    batch_size, seq_len = 1, 5
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        logits = model(input_ids)
    
    assert logits.shape[0] == batch_size
    assert logits.shape[1] == seq_len
