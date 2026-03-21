"""Consistency tests between PyTorch and MindSpore CamemBERT implementations."""

import sys
import os
import pytest
import numpy as np

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

# Check availability
pytorch_available = False
try:
    import torch
    pytorch_available = True
except ImportError:
    pass

mindspore_available = False
try:
    import mindspore
    from mindspore import Tensor, context
    from mindspore import dtype as mstype
    mindspore_available = True
except ImportError:
    pass

# Import models if available
if pytorch_available:
    from configuration_camembert import CamembertConfig as TorchConfig
    from modeling_camembert import CamembertModel as TorchModel
    from modeling_camembert import CamembertForMaskedLM as TorchForMaskedLM
    from modeling_camembert import CamembertForSequenceClassification as TorchForSequenceClassification

if mindspore_available:
    from configuration_camembert import CamembertConfig as MSConfig
    from modeling_camembert import CamembertModel as MSModel
    from modeling_camembert import CamembertForMaskedLM as MSForMaskedLM
    from modeling_camembert import CamembertForSequenceClassification as MSForSequenceClassification
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


def skip_if_not_both_available(func):
    """Skip test if either PyTorch or MindSpore is not available."""
    return pytest.mark.skipif(
        not (pytorch_available and mindspore_available),
        reason="Both PyTorch and MindSpore are required for this test"
    )(func)


def copy_weights(torch_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model."""
    # Get PyTorch state dict
    torch_state_dict = torch_model.state_dict()

    # Map weights to MindSpore
    ms_params = ms_model.get_parameters()
    ms_param_dict = {p.name: p for p in ms_params}

    for name, param in torch_state_dict.items():
        # Convert PyTorch name format to MindSpore format
        # PyTorch: embeddings.word_embeddings.weight
        # MS: embeddings.word_embeddings.embedding_table
        ms_name = name.replace(".weight", "").replace(".bias", "")

        if name.endswith(".weight"):
            if "embeddings" in name and "embedding_table" in ms_param_dict:
                ms_name = name.replace(".weight", ".embedding_table")
            elif ms_name + ".weight" in [p.name for p in ms_params]:
                ms_name = name
            else:
                # Try to find matching parameter
                matching = [p.name for p in ms_params if ms_name in p.name or name in p.name]
                if matching:
                    ms_name = matching[0]

        # Try to find the parameter
        target_param = None
        if ms_name in ms_param_dict:
            target_param = ms_param_dict[ms_name]
        elif name in ms_param_dict:
            target_param = ms_param_dict[name]
        else:
            # Try alternative names
            alt_name = name.replace(".weight", ".embedding_table")
            if alt_name in ms_param_dict:
                target_param = ms_param_dict[alt_name]

        if target_param is not None:
            # Convert PyTorch tensor to MindSpore tensor
            data = param.detach().cpu().numpy()

            # Handle shape mismatches (e.g., embedding_table vs weight transpose)
            if target_param.data.shape != data.shape:
                if len(data.shape) == 2:
                    data = data.T

            try:
                target_param.set_data(Tensor(data, target_param.data.dtype))
            except Exception as e:
                print(f"Failed to copy {name} -> {target_param.name}: {e}")


@pytest.mark.consistency
class TestCamembertModelConsistency:
    """Consistency tests for CamembertModel."""

    @skip_if_not_both_available
    def test_model_forward_consistency(self):
        """Test that PyTorch and MindSpore models produce similar outputs."""
        config_dict = {
            "vocab_size": 1000,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 512,
            "hidden_dropout_prob": 0.0,
            "attention_probs_dropout_prob": 0.0,
        }

        # Create configs
        torch_config = TorchConfig(**config_dict)
        ms_config = MSConfig(**config_dict)

        # Create models
        torch_model = TorchModel(torch_config)
        ms_model = MSModel(ms_config)

        # Copy weights
        copy_weights(torch_model, ms_model)

        # Set to eval mode
        torch_model.eval()

        # Create input
        batch_size = 2
        seq_length = 16
        torch_input_ids = torch.randint(0, config_dict["vocab_size"], (batch_size, seq_length))

        # PyTorch forward
        with torch.no_grad():
            torch_output = torch_model(torch_input_ids)
        torch_hidden = torch_output.last_hidden_state.numpy()

        # MindSpore forward
        ms_input_ids = Tensor(torch_input_ids.numpy(), mstype.int32)
        ms_output = ms_model(ms_input_ids)
        ms_hidden = ms_output.last_hidden_state.asnumpy()

        # Compare outputs (allow for small numerical differences)
        max_diff = np.max(np.abs(torch_hidden - ms_hidden))
        mean_diff = np.mean(np.abs(torch_hidden - ms_hidden))

        print(f"Max difference: {max_diff:.6e}")
        print(f"Mean difference: {mean_diff:.6e}")

        # Assert differences are within tolerance
        assert max_diff < 1e-4, f"Max difference {max_diff} is too large"
        assert mean_diff < 1e-5, f"Mean difference {mean_diff} is too large"

    @skip_if_not_both_available
    def test_embeddings_consistency(self):
        """Test embeddings layer consistency."""
        config_dict = {
            "vocab_size": 100,
            "hidden_size": 64,
            "max_position_embeddings": 128,
            "type_vocab_size": 2,
            "hidden_dropout_prob": 0.0,
        }

        from modeling_camembert import CamembertEmbeddings as TorchEmbeddings
        from modeling_camembert import CamembertEmbeddings as MSEmbeddings

        torch_config = TorchConfig(**config_dict)
        ms_config = MSConfig(**config_dict)

        torch_embeddings = TorchEmbeddings(torch_config)
        ms_embeddings = MSEmbeddings(ms_config)

        # Copy weights manually
        torch_embeddings.word_embeddings.weight.data.normal_(mean=0.0, std=0.02)
        ms_embeddings.word_embeddings.embedding_table.set_data(
            Tensor(torch_embeddings.word_embeddings.weight.detach().numpy(), mstype.float32)
        )

        torch_embeddings.eval()

        # Test forward
        batch_size = 2
        seq_length = 10
        torch_input = torch.randint(0, config_dict["vocab_size"], (batch_size, seq_length))

        with torch.no_grad():
            torch_output = torch_embeddings(torch_input)
        ms_input = Tensor(torch_input.numpy(), mstype.int32)
        ms_output = ms_embeddings(ms_input)

        torch_out = torch_output.numpy()
        ms_out = ms_output.asnumpy()

        max_diff = np.max(np.abs(torch_out - ms_out))
        print(f"Embeddings max difference: {max_diff:.6e}")

        assert max_diff < 1e-4


@pytest.mark.consistency
class TestCamembertMaskedLMConsistency:
    """Consistency tests for CamembertForMaskedLM."""

    @skip_if_not_both_available
    def test_masked_lm_consistency(self):
        """Test that MaskedLM models produce similar outputs."""
        config_dict = {
            "vocab_size": 1000,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 512,
            "hidden_dropout_prob": 0.0,
            "attention_probs_dropout_prob": 0.0,
        }

        torch_config = TorchConfig(**config_dict)
        ms_config = MSConfig(**config_dict)

        torch_model = TorchForMaskedLM(torch_config)
        ms_model = MSForMaskedLM(ms_config)

        copy_weights(torch_model, ms_model)
        torch_model.eval()

        batch_size = 2
        seq_length = 16
        torch_input_ids = torch.randint(0, config_dict["vocab_size"], (batch_size, seq_length))

        with torch.no_grad():
            torch_output = torch_model(torch_input_ids)
        torch_logits = torch_output.logits.numpy()

        ms_input_ids = Tensor(torch_input_ids.numpy(), mstype.int32)
        ms_output = ms_model(ms_input_ids)
        ms_logits = ms_output.logits.asnumpy()

        max_diff = np.max(np.abs(torch_logits - ms_logits))
        mean_diff = np.mean(np.abs(torch_logits - ms_logits))

        print(f"MaskedLM max difference: {max_diff:.6e}")
        print(f"MaskedLM mean difference: {mean_diff:.6e}")

        assert max_diff < 1e-3, f"Max difference {max_diff} is too large"
        assert mean_diff < 1e-4, f"Mean difference {mean_diff} is too large"


@pytest.mark.consistency
class TestCamembertSequenceClassificationConsistency:
    """Consistency tests for CamembertForSequenceClassification."""

    @skip_if_not_both_available
    def test_sequence_classification_consistency(self):
        """Test that sequence classification models produce similar outputs."""
        config_dict = {
            "vocab_size": 1000,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 512,
            "num_labels": 3,
            "hidden_dropout_prob": 0.0,
            "attention_probs_dropout_prob": 0.0,
        }

        torch_config = TorchConfig(**config_dict)
        ms_config = MSConfig(**config_dict)

        torch_model = TorchForSequenceClassification(torch_config)
        ms_model = MSForSequenceClassification(ms_config)

        copy_weights(torch_model, ms_model)
        torch_model.eval()

        batch_size = 2
        seq_length = 16
        torch_input_ids = torch.randint(0, config_dict["vocab_size"], (batch_size, seq_length))

        with torch.no_grad():
            torch_output = torch_model(torch_input_ids)
        torch_logits = torch_output.logits.numpy()

        ms_input_ids = Tensor(torch_input_ids.numpy(), mstype.int32)
        ms_output = ms_model(ms_input_ids)
        ms_logits = ms_output.logits.asnumpy()

        max_diff = np.max(np.abs(torch_logits - ms_logits))
        mean_diff = np.mean(np.abs(torch_logits - ms_logits))

        print(f"SequenceClassification max difference: {max_diff:.6e}")
        print(f"SequenceClassification mean difference: {mean_diff:.6e}")

        assert max_diff < 1e-3, f"Max difference {max_diff} is too large"
        assert mean_diff < 1e-4, f"Mean difference {mean_diff} is too large"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
