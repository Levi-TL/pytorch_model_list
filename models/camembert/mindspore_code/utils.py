"""
Utilities for CamemBERT MindSpore implementation.
Provides PreTrainedConfig, PreTrainedModel, and other base classes.
"""

from typing import Optional, Tuple, Dict, Any
from mindspore import Tensor, nn, mint


class PreTrainedConfig:
    """Base configuration class for models."""

    model_type: str = ""

    def __init__(
        self,
        vocab_size: int = 30522,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        hidden_act: str = "gelu",
        hidden_dropout_prob: float = 0.1,
        attention_probs_dropout_prob: float = 0.1,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
        pad_token_id: int = 1,
        bos_token_id: int = 0,
        eos_token_id: int = 2,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.type_vocab_size = type_vocab_size
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

        # Additional attributes from kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        output = {}
        for key, value in self.__dict__.items():
            output[key] = value
        return output

    def to_json_string(self) -> str:
        """Convert configuration to JSON string."""
        import json

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


class PreTrainedModel(nn.Cell):
    """Base class for all models."""

    config_class = PreTrainedConfig
    base_model_prefix = ""

    def __init__(self, config: PreTrainedConfig):
        super().__init__()
        self.config = config

    def post_init(self):
        """Initialize weights after model construction."""
        pass

    def get_input_embeddings(self):
        """Get input embeddings."""
        base_model = getattr(self, self.base_model_prefix, self)
        if base_model is not self:
            return base_model.get_input_embeddings()
        raise NotImplementedError

    def set_input_embeddings(self, value):
        """Set input embeddings."""
        base_model = getattr(self, self.base_model_prefix, self)
        if base_model is not self:
            return base_model.set_input_embeddings(value)
        raise NotImplementedError


# Activation functions
def gelu(x):
    """GELU activation function."""
    return mint.nn.functional.gelu(x)


def relu(x):
    """ReLU activation function."""
    return mint.nn.functional.relu(x)


def silu(x):
    """SiLU activation function."""
    return mint.nn.functional.silu(x)


def tanh(x):
    """Tanh activation function."""
    return mint.tanh(x)


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "tanh": tanh,
}


# Simple Model Output classes for return values
class BaseModelOutput:
    """Base model output."""

    def __init__(
        self,
        last_hidden_state: Tensor,
        hidden_states: Optional[Tuple[Tensor, ...]] = None,
        attentions: Optional[Tuple[Tensor, ...]] = None,
    ):
        self.last_hidden_state = last_hidden_state
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutputWithPooling:
    """Base model output with pooling."""

    def __init__(
        self,
        last_hidden_state: Tensor,
        pooler_output: Optional[Tensor] = None,
        hidden_states: Optional[Tuple[Tensor, ...]] = None,
        attentions: Optional[Tuple[Tensor, ...]] = None,
    ):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class MaskedLMOutput:
    """Masked language modeling output."""

    def __init__(
        self,
        loss: Optional[Tensor] = None,
        logits: Tensor = None,
        hidden_states: Optional[Tuple[Tensor, ...]] = None,
        attentions: Optional[Tuple[Tensor, ...]] = None,
    ):
        self.loss = loss
        self.logits = logits
        self.hidden_states = hidden_states
        self.attentions = attentions


class SequenceClassifierOutput:
    """Sequence classification output."""

    def __init__(
        self,
        loss: Optional[Tensor] = None,
        logits: Tensor = None,
        hidden_states: Optional[Tuple[Tensor, ...]] = None,
        attentions: Optional[Tuple[Tensor, ...]] = None,
    ):
        self.loss = loss
        self.logits = logits
        self.hidden_states = hidden_states
        self.attentions = attentions


class TokenClassifierOutput:
    """Token classification output."""

    def __init__(
        self,
        loss: Optional[Tensor] = None,
        logits: Tensor = None,
        hidden_states: Optional[Tuple[Tensor, ...]] = None,
        attentions: Optional[Tuple[Tensor, ...]] = None,
    ):
        self.loss = loss
        self.logits = logits
        self.hidden_states = hidden_states
        self.attentions = attentions


class QuestionAnsweringModelOutput:
    """Question answering output."""

    def __init__(
        self,
        loss: Optional[Tensor] = None,
        start_logits: Tensor = None,
        end_logits: Tensor = None,
        hidden_states: Optional[Tuple[Tensor, ...]] = None,
        attentions: Optional[Tuple[Tensor, ...]] = None,
    ):
        self.loss = loss
        self.start_logits = start_logits
        self.end_logits = end_logits
        self.hidden_states = hidden_states
        self.attentions = attentions


class MultipleChoiceModelOutput:
    """Multiple choice output."""

    def __init__(
        self,
        loss: Optional[Tensor] = None,
        logits: Tensor = None,
        hidden_states: Optional[Tuple[Tensor, ...]] = None,
        attentions: Optional[Tuple[Tensor, ...]] = None,
    ):
        self.loss = loss
        self.logits = logits
        self.hidden_states = hidden_states
        self.attentions = attentions
