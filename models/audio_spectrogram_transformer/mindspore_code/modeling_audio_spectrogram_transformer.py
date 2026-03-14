# Copyright 2022 MIT and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MindSpore Audio Spectrogram Transformer (AST) model."""

from collections.abc import Callable

from mindspore import nn, mint
from mindspore import Parameter

from .configuration_audio_spectrogram_transformer import ASTConfig
from .utils import (
    ACT2FN,
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutput,
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    SequenceClassifierOutput,
    auto_docstring,
    can_return_tuple,
    capture_outputs,
    eager_attention_forward,
    init,
    merge_with_config_defaults,
    logging,
    PreTrainedModel,
)

logger = logging.get_logger(__name__)


class ASTEmbeddings(nn.Cell):
    """
    Construct the CLS token, position and patch embeddings.
    """

    def __init__(self, config: ASTConfig) -> None:
        super().__init__()

        self.cls_token = Parameter(mint.zeros((1, 1, config.hidden_size)), name="cls_token")
        self.distillation_token = Parameter(mint.zeros((1, 1, config.hidden_size)), name="distillation_token")
        self.patch_embeddings = ASTPatchEmbeddings(config)

        frequency_out_dimension, time_out_dimension = self.get_shape(config)
        num_patches = frequency_out_dimension * time_out_dimension
        self.position_embeddings = Parameter(
            mint.zeros((1, num_patches + 2, config.hidden_size)), name="position_embeddings"
        )
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)
        self.config = config

    def get_shape(self, config):
        frequency_out_dimension = (config.num_mel_bins - config.patch_size) // config.frequency_stride + 1
        time_out_dimension = (config.max_length - config.patch_size) // config.time_stride + 1
        return frequency_out_dimension, time_out_dimension

    def construct(self, input_values):
        batch_size = input_values.shape[0]
        embeddings = self.patch_embeddings(input_values)

        cls_tokens = self.cls_token.broadcast_to((batch_size, 1, self.config.hidden_size))
        distillation_tokens = self.distillation_token.broadcast_to((batch_size, 1, self.config.hidden_size))
        embeddings = mint.cat((cls_tokens, distillation_tokens, embeddings), dim=1)
        embeddings = embeddings + self.position_embeddings
        embeddings = self.dropout(embeddings)

        return embeddings


class ASTPatchEmbeddings(nn.Cell):
    """
    This class turns `input_values` into the initial `hidden_states` (patch embeddings).
    """

    def __init__(self, config: ASTConfig):
        super().__init__()

        self.projection = mint.nn.Conv2d(
            1,
            config.hidden_size,
            kernel_size=(config.patch_size, config.patch_size),
            stride=(config.frequency_stride, config.time_stride),
        )

    def construct(self, input_values):
        input_values = input_values.unsqueeze(1)
        input_values = input_values.transpose(0, 1, 3, 2)
        out = self.projection(input_values)
        embeddings = out.reshape(out.shape[0], out.shape[1], -1).transpose(0, 2, 1)
        return embeddings


class ASTSelfAttention(nn.Cell):
    def __init__(self, config: ASTConfig):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(config, "embedding_size"):
            raise ValueError(
                f"The hidden size {config.hidden_size} is not a multiple of the number of attention "
                f"heads {config.num_attention_heads}."
            )

        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.dropout_prob = config.attention_probs_dropout_prob
        self.scaling = self.attention_head_size**-0.5
        self.is_causal = False

        self.query = mint.nn.Linear(config.hidden_size, self.all_head_size, bias=config.qkv_bias)
        self.key = mint.nn.Linear(config.hidden_size, self.all_head_size, bias=config.qkv_bias)
        self.value = mint.nn.Linear(config.hidden_size, self.all_head_size, bias=config.qkv_bias)

    def construct(self, hidden_states):
        batch_size = hidden_states.shape[0]
        new_shape = batch_size, -1, self.num_attention_heads, self.attention_head_size

        key_layer = self.key(hidden_states).reshape(new_shape).transpose(0, 2, 1, 3)
        value_layer = self.value(hidden_states).reshape(new_shape).transpose(0, 2, 1, 3)
        query_layer = self.query(hidden_states).reshape(new_shape).transpose(0, 2, 1, 3)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        context_layer, attention_probs = attention_interface(
            self,
            query_layer,
            key_layer,
            value_layer,
            None,
            is_causal=self.is_causal,
            scaling=self.scaling,
            dropout=0.0 if not self.training else self.dropout_prob,
        )

        new_context_layer_shape = context_layer.shape[:-2] + (self.all_head_size,)
        context_layer = context_layer.reshape(new_context_layer_shape)

        return context_layer, attention_probs


class ASTSelfOutput(nn.Cell):
    def __init__(self, config: ASTConfig):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states


class ASTAttention(nn.Cell):
    def __init__(self, config: ASTConfig):
        super().__init__()
        self.attention = ASTSelfAttention(config)
        self.output = ASTSelfOutput(config)

    def construct(self, hidden_states):
        self_attn_output, _ = self.attention(hidden_states)
        output = self.output(self_attn_output, hidden_states)
        return output


class ASTIntermediate(nn.Cell):
    def __init__(self, config: ASTConfig):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.intermediate_size)
        if isinstance(config.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[config.hidden_act]
        else:
            self.intermediate_act_fn = config.hidden_act

    def construct(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class ASTOutput(nn.Cell):
    def __init__(self, config: ASTConfig):
        super().__init__()
        self.dense = mint.nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = hidden_states + input_tensor
        return hidden_states


class ASTLayer(GradientCheckpointingLayer):
    """This corresponds to the Block class in the timm implementation."""

    def __init__(self, config: ASTConfig):
        super().__init__()
        self.chunk_size_feed_forward = config.chunk_size_feed_forward
        self.seq_len_dim = 1
        self.attention = ASTAttention(config)
        self.intermediate = ASTIntermediate(config)
        self.output = ASTOutput(config)
        self.layernorm_before = mint.nn.LayerNorm([config.hidden_size], eps=config.layer_norm_eps)
        self.layernorm_after = mint.nn.LayerNorm([config.hidden_size], eps=config.layer_norm_eps)

    def construct(self, hidden_states):
        hidden_states_norm = self.layernorm_before(hidden_states)
        attention_output = self.attention(hidden_states_norm)

        hidden_states = attention_output + hidden_states

        layer_output = self.layernorm_after(hidden_states)
        layer_output = self.intermediate(layer_output)
        layer_output = self.output(layer_output, hidden_states)

        return layer_output


class ASTEncoder(nn.Cell):
    def __init__(self, config: ASTConfig):
        super().__init__()
        self.config = config
        self.layer = nn.CellList([ASTLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = False

    def construct(self, hidden_states):
        for i, layer_module in enumerate(self.layer):
            hidden_states = layer_module(hidden_states)

        return BaseModelOutput(last_hidden_state=hidden_states)


@auto_docstring
class ASTPreTrainedModel(PreTrainedModel):
    config_class = ASTConfig
    base_model_prefix = "audio_spectrogram_transformer"
    main_input_name = "input_values"

    def post_init(self):
        for _, cell in self.cells_and_names():
            self._init_weights(cell)

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, (mint.nn.Linear, mint.nn.Conv2d)):
            init.trunc_normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if hasattr(module, "bias") and module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, mint.nn.LayerNorm):
            init.zeros_(module.bias)
            init.ones_(module.weight)
        elif isinstance(module, ASTEmbeddings):
            init.zeros_(module.cls_token)
            init.zeros_(module.position_embeddings)
            init.zeros_(module.distillation_token)


@auto_docstring
class ASTModel(ASTPreTrainedModel):
    def __init__(self, config: ASTConfig) -> None:
        super().__init__(config)
        self.config = config

        self.embeddings = ASTEmbeddings(config)
        self.encoder = ASTEncoder(config)

        self.layernorm = mint.nn.LayerNorm([config.hidden_size], eps=config.layer_norm_eps)

        self.post_init()

    def get_input_embeddings(self) -> ASTPatchEmbeddings:
        return self.embeddings.patch_embeddings

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def construct(
        self,
        input_values=None,
        **kwargs,
    ) -> BaseModelOutputWithPooling:
        if input_values is None:
            raise ValueError("You have to specify input_values")

        embedding_output = self.embeddings(input_values)

        encoder_outputs: BaseModelOutput = self.encoder(embedding_output)
        sequence_output = encoder_outputs.last_hidden_state
        sequence_output = self.layernorm(sequence_output)

        pooled_output = (sequence_output[:, 0] + sequence_output[:, 1]) / 2

        return BaseModelOutputWithPooling(last_hidden_state=sequence_output, pooler_output=pooled_output)


class _Identity(nn.Cell):
    def construct(self, x):
        return x


class ASTMLPHead(nn.Cell):
    def __init__(self, config: ASTConfig):
        super().__init__()
        self.layernorm = mint.nn.LayerNorm([config.hidden_size], eps=config.layer_norm_eps)
        self.dense = (
            mint.nn.Linear(config.hidden_size, config.num_labels) if config.num_labels > 0 else _Identity()
        )

    def construct(self, hidden_state):
        hidden_state = self.layernorm(hidden_state)
        hidden_state = self.dense(hidden_state)
        return hidden_state


@auto_docstring
class ASTForAudioClassification(ASTPreTrainedModel):
    """
    Audio Spectrogram Transformer model with an audio classification head on top.
    """

    def __init__(self, config: ASTConfig) -> None:
        super().__init__(config)

        self.num_labels = config.num_labels
        self.audio_spectrogram_transformer = ASTModel(config)

        self.classifier = ASTMLPHead(config)

        self.post_init()

    @can_return_tuple
    @auto_docstring
    def construct(
        self,
        input_values=None,
        labels=None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        if input_values is None:
            raise ValueError("You have to specify input_values")

        outputs: BaseModelOutputWithPooling = self.audio_spectrogram_transformer(input_values, **kwargs)

        pooled_output = outputs.pooler_output
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss = self.loss_function(labels, logits, self.config, **kwargs)

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = ["ASTForAudioClassification", "ASTModel", "ASTPreTrainedModel"]
