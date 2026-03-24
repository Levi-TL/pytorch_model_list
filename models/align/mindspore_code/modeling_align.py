# Copyright 2023 The Google Research Team Authors and The HuggingFace Team. All rights reserved.
# MindSpore ALIGN model (converted from PyTorch decoupled)

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mindspore
from mindspore import nn, mint, Parameter
import mindspore.mint as mint

from .utils import (
    ACT2FN,
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutput,
    BaseModelOutputWithNoAttention,
    BaseModelOutputWithPooling,
    BaseModelOutputWithPoolingAndNoAttention,
    GradientCheckpointingLayer,
    ModelOutput,
    PreTrainedModel,
    TransformersKwargs,
    Unpack,
    apply_chunking_to_forward,
    auto_docstring,
    can_return_tuple,
    init,
    logging,
)
from .configuration_align import AlignConfig, AlignTextConfig, AlignVisionConfig


logger = logging.get_logger(__name__)


def eager_attention_forward(
    module: nn.Cell,
    query: mint.Tensor,
    key: mint.Tensor,
    value: mint.Tensor,
    attention_mask: mint.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    attn_weights = mint.matmul(query, key.transpose(0, 1, 3, 2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.softmax(attn_weights, dim=-1)
    attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout)
    attn_output = mint.matmul(attn_weights, value)
    attn_output = attn_output.transpose(0, 2, 1, 3)
    return attn_output, attn_weights


@dataclass
class AlignVisionModelOutput(ModelOutput):
    image_embeds: Any | None = None
    last_hidden_state: Any | None = None
    hidden_states: tuple | None = None


@dataclass
class AlignTextModelOutput(ModelOutput):
    text_embeds: Any | None = None
    last_hidden_state: Any | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None


@dataclass
class AlignOutput(ModelOutput):
    loss: Any | None = None
    logits_per_image: Any | None = None
    logits_per_text: Any | None = None
    text_embeds: Any | None = None
    image_embeds: Any | None = None
    text_model_output: BaseModelOutputWithPooling = None
    vision_model_output: BaseModelOutputWithPoolingAndNoAttention = None

    def to_tuple(self) -> tuple:
        return tuple(
            self[k] if k not in ["text_model_output", "vision_model_output"] else getattr(self, k).to_tuple()
            for k in self.keys()
        )


def contrastive_loss(logits: mint.Tensor) -> mint.Tensor:
    return mint.nn.functional.cross_entropy(
        logits, mint.arange(logits.shape[0], dtype=mindspore.int32), label_smoothing=0.1
    )


def align_loss(similarity: mint.Tensor) -> mint.Tensor:
    caption_loss = contrastive_loss(similarity)
    image_loss = contrastive_loss(similarity.T)
    return (caption_loss + image_loss) / 2.0


def round_filters(config: AlignVisionConfig, num_channels: int):
    divisor = config.depth_divisor
    num_channels *= config.width_coefficient
    new_dim = max(divisor, int(num_channels + divisor / 2) // divisor * divisor)
    if new_dim < 0.9 * num_channels:
        new_dim += divisor
    return int(new_dim)


def correct_pad(kernel_size, adjust: bool = True):
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    correct = (kernel_size[0] // 2, kernel_size[1] // 2)
    if adjust:
        return (correct[1] - 1, correct[1], correct[0] - 1, correct[0])
    return (correct[1], correct[1], correct[0], correct[0])


class AlignVisionEmbeddings(nn.Cell):
    def __init__(self, config: AlignVisionConfig):
        super().__init__()
        self.out_dim = round_filters(config, 32)
        self.padding = mint.nn.ZeroPad2d(padding=(0, 1, 0, 1))
        self.convolution = mint.nn.Conv2d(
            config.num_channels, self.out_dim, kernel_size=3, stride=2, padding="valid", bias=False
        )
        self.batchnorm = mint.nn.BatchNorm2d(
            self.out_dim, eps=config.batch_norm_eps, momentum=config.batch_norm_momentum
        )
        self.activation = ACT2FN[config.hidden_act]

    def construct(self, pixel_values: mint.Tensor) -> mint.Tensor:
        features = self.padding(pixel_values)
        features = self.convolution(features)
        features = self.batchnorm(features)
        features = self.activation(features)
        return features


class AlignVisionDepthwiseConv2d(mint.nn.Conv2d):
    def __init__(
        self,
        in_channels,
        depth_multiplier=1,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        bias=True,
        padding_mode="zeros",
    ):
        out_channels = in_channels * depth_multiplier
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
            padding_mode=padding_mode,
        )


class AlignVisionExpansionLayer(nn.Cell):
    def __init__(self, config: AlignVisionConfig, in_dim: int, out_dim: int, stride: int):
        super().__init__()
        self.expand_conv = mint.nn.Conv2d(
            in_channels=in_dim, out_channels=out_dim, kernel_size=1, padding="same", bias=False
        )
        self.expand_bn = mint.nn.BatchNorm2d(num_features=out_dim, eps=config.batch_norm_eps)
        self.expand_act = ACT2FN[config.hidden_act]

    def construct(self, hidden_states: mint.Tensor) -> mint.Tensor:
        hidden_states = self.expand_conv(hidden_states)
        hidden_states = self.expand_bn(hidden_states)
        hidden_states = self.expand_act(hidden_states)
        return hidden_states


class AlignVisionDepthwiseLayer(nn.Cell):
    def __init__(
        self, config: AlignVisionConfig, in_dim: int, stride: int, kernel_size: int, adjust_padding: bool
    ):
        super().__init__()
        self.stride = stride
        conv_pad = "valid" if self.stride == 2 else "same"
        padding = correct_pad(kernel_size, adjust=adjust_padding)
        self.depthwise_conv_pad = mint.nn.ZeroPad2d(padding=padding)
        self.depthwise_conv = AlignVisionDepthwiseConv2d(
            in_dim, kernel_size=kernel_size, stride=stride, padding=conv_pad, bias=False
        )
        self.depthwise_norm = mint.nn.BatchNorm2d(
            num_features=in_dim,
            eps=config.batch_norm_eps,
            momentum=config.batch_norm_momentum,
        )
        self.depthwise_act = ACT2FN[config.hidden_act]

    def construct(self, hidden_states: mint.Tensor) -> mint.Tensor:
        if self.stride == 2:
            hidden_states = self.depthwise_conv_pad(hidden_states)
        hidden_states = self.depthwise_conv(hidden_states)
        hidden_states = self.depthwise_norm(hidden_states)
        hidden_states = self.depthwise_act(hidden_states)
        return hidden_states


class AlignVisionSqueezeExciteLayer(nn.Cell):
    def __init__(
        self, config: AlignVisionConfig, in_dim: int, expand_dim: int, expand: bool = False
    ):
        super().__init__()
        self.dim = expand_dim if expand else in_dim
        self.dim_se = max(1, int(in_dim * config.squeeze_expansion_ratio))
        self.squeeze = mint.nn.AdaptiveAvgPool2d(output_size=1)
        self.reduce = mint.nn.Conv2d(
            in_channels=self.dim, out_channels=self.dim_se, kernel_size=1, padding="same"
        )
        self.expand_conv = mint.nn.Conv2d(
            in_channels=self.dim_se, out_channels=self.dim, kernel_size=1, padding="same"
        )
        self.act_reduce = ACT2FN[config.hidden_act]
        self.act_expand = mint.nn.Sigmoid()

    def construct(self, hidden_states: mint.Tensor) -> mint.Tensor:
        inputs = hidden_states
        hidden_states = self.squeeze(hidden_states)
        hidden_states = self.reduce(hidden_states)
        hidden_states = self.act_reduce(hidden_states)
        hidden_states = self.expand_conv(hidden_states)
        hidden_states = self.act_expand(hidden_states)
        hidden_states = mint.mul(inputs, hidden_states)
        return hidden_states


class AlignVisionFinalBlockLayer(nn.Cell):
    def __init__(
        self,
        config: AlignVisionConfig,
        in_dim: int,
        out_dim: int,
        stride: int,
        drop_rate: float,
        id_skip: bool,
    ):
        super().__init__()
        self.apply_dropout = stride == 1 and not id_skip
        self.project_conv = mint.nn.Conv2d(
            in_channels=in_dim, out_channels=out_dim, kernel_size=1, padding="same", bias=False
        )
        self.project_bn = mint.nn.BatchNorm2d(
            num_features=out_dim,
            eps=config.batch_norm_eps,
            momentum=config.batch_norm_momentum,
        )
        self.dropout = mint.nn.Dropout(p=drop_rate)

    def construct(
        self, embeddings: mint.Tensor, hidden_states: mint.Tensor
    ) -> mint.Tensor:
        hidden_states = self.project_conv(hidden_states)
        hidden_states = self.project_bn(hidden_states)
        if self.apply_dropout:
            hidden_states = self.dropout(hidden_states)
            hidden_states = hidden_states + embeddings
        return hidden_states


class AlignVisionBlock(nn.Cell):
    def __init__(
        self,
        config: AlignVisionConfig,
        in_dim: int,
        out_dim: int,
        stride: int,
        expand_ratio: int,
        kernel_size: int,
        drop_rate: float,
        id_skip: bool,
        adjust_padding: bool,
    ):
        super().__init__()
        self.expand_ratio = expand_ratio
        self.expand = self.expand_ratio != 1
        expand_in_dim = in_dim * expand_ratio
        if self.expand:
            self.expansion = AlignVisionExpansionLayer(
                config=config, in_dim=in_dim, out_dim=expand_in_dim, stride=stride
            )
        self.depthwise_conv = AlignVisionDepthwiseLayer(
            config=config,
            in_dim=expand_in_dim if self.expand else in_dim,
            stride=stride,
            kernel_size=kernel_size,
            adjust_padding=adjust_padding,
        )
        self.squeeze_excite = AlignVisionSqueezeExciteLayer(
            config=config,
            in_dim=in_dim,
            expand_dim=expand_in_dim,
            expand=self.expand,
        )
        self.projection = AlignVisionFinalBlockLayer(
            config=config,
            in_dim=expand_in_dim if self.expand else in_dim,
            out_dim=out_dim,
            stride=stride,
            drop_rate=drop_rate,
            id_skip=id_skip,
        )

    def construct(self, hidden_states: mint.Tensor) -> mint.Tensor:
        embeddings = hidden_states
        if self.expand_ratio != 1:
            hidden_states = self.expansion(hidden_states)
        hidden_states = self.depthwise_conv(hidden_states)
        hidden_states = self.squeeze_excite(hidden_states)
        hidden_states = self.projection(embeddings, hidden_states)
        return hidden_states


class AlignVisionEncoder(nn.Cell):
    def __init__(self, config: AlignVisionConfig):
        super().__init__()
        self.depth_coefficient = config.depth_coefficient

        def round_repeats(repeats):
            return int(math.ceil(self.depth_coefficient * repeats))

        num_blocks = sum(round_repeats(n) for n in config.num_block_repeats)
        curr_block_num = 0
        blocks = []
        for i in range(len(config.in_channels)):
            in_dim = round_filters(config, config.in_channels[i])
            out_dim = round_filters(config, config.out_channels[i])
            stride = config.strides[i]
            kernel_size = config.kernel_sizes[i]
            expand_ratio = config.expand_ratios[i]
            for j in range(round_repeats(config.num_block_repeats[i])):
                id_skip = j == 0
                stride = 1 if j > 0 else stride
                in_dim = out_dim if j > 0 else in_dim
                adjust_padding = curr_block_num not in config.depthwise_padding
                drop_rate = config.drop_connect_rate * curr_block_num / num_blocks
                block = AlignVisionBlock(
                    config=config,
                    in_dim=in_dim,
                    out_dim=out_dim,
                    stride=stride,
                    kernel_size=kernel_size,
                    expand_ratio=expand_ratio,
                    drop_rate=drop_rate,
                    id_skip=id_skip,
                    adjust_padding=adjust_padding,
                )
                blocks.append(block)
                curr_block_num += 1
        self.blocks = nn.CellList(blocks)

    def construct(
        self,
        hidden_states: mint.Tensor,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ):
        all_hidden_states = (hidden_states,) if output_hidden_states else None
        for block in self.blocks:
            hidden_states = block(hidden_states)
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
        if not return_dict:
            return tuple(v for v in [hidden_states, all_hidden_states] if v is not None)
        return BaseModelOutputWithNoAttention(
            last_hidden_state=hidden_states, hidden_states=all_hidden_states
        )


class AlignTextEmbeddings(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = mint.nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.position_embeddings = mint.nn.Embedding(
            config.max_position_embeddings, config.hidden_size
        )
        self.token_type_embeddings = mint.nn.Embedding(
            config.type_vocab_size, config.hidden_size
        )
        self.LayerNorm = mint.nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)
        position_ids = mint.arange(
            config.max_position_embeddings, dtype=mindspore.int32
        ).reshape(1, -1)
        self.position_ids = Parameter(position_ids, requires_grad=False)
        token_type_ids = mint.zeros(
            self.position_ids.shape, dtype=mindspore.int32
        )
        self.token_type_ids = Parameter(token_type_ids, requires_grad=False)

    def construct(
        self,
        input_ids: mint.Tensor | None = None,
        token_type_ids: mint.Tensor | None = None,
        position_ids: mint.Tensor | None = None,
        inputs_embeds: mint.Tensor | None = None,
    ) -> mint.Tensor:
        if input_ids is not None:
            input_shape = input_ids.shape
        else:
            input_shape = inputs_embeds.shape[:-1]
        seq_length = input_shape[1]
        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]
        if token_type_ids is None:
            if hasattr(self, "token_type_ids"):
                buffered_token_type_ids = self.token_type_ids[:, :seq_length]
                token_type_ids = mint.broadcast_to(
                    buffered_token_type_ids, (input_shape[0], seq_length)
                )
            else:
                token_type_ids = mint.zeros(input_shape, dtype=mindspore.int32)
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = inputs_embeds + token_type_embeddings
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = embeddings + position_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class AlignTextSelfAttention(nn.Cell):
    def __init__(self, config):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(
            config, "embedding_size"
        ):
            raise ValueError(
                f"The hidden size ({config.hidden_size}) is not a multiple of the number of attention "
                f"heads ({config.num_attention_heads})"
            )
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = mint.nn.Linear(config.hidden_size, self.all_head_size)
        self.key = mint.nn.Linear(config.hidden_size, self.all_head_size)
        self.value = mint.nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = mint.nn.Dropout(config.attention_probs_dropout_prob)
        self.attention_dropout = config.attention_probs_dropout_prob
        self.scaling = self.attention_head_size**-0.5

    def construct(
        self,
        hidden_states: mint.Tensor,
        attention_mask: mint.Tensor | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.attention_head_size)
        query_states = (
            self.query(hidden_states).reshape(hidden_shape).transpose(0, 2, 1, 3)
        )
        key_states = (
            self.key(hidden_states).reshape(hidden_shape).transpose(0, 2, 1, 3)
        )
        value_states = (
            self.value(hidden_states).reshape(hidden_shape).transpose(0, 2, 1, 3)
        )
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not getattr(self, "training", False) else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1)
        return (attn_output, attn_weights) if output_attentions else (attn_output,)


class AlignTextSelfOutput(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = mint.nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(
        self, hidden_states: mint.Tensor, input_tensor: mint.Tensor
    ) -> mint.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class AlignTextAttention(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.self = AlignTextSelfAttention(config)
        self.output = AlignTextSelfOutput(config)

    def construct(
        self,
        hidden_states: mint.Tensor,
        attention_mask: mint.Tensor | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple:
        self_outputs = self.self(
            hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            **kwargs,
        )
        attention_output = self.output(self_outputs[0], hidden_states)
        outputs = (attention_output,) + self_outputs[1:]
        return outputs


class AlignTextIntermediate(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act_fn = (
            ACT2FN[config.hidden_act]
            if isinstance(config.hidden_act, str)
            else config.hidden_act
        )

    def construct(self, hidden_states: mint.Tensor) -> mint.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class AlignTextOutput(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = mint.nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(
        self, hidden_states: mint.Tensor, input_tensor: mint.Tensor
    ) -> mint.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class AlignTextLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.chunk_size_feed_forward = getattr(config, "chunk_size_feed_forward", 0)
        self.seq_len_dim = 1
        self.attention = AlignTextAttention(config)
        self.intermediate = AlignTextIntermediate(config)
        self.output = AlignTextOutput(config)

    def construct(
        self,
        hidden_states: mint.Tensor,
        attention_mask: mint.Tensor | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple:
        self_attention_outputs = self.attention(
            hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            **kwargs,
        )
        attention_output = self_attention_outputs[0]
        outputs = self_attention_outputs[1:]
        layer_output = apply_chunking_to_forward(
            self.feed_forward_chunk,
            self.chunk_size_feed_forward,
            self.seq_len_dim,
            attention_output,
        )
        outputs = (layer_output,) + outputs
        return outputs

    def feed_forward_chunk(self, attention_output):
        intermediate_output = self.intermediate(attention_output)
        return self.output(intermediate_output, attention_output)


class AlignTextEncoder(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer = nn.CellList(
            [AlignTextLayer(config) for _ in range(config.num_hidden_layers)]
        )

    def construct(
        self,
        hidden_states: mint.Tensor,
        attention_mask: mint.Tensor | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs,
    ):
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None
        for layer_module in self.layer:
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
            layer_outputs = layer_module(
                hidden_states, attention_mask, output_attentions, **kwargs
            )
            hidden_states = layer_outputs[0]
            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
        )


class AlignTextPooler(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = mint.nn.Tanh()

    def construct(self, hidden_states: mint.Tensor) -> mint.Tensor:
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


class AlignPreTrainedModel(PreTrainedModel):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)

    def _init_weights(self, module: nn.Cell):
        std = self.config.initializer_range
        if isinstance(module, (mint.nn.Linear, mint.nn.Conv2d)):
            init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, AlignModel):
            init.xavier_uniform_(module.text_projection.weight)
            init.zeros_(module.text_projection.bias)
            init.constant_(module.temperature, self.config.temperature_init_value)
        elif isinstance(module, mint.nn.Embedding):
            init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None and not getattr(
                module.weight, "_is_hf_initialized", False
            ):
                init.zeros_(module.weight[module.padding_idx])
        if isinstance(module, (mint.nn.LayerNorm, mint.nn.BatchNorm2d)):
            init.zeros_(module.bias)
            init.ones_(module.weight)
            if getattr(module, "running_mean", None) is not None:
                init.zeros_(module.running_mean)
                init.ones_(module.running_var)
                if getattr(module, "num_batches_tracked", None) is not None:
                    init.zeros_(module.num_batches_tracked)
        elif isinstance(module, AlignTextEmbeddings):
            init.copy_(
                module.position_ids,
                mint.arange(module.position_ids.shape[-1], dtype=mindspore.int32).reshape(
                    1, -1
                ),
            )
            init.zeros_(module.token_type_ids)


class AlignTextModel(AlignPreTrainedModel):
    def __init__(self, config: AlignTextConfig, add_pooling_layer: bool = True):
        super().__init__(config)
        self.config = config
        self.embeddings = AlignTextEmbeddings(config)
        self.encoder = AlignTextEncoder(config)
        self.pooler = AlignTextPooler(config) if add_pooling_layer else None
        self._init_weights(self)

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def construct(
        self,
        input_ids: mint.Tensor | None = None,
        attention_mask: mint.Tensor | None = None,
        token_type_ids: mint.Tensor | None = None,
        position_ids: mint.Tensor | None = None,
        inputs_embeds: mint.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ):
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else getattr(self.config, "output_attentions", False)
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else getattr(self.config, "output_hidden_states", False)
        )
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "use_return_dict", True)
        )

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time"
            )
        elif input_ids is not None:
            self.warn_if_padding_and_no_attention_mask(input_ids, attention_mask)
            input_shape = input_ids.shape
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.shape[:-1]
        else:
            raise ValueError(
                "You have to specify either input_ids or inputs_embeds"
            )

        batch_size, seq_length = input_shape[0], input_shape[1]
        if attention_mask is None:
            attention_mask = mint.ones((batch_size, seq_length))
        if token_type_ids is None:
            if hasattr(self.embeddings, "token_type_ids"):
                buffered_token_type_ids = self.embeddings.token_type_ids[
                    :, :seq_length
                ]
                token_type_ids = mint.broadcast_to(
                    buffered_token_type_ids, (batch_size, seq_length)
                )
            else:
                token_type_ids = mint.zeros(input_shape, dtype=mindspore.int32)

        extended_attention_mask = self.get_extended_attention_mask(
            attention_mask, input_shape
        )
        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        sequence_output = encoder_outputs[0]
        pooled_output = (
            self.pooler(sequence_output) if self.pooler is not None else None
        )
        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class AlignVisionModel(AlignPreTrainedModel):
    def __init__(self, config: AlignVisionConfig):
        super().__init__(config)
        self.config = config
        self.embeddings = AlignVisionEmbeddings(config)
        self.encoder = AlignVisionEncoder(config)
        if config.pooling_type == "mean":
            self.pooler = mint.nn.AdaptiveAvgPool2d(1)
        elif config.pooling_type == "max":
            self.pooler = mint.nn.AdaptiveMaxPool2d(1)
        else:
            raise ValueError(
                f"config.pooling_type must be one of ['mean', 'max'], got {config.pooling_type}"
            )
        self._init_weights(self)

    def construct(
        self,
        pixel_values: mint.Tensor | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ):
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else getattr(self.config, "output_hidden_states", False)
        )
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "use_return_dict", True)
        )
        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")

        embedding_output = self.embeddings(pixel_values)
        encoder_outputs = self.encoder(
            embedding_output,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        last_hidden_state = encoder_outputs.last_hidden_state
        pooled_output = self.pooler(last_hidden_state)
        pooled_output = pooled_output.reshape(pooled_output.shape[:2])
        return BaseModelOutputWithPoolingAndNoAttention(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
        )


class AlignModel(AlignPreTrainedModel):
    def __init__(self, config: AlignConfig):
        super().__init__(config)
        if not isinstance(config.text_config, AlignTextConfig):
            raise TypeError(
                f"config.text_config is expected to be of type AlignTextConfig but is of type {type(config.text_config)}"
            )
        if not isinstance(config.vision_config, AlignVisionConfig):
            raise TypeError(
                f"config.vision_config is expected to be of type AlignVisionConfig but is of type {type(config.vision_config)}"
            )
        text_config = config.text_config
        vision_config = config.vision_config
        self.projection_dim = config.projection_dim
        self.text_embed_dim = text_config.hidden_size
        self.text_model = AlignTextModel(text_config)
        self.vision_model = AlignVisionModel(vision_config)
        self.text_projection = mint.nn.Linear(
            self.text_embed_dim, self.projection_dim
        )
        self.temperature = Parameter(
            mint.full(
                (),
                self.config.temperature_init_value,
                dtype=mindspore.float32,
            )
        )
        self._init_weights(self)

    def get_text_features(
        self,
        input_ids: mint.Tensor | None = None,
        attention_mask: mint.Tensor | None = None,
        token_type_ids: mint.Tensor | None = None,
        position_ids: mint.Tensor | None = None,
        inputs_embeds: mint.Tensor | None = None,
        **kwargs,
    ):
        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )
        last_hidden_state = text_outputs.last_hidden_state[:, 0, :]
        text_outputs.pooler_output = self.text_projection(last_hidden_state)
        return text_outputs

    def get_image_features(self, pixel_values: mint.Tensor, **kwargs):
        return self.vision_model(pixel_values=pixel_values, **kwargs)

    def construct(
        self,
        input_ids: mint.Tensor | None = None,
        pixel_values: mint.Tensor | None = None,
        attention_mask: mint.Tensor | None = None,
        token_type_ids: mint.Tensor | None = None,
        position_ids: mint.Tensor | None = None,
        inputs_embeds: mint.Tensor | None = None,
        return_loss: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ):
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict
            if return_dict is not None
            else self.config.use_return_dict
        )

        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        image_embeds = vision_outputs.pooler_output
        text_embeds = text_outputs.last_hidden_state[:, 0, :]
        text_embeds = self.text_projection(text_embeds)
        image_embeds = mint.nn.functional.normalize(image_embeds, dim=-1)
        text_embeds = mint.nn.functional.normalize(text_embeds, dim=-1)
        logits_per_text = mint.matmul(text_embeds, image_embeds.T) / self.temperature
        logits_per_image = logits_per_text.T
        loss = None
        if return_loss:
            loss = align_loss(logits_per_text)
        return AlignOutput(
            loss=loss,
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_outputs,
            vision_model_output=vision_outputs,
        )


__all__ = ["AlignPreTrainedModel", "AlignTextModel", "AlignVisionModel", "AlignModel"]
