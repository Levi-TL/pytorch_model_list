# BLIP-2 MindSpore modeling: Vision + QFormer 侧（按 PyTorch_MindSpore_API_MAPPING 转换）
from __future__ import annotations
import math
import mindspore.nn as nn
import mindspore.mint as mint
from mindspore import Parameter
from .configuration_blip_2 import Blip2Config, Blip2QFormerConfig, Blip2VisionConfig
from .utils import (
    BaseModelOutput,
    BaseModelOutputWithPooling,
    BaseModelOutputWithPoolingAndCrossAttentions,
    Blip2ForConditionalGenerationModelOutput,
)

_gelu = mint.nn.GELU()
ACT2FN = {"gelu": _gelu, "relu": mint.nn.ReLU(), "silu": mint.nn.functional.silu}


class Blip2MLP(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.activation_fn = ACT2FN.get(getattr(config, "hidden_act", "gelu"), _gelu)
        self.fc1 = mint.nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = mint.nn.Linear(config.intermediate_size, config.hidden_size)

    def construct(self, hidden_states):
        x = self.fc1(hidden_states)
        x = self.activation_fn(x)
        return self.fc2(x)


class Blip2VisionEmbeddings(nn.Cell):
    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.class_embedding = Parameter(mint.randn(1, 1, self.embed_dim))
        self.patch_embedding = mint.nn.Conv2d(
            3, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches + 1
        self.position_embedding = Parameter(mint.randn(1, self.num_positions, self.embed_dim))

    def construct(self, pixel_values, interpolate_pos_encoding=False):
        batch_size = pixel_values.shape[0]
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.astype(target_dtype))
        patch_embeds = patch_embeds.reshape(batch_size, self.embed_dim, -1).transpose(0, 2, 1)
        class_embeds = mint.broadcast_to(
            self.class_embedding.astype(target_dtype),
            (batch_size, 1, self.embed_dim),
        )
        embeddings = mint.cat([class_embeds, patch_embeds], 1)
        pos_embed = self.position_embedding[:, : embeddings.shape[1], :].astype(target_dtype)
        embeddings = embeddings + pos_embed
        return embeddings


class Blip2Attention(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.attention_dropout = getattr(config, "attention_dropout", 0.0)
        self.qkv = mint.nn.Linear(self.embed_dim, 3 * self.embed_dim, bias=bool(getattr(config, "qkv_bias", True)))
        self.projection = mint.nn.Linear(self.embed_dim, self.embed_dim)

    def construct(self, hidden_states):
        bsz, tgt_len, embed_dim = hidden_states.shape
        mixed_qkv = self.qkv(hidden_states)
        mixed_qkv = mixed_qkv.reshape(bsz, tgt_len, 3, self.num_heads, self.head_dim)
        mixed_qkv = mixed_qkv.transpose(2, 0, 3, 1, 4)
        query_states, key_states, value_states = mixed_qkv[0], mixed_qkv[1], mixed_qkv[2]
        attn_weights = mint.matmul(query_states, key_states.transpose(0, 1, 3, 2)) * self.scale
        attn_weights = mint.softmax(attn_weights, -1)
        attn_weights = mint.nn.functional.dropout(attn_weights, p=self.attention_dropout)
        attn_output = mint.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(bsz, tgt_len, -1)
        return self.projection(attn_output)


class Blip2EncoderLayer(nn.Cell):
    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.self_attn = Blip2Attention(config)
        self.layer_norm1 = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.mlp = Blip2MLP(config)
        self.layer_norm2 = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)

    def construct(self, hidden_states):
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(hidden_states)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Blip2Encoder(nn.Cell):
    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.config = config
        self.layers = nn.CellList([Blip2EncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def construct(self, inputs_embeds):
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)


class Blip2VisionModel(nn.Cell):
    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.config = config
        self.embeddings = Blip2VisionEmbeddings(config)
        self.encoder = Blip2Encoder(config)
        self.post_layernorm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)

    def construct(self, pixel_values, interpolate_pos_encoding=False):
        hidden_states = self.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        encoder_outputs = self.encoder(hidden_states)
        last_hidden_state = self.post_layernorm(encoder_outputs.last_hidden_state)
        pooled_output = self.post_layernorm(last_hidden_state[:, 0, :])
        return BaseModelOutputWithPooling(last_hidden_state=last_hidden_state, pooler_output=pooled_output)


# ---- QFormer 侧 ----
class Blip2QFormerMultiHeadAttention(nn.Cell):
    def __init__(self, config, is_cross_attention=False):
        super().__init__()
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = mint.nn.Linear(config.hidden_size, self.all_head_size)
        hid = config.encoder_hidden_size if is_cross_attention else config.hidden_size
        self.key = mint.nn.Linear(hid, self.all_head_size)
        self.value = mint.nn.Linear(hid, self.all_head_size)
        self.dropout = mint.nn.Dropout(config.attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        new_shape = x.shape[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.reshape(*new_shape)
        return x.transpose(0, 2, 1, 3)

    def construct(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None):
        is_cross = encoder_hidden_states is not None
        if is_cross:
            key_layer = self.transpose_for_scores(self.key(encoder_hidden_states))
            value_layer = self.transpose_for_scores(self.value(encoder_hidden_states))
            attn_mask = encoder_attention_mask
        else:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))
            attn_mask = attention_mask
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        scores = mint.matmul(query_layer, key_layer.transpose(0, 1, 3, 2)) / math.sqrt(self.attention_head_size)
        if attn_mask is not None:
            scores = scores + attn_mask
        probs = mint.softmax(scores, -1)
        probs = self.dropout(probs)
        context = mint.matmul(probs, value_layer)
        context = context.transpose(0, 2, 1, 3).reshape(context.shape[0], context.shape[2], -1)
        return context, probs


class Blip2QFormerSelfOutput(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(self, hidden_states, input_tensor):
        hidden_states = self.dropout(self.dense(hidden_states))
        return self.layer_norm(hidden_states + input_tensor)


class Blip2QFormerAttention(nn.Cell):
    def __init__(self, config, is_cross_attention=False):
        super().__init__()
        self.attention = Blip2QFormerMultiHeadAttention(config, is_cross_attention)
        self.output = Blip2QFormerSelfOutput(config)

    def construct(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None):
        attn_output, _ = self.attention(
            hidden_states, attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
        )
        return self.output(attn_output, hidden_states)


class Blip2QFormerIntermediate(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.intermediate_size)
        self.act = ACT2FN.get(getattr(config, "hidden_act", "gelu"), _gelu)

    def construct(self, hidden_states):
        return self.act(self.dense(hidden_states))


class Blip2QFormerOutput(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.intermediate_size, config.hidden_size)
        self.layer_norm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(self, hidden_states, input_tensor):
        hidden_states = self.dropout(self.dense(hidden_states))
        return self.layer_norm(hidden_states + input_tensor)


class Blip2QFormerLayer(nn.Cell):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attention = Blip2QFormerAttention(config)
        self.has_cross_attention = layer_idx % config.cross_attention_frequency == 0
        if self.has_cross_attention:
            self.crossattention = Blip2QFormerAttention(config, is_cross_attention=True)
        self.intermediate_query = Blip2QFormerIntermediate(config)
        self.output_query = Blip2QFormerOutput(config)
        self.use_qformer_text_input = getattr(config, "use_qformer_text_input", False)
        if self.use_qformer_text_input:
            self.intermediate = Blip2QFormerIntermediate(config)
            self.output = Blip2QFormerOutput(config)

    def construct(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                  query_length=0):
        attn_out = self.attention(hidden_states, attention_mask=attention_mask)
        if query_length > 0:
            query_out = attn_out[:, :query_length, :]
            if self.has_cross_attention:
                if encoder_hidden_states is None:
                    raise ValueError("encoder_hidden_states must be given for cross-attention layers")
                query_out = self.crossattention(query_out, attention_mask, encoder_hidden_states, encoder_attention_mask)
            layer_out = self.output_query(self.intermediate_query(query_out), query_out)
            if attn_out.shape[1] > query_length:
                text_out = attn_out[:, query_length:, :]
                if self.use_qformer_text_input:
                    layer_out = mint.cat((layer_out, self.output(self.intermediate(text_out), text_out)), 1)
                else:
                    layer_out = mint.cat((layer_out, text_out), 1)
        else:
            if self.use_qformer_text_input:
                layer_out = self.output(self.intermediate(attn_out), attn_out)
            else:
                layer_out = self.output_query(self.intermediate_query(attn_out), attn_out)
        return layer_out


class Blip2QFormerEncoder(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.CellList([Blip2QFormerLayer(config, i) for i in range(config.num_hidden_layers)])

    def construct(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                  query_length=0):
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, encoder_hidden_states, encoder_attention_mask,
                                 query_length)
        return BaseModelOutput(last_hidden_state=hidden_states)


class Blip2QFormerModel(nn.Cell):
    def __init__(self, config: Blip2QFormerConfig):
        super().__init__()
        self.config = config
        self.layernorm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)
        self.encoder = Blip2QFormerEncoder(config)

    def _invert_attention_mask(self, attention_mask, dtype=None):
        if attention_mask.ndim == 2:
            ext = attention_mask.reshape(attention_mask.shape[0], 1, 1, -1)
        else:
            ext = attention_mask.reshape(attention_mask.shape[0], 1, attention_mask.shape[1], -1)
        if dtype is not None:
            ext = ext.astype(dtype)
        return (1.0 - ext) * -10000.0

    def construct(self, query_embeds, query_length=None, attention_mask=None, encoder_hidden_states=None,
                  encoder_attention_mask=None):
        query_length = query_length if query_length is not None else query_embeds.shape[1]
        hidden_states = self.layernorm(query_embeds)
        hidden_states = self.dropout(hidden_states)
        batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        if attention_mask is None:
            attention_mask = mint.ones((batch_size, seq_len))
        ext_attn = (1.0 - attention_mask.reshape(batch_size, 1, 1, -1).astype(hidden_states.dtype)) * -10000.0
        enc_ext = None
        if encoder_hidden_states is not None:
            if encoder_hidden_states.dtype != hidden_states.dtype:
                encoder_hidden_states = encoder_hidden_states.astype(hidden_states.dtype)
            enc_len = encoder_hidden_states.shape[1]
            if encoder_attention_mask is None:
                encoder_attention_mask = mint.ones((batch_size, enc_len))
            enc_ext = self._invert_attention_mask(encoder_attention_mask, hidden_states.dtype)
        out = self.encoder(hidden_states, ext_attn, encoder_hidden_states, enc_ext, query_length)
        last = out.last_hidden_state
        pooled = last[:, 0, :]
        return BaseModelOutputWithPoolingAndCrossAttentions(last_hidden_state=last, pooler_output=pooled)


# ---- Blip2Model（含 stub LM） ----
class _StubLM(nn.Cell):
    """MindSpore 占位 LM：与 decoupling auto_stub 对应，供 Blip2Model 使用。"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        vocab_size = getattr(config, "vocab_size", 50272)
        hidden_size = getattr(config, "hidden_size", 768)
        self.embed_tokens = mint.nn.Embedding(vocab_size, hidden_size)
        self.lm_head = mint.nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def construct(self, input_ids=None, inputs_embeds=None, attention_mask=None, return_dict=True, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        logits = self.lm_head(inputs_embeds)
        return (logits,)


class Blip2Model(nn.Cell):
    """BLIP-2 组合模型：vision + QFormer + language_projection + stub LM。"""

    def __init__(self, config: Blip2Config):
        super().__init__()
        self.config = config
        self.vision_model = Blip2VisionModel(config.vision_config)
        self.query_tokens = Parameter(
            mint.zeros((1, config.num_query_tokens, config.qformer_config.hidden_size))
        )
        self.qformer = Blip2QFormerModel(config.qformer_config)
        self.language_projection = mint.nn.Linear(
            config.qformer_config.hidden_size, config.text_config.hidden_size
        )
        self.language_model = _StubLM(config.text_config)

    def get_image_features(self, pixel_values, interpolate_pos_encoding=False):
        return self.vision_model(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)

    def get_qformer_features(self, pixel_values, interpolate_pos_encoding=False):
        vision_outputs = self.vision_model(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        image_embeds = vision_outputs.last_hidden_state
        batch_size = image_embeds.shape[0]
        encoder_attention_mask = mint.ones((batch_size, image_embeds.shape[1]))
        query_tokens = mint.broadcast_to(self.query_tokens, (batch_size, self.query_tokens.shape[1], -1))
        query_outputs = self.qformer(
            query_tokens,
            query_length=self.query_tokens.shape[1],
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=encoder_attention_mask,
        )
        return query_outputs.last_hidden_state


class Blip2ForConditionalGeneration(nn.Cell):
    """BLIP-2 条件生成：vision + QFormer + LM，支持 forward(pixel_values, input_ids) 与 loss。"""

    def __init__(self, config: Blip2Config):
        super().__init__()
        self.config = config
        self.vision_model = Blip2VisionModel(config.vision_config)
        self.query_tokens = Parameter(
            mint.zeros((1, config.num_query_tokens, config.qformer_config.hidden_size))
        )
        self.qformer = Blip2QFormerModel(config.qformer_config)
        self.language_projection = mint.nn.Linear(
            config.qformer_config.hidden_size, config.text_config.hidden_size
        )
        self.language_model = _StubLM(config.text_config)

    def construct(
        self,
        pixel_values,
        input_ids,
        attention_mask=None,
        labels=None,
        interpolate_pos_encoding=False,
    ):
        vision_outputs = self.vision_model(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        image_embeds = vision_outputs.last_hidden_state
        batch_size = image_embeds.shape[0]
        enc_attn = mint.ones((batch_size, image_embeds.shape[1]))
        query_tokens = mint.broadcast_to(self.query_tokens, (batch_size, self.query_tokens.shape[1], -1))
        query_outputs = self.qformer(
            query_tokens,
            query_length=self.query_tokens.shape[1],
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=enc_attn,
        )
        query_output = query_outputs.last_hidden_state
        if query_output.dtype != image_embeds.dtype:
            query_output = query_output.astype(image_embeds.dtype)
        language_model_inputs = self.language_projection(query_output)
        inputs_embeds = self.language_model.embed_tokens(input_ids)
        if attention_mask is None:
            attention_mask = mint.ones_like(input_ids)
        inputs_embeds = mint.cat([language_model_inputs, inputs_embeds], 1)
        attention_mask = mint.cat([
            mint.ones((batch_size, language_model_inputs.shape[1]), dtype=attention_mask.dtype),
            attention_mask,
        ], 1)
        lm_output = self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        logits = lm_output[0]
        loss = None
        vocab_size = self.config.text_config.vocab_size if hasattr(self.config.text_config, "vocab_size") else 50272
        if labels is not None:
            logits_slice = logits[:, -labels.shape[1] :, :]
            shift_logits = logits_slice[:, :-1, :].reshape(-1, vocab_size)
            shift_labels = labels[:, 1:].reshape(-1)
            loss = mint.nn.functional.cross_entropy(shift_logits, shift_labels)
        return Blip2ForConditionalGenerationModelOutput(
            loss=loss,
            logits=logits,
            vision_outputs=vision_outputs,
            qformer_outputs=query_outputs,
            language_model_outputs=lm_output,
        )


__all__ = [
    "Blip2MLP",
    "Blip2VisionEmbeddings",
    "Blip2Attention",
    "Blip2EncoderLayer",
    "Blip2Encoder",
    "Blip2VisionModel",
    "Blip2QFormerMultiHeadAttention",
    "Blip2QFormerSelfOutput",
    "Blip2QFormerAttention",
    "Blip2QFormerIntermediate",
    "Blip2QFormerOutput",
    "Blip2QFormerLayer",
    "Blip2QFormerEncoder",
    "Blip2QFormerModel",
    "Blip2Model",
    "Blip2ForConditionalGeneration",
]
