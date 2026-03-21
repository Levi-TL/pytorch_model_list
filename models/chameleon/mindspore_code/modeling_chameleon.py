# Copyright 2025 Chameleon modeling - MindSpore version
import mindspore
from mindspore import nn, mint
from typing import Optional, Tuple

try:
    from .utils import (
        PreTrainedModel,
        PreTrainedConfig,
        BaseModelOutputWithPast,
        BaseModelOutputWithPooling,
        CausalLMOutputWithPast,
        Cache,
        DynamicCache,
        GenerationMixin,
        GradientCheckpointingLayer,
        RMSNorm,
        ACT2FN,
        apply_rotary_pos_emb,
        rotate_half,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
        create_causal_mask,
        logging,
        can_return_tuple,
    )
    from .configuration_chameleon import ChameleonConfig, ChameleonVQVAEConfig
except ImportError:
    from utils import (
        PreTrainedModel,
        PreTrainedConfig,
        BaseModelOutputWithPast,
        BaseModelOutputWithPooling,
        CausalLMOutputWithPast,
        Cache,
        DynamicCache,
        GenerationMixin,
        GradientCheckpointingLayer,
        RMSNorm,
        ACT2FN,
        apply_rotary_pos_emb,
        rotate_half,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
        create_causal_mask,
        logging,
        can_return_tuple,
    )
    from configuration_chameleon import ChameleonConfig, ChameleonVQVAEConfig

logger = logging.get_logger(__name__)


class ChameleonRotaryEmbedding(nn.Cell):
    """Rotary Position Embedding for Chameleon"""

    def __init__(self, config: ChameleonConfig):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config

        # Use default RoPE parameters
        base = 10000.0  # default rope_theta
        if config.rope_parameters and "rope_theta" in config.rope_parameters:
            base = config.rope_parameters["rope_theta"]

        dim = config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (base ** (mint.arange(0, dim, 2, dtype=mindspore.int32).float() / dim))
        self.inv_freq = inv_freq
        self.attention_scaling = 1.0

    def construct(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).swapaxes(1, 2)
        emb = mint.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class ChameleonMLP(nn.Cell):
    """MLP for Chameleon"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = mint.nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = mint.nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = mint.nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def construct(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class ChameleonLayerNorm(nn.LayerNorm):
    """Chameleon LayerNorm - computes stats only over last dim"""
    def __init__(self, hidden_size, *args, **kwargs):
        if isinstance(hidden_size, tuple):
            super().__init__(hidden_size[-1], *args, **kwargs)
            self.normalized_shape = (hidden_size[-1],)
        else:
            super().__init__(hidden_size, *args, **kwargs)
            self.normalized_shape = (hidden_size,)

    def construct(self, hidden_states):
        hidden_states = nn.functional.layer_norm(hidden_states, self.normalized_shape, None, None, eps=1e-5)
        hidden_states = hidden_states * self.weight + self.bias
        return hidden_states


class ChameleonAttention(nn.Cell):
    """Multi-headed attention"""
    def __init__(self, config: ChameleonConfig, layer_idx: int = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.scaling = self.head_dim ** -0.5

        self.q_proj = mint.nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = mint.nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = mint.nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = mint.nn.Linear(self.hidden_size, self.hidden_size, bias=config.attention_bias)
        self.q_norm = ChameleonLayerNorm((self.num_heads, self.head_dim))
        self.k_norm = ChameleonLayerNorm((self.num_key_value_heads, self.head_dim))

    def construct(
        self,
        hidden_states: mindspore.Tensor,
        attention_mask: Optional[mindspore.Tensor] = None,
        position_ids: Optional[mindspore.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[mindspore.Tensor] = None,
        position_embeddings: Optional[Tuple[mindspore.Tensor, mindspore.Tensor]] = None,
    ):
        bsz, q_len, _ = hidden_states.shape

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.reshape(-1, self.num_heads, self.head_dim)
        query_states = self.q_norm(query_states)

        key_states = key_states.reshape(-1, self.num_key_value_heads, self.head_dim)
        key_states = self.k_norm(key_states)

        query_states = query_states.reshape(bsz, q_len, self.num_heads, self.head_dim).swapaxes(1, 2)
        key_states = key_states.reshape(bsz, q_len, self.num_key_value_heads, self.head_dim).swapaxes(1, 2)
        value_states = value_states.reshape(bsz, q_len, self.num_key_value_heads, self.head_dim).swapaxes(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attn_output, attn_weights = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
        )

        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights


class ChameleonDecoderLayer(GradientCheckpointingLayer):
    """Decoder layer for Chameleon"""
    def __init__(self, config: ChameleonConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = ChameleonAttention(config=config, layer_idx=layer_idx)
        self.mlp = ChameleonMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def construct(
        self,
        hidden_states: mindspore.Tensor,
        attention_mask: Optional[mindspore.Tensor] = None,
        position_ids: Optional[mindspore.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[mindspore.Tensor] = None,
        position_embeddings: Optional[Tuple[mindspore.Tensor, mindspore.Tensor]] = None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)

        return outputs


class ChameleonSwinDecoderLayer(GradientCheckpointingLayer):
    """Swin-style Decoder layer for Chameleon (alternate norm order)"""
    def __init__(self, config: ChameleonConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = ChameleonAttention(config=config, layer_idx=layer_idx)
        self.mlp = ChameleonMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def construct(
        self,
        hidden_states: mindspore.Tensor,
        attention_mask: Optional[mindspore.Tensor] = None,
        position_ids: Optional[mindspore.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[mindspore.Tensor] = None,
        position_embeddings: Optional[Tuple[mindspore.Tensor, mindspore.Tensor]] = None,
    ):
        residual = hidden_states

        # Self Attention (without norm before)
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        return outputs


class ChameleonImageVocabularyMapping:
    """Image vocabulary mapping for Chameleon"""
    def __init__(self, vocab_map):
        self.vocab_map = vocab_map
        self.image_token_id = vocab_map.get("<image>") if vocab_map else None

    @property
    def val2name(self):
        return {v: k for k, v in self.vocab_map.items()}

    @property
    def image_tokens(self):
        if self.vocab_map is None:
            return []
        return sorted([val for name, val in self.vocab_map.items() if name.startswith("IMGIMG")])

    @property
    def bpe2img(self):
        if self.vocab_map is None:
            return {}
        img_tkn_chr_mapping = {chr(ord("A") + i): str(i) for i in range(10)}

        def remap(old_name: str) -> str:
            return "".join(img_tkn_chr_mapping.get(c, c) for c in old_name[len("IMGIMG"): -1])

        return {tok: int(remap(self.val2name[tok])) for tok in self.image_tokens}

    @property
    def img2bpe(self):
        return {v: k for k, v in self.bpe2img.items()}

    @property
    def img2bpe_mapping_tensor(self):
        if not self.img2bpe:
            return mint.zeros(1, dtype=mindspore.int32)
        mapping = mint.zeros(max(self.img2bpe.keys()) + 1, dtype=mindspore.int32)
        for k, v in self.img2bpe.items():
            mapping[k] = v
        return mapping

    def convert_img2bpe(self, img_batch: mindspore.Tensor):
        img_tokens = self.img2bpe_mapping_tensor[img_batch]
        return img_tokens


class ChameleonPreTrainedModel(PreTrainedModel):
    """Base class for Chameleon models"""
    config_class = ChameleonConfig
    base_model_prefix = "model"

    def __init__(self, config: ChameleonConfig):
        super().__init__(config)
        self.config = config


class ChameleonModel(ChameleonPreTrainedModel):
    """Chameleon base model"""
    def __init__(self, config: ChameleonConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=self.padding_idx if self.padding_idx else None)

        # Create vocabulary mapping (simplified)
        self.vocabulary_mapping = ChameleonImageVocabularyMapping(getattr(config, 'vocabulary_map', None))

        decoder_layer = ChameleonSwinDecoderLayer if config.swin_norm else ChameleonDecoderLayer
        self.layers = nn.CellList(
            [decoder_layer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # VQ-VAE model (simplified)
        self.vqmodel = None
        if hasattr(config, 'vq_config') and config.vq_config is not None:
            try:
                self.vqmodel = ChameleonVQVAE(config.vq_config)
            except:
                pass  # VQ-VAE is optional

        self.rotary_emb = ChameleonRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.post_init()

    def get_image_tokens(self, pixel_values: mindspore.Tensor):
        """Tokenize images into discrete tokens"""
        if self.vqmodel is None:
            raise ValueError("VQ model is not available")
        batch_size = pixel_values.shape[0]
        vqmodel_outputs = self.vqmodel.encode(pixel_values)
        bpe_toks = self.vocabulary_mapping.convert_img2bpe(vqmodel_outputs.image_tokens)
        bpe_toks = bpe_toks.view(batch_size, -1)
        return bpe_toks

    def get_image_features(self, pixel_values: mindspore.Tensor):
        """Get image features from VQ-VAE"""
        if self.vqmodel is None:
            raise ValueError("VQ model is not available")
        vqmodel_outputs = self.vqmodel.encode(pixel_values)
        vqmodel_outputs.pooler_output = self.embed_tokens(vqmodel_outputs.image_tokens)
        return vqmodel_outputs

    def get_input_embeddings(self):
        return self.embed_tokens

    def construct(
        self,
        input_ids: Optional[mindspore.Tensor] = None,
        pixel_values: Optional[mindspore.Tensor] = None,
        attention_mask: Optional[mindspore.Tensor] = None,
        position_ids: Optional[mindspore.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[mindspore.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[mindspore.Tensor] = None,
    ):
        output_attentions = output_attentions if output_attentions is not None else False
        output_hidden_states = output_hidden_states if output_hidden_states is not None else False
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else True

        if (input_ids is None) and (inputs_embeds is None):
            raise ValueError("You must specify one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = mint.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], dtype=mindspore.int32
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        # embed positions
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(
                v for v in [hidden_states, past_key_values, all_hidden_states, all_self_attns] if v is not None
            )

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class ChameleonForConditionalGeneration(ChameleonPreTrainedModel, GenerationMixin):
    """Chameleon model for conditional generation"""
    def __init__(self, config):
        super().__init__(config)
        self.model = ChameleonModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = mint.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_image_tokens(self, pixel_values):
        return self.model.get_image_tokens(pixel_values)

    def get_image_features(self, pixel_values):
        return self.model.get_image_features(pixel_values)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def construct(
        self,
        input_ids: Optional[mindspore.Tensor] = None,
        pixel_values: Optional[mindspore.Tensor] = None,
        attention_mask: Optional[mindspore.Tensor] = None,
        position_ids: Optional[mindspore.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[mindspore.Tensor] = None,
        labels: Optional[mindspore.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[mindspore.Tensor] = None,
    ):
        output_attentions = output_attentions if output_attentions is not None else False
        output_hidden_states = output_hidden_states if output_hidden_states is not None else False
        return_dict = return_dict if return_dict is not None else True

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.reshape(-1, self.config.vocab_size), shift_labels.reshape(-1))

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


# Simplified VQ-VAE components (for structure completeness)
class ChameleonVQVAEModelOutput(BaseModelOutputWithPooling):
    """VQ-VAE model output"""
    def __init__(self, last_hidden_state=None, pooler_output=None, quantized_last_hidden_state=None,
                 image_tokens=None, embedding_loss=None, hidden_states=None, attentions=None):
        super().__init__(last_hidden_state, pooler_output, hidden_states, attentions)
        self.quantized_last_hidden_state = quantized_last_hidden_state
        self.image_tokens = image_tokens
        self.embedding_loss = embedding_loss


class ChameleonVQVAEVectorQuantizer(nn.Cell):
    """Vector Quantizer for VQ-VAE"""
    def __init__(self, config):
        super().__init__()
        self.num_embeddings = config.num_embeddings
        self.embedding_dim = config.embed_dim
        self.beta = 0.25
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)

    def construct(self, hidden_state: mindspore.Tensor):
        hidden_state = hidden_state.swapaxes(0, 2).swapaxes(1, 3)  # permute(0, 2, 3, 1)
        hidden_state_flattened = hidden_state.reshape(-1, self.embedding_dim)

        # distances from z to embeddings e_j
        distances = (
            mint.sum(hidden_state_flattened ** 2, dim=1, keepdim=True)
            + mint.sum(self.embedding.embedding_table ** 2, dim=1)
            - 2 * mint.matmul(hidden_state_flattened, self.embedding.embedding_table.swapaxes(0, 1))
        )

        min_encoding_indices = mint.argmin(distances, dim=1)
        hidden_state_quant = self.embedding(min_encoding_indices).reshape(hidden_state.shape)

        # compute loss
        loss = mint.mean((hidden_state_quant - hidden_state) ** 2) + self.beta * mint.mean(
            (hidden_state_quant - hidden_state) ** 2
        )

        # preserve gradients
        hidden_state_quant = hidden_state + (hidden_state_quant - hidden_state)
        hidden_state_quant = hidden_state_quant.swapaxes(0, 3).swapaxes(1, 2)  # permute(0, 3, 1, 2)

        return hidden_state_quant, loss, min_encoding_indices


class ChameleonVQVAEEncoder(nn.Cell):
    """Simplified VQ-VAE Encoder"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        # Simplified encoder structure
        self.conv_in = nn.Conv2d(config.in_channels, config.base_channels, kernel_size=3, stride=1, padding=1, pad_mode='pad')
        self.conv_out = nn.Conv2d(config.base_channels, config.latent_channels, kernel_size=3, stride=1, padding=1, pad_mode='pad')

    def construct(self, pixel_values: mindspore.Tensor):
        hidden_states = self.conv_in(pixel_values)
        hidden_states = mint.nn.functional.silu(hidden_states)
        hidden_states = self.conv_out(hidden_states)
        return hidden_states


class ChameleonVQVAE(nn.Cell):
    """Chameleon VQ-VAE model"""
    def __init__(self, config: ChameleonVQVAEConfig):
        super().__init__()
        self.config = config
        self.encoder = ChameleonVQVAEEncoder(config)
        self.quantize = ChameleonVQVAEVectorQuantizer(config)
        self.quant_conv = nn.Conv2d(config.latent_channels, config.embed_dim, 1, pad_mode='pad')
        self.post_quant_conv = nn.Conv2d(config.embed_dim, config.latent_channels, 1, pad_mode='pad')

    def encode(self, pixel_values: mindspore.Tensor):
        hidden_states = self.encoder(pixel_values)
        conv_hidden_states = self.quant_conv(hidden_states)
        quantized_last_hidden_state, emb_loss, indices = self.quantize(conv_hidden_states)
        return ChameleonVQVAEModelOutput(
            last_hidden_state=hidden_states,
            quantized_last_hidden_state=quantized_last_hidden_state,
            image_tokens=indices,
            embedding_loss=emb_loss,
        )


__all__ = [
    "ChameleonPreTrainedModel",
    "ChameleonModel",
    "ChameleonForConditionalGeneration",
    "ChameleonVQVAE",
]
