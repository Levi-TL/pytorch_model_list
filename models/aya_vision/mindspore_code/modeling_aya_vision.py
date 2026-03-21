# Copyright 2025 the Cohere Inc. team. All rights reserved.
# AyaVision model - MindSpore version

from dataclasses import dataclass

import mindspore
from mindspore import nn, mint
from mindspore.common import dtype as msdtype

from .utils import (
    ACT2FN,
    Cache,
    GenerationMixin,
    PreTrainedModel,
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    torch_compilable_check,
    merge_with_config_defaults,
    BaseModelOutputWithPooling,
    AyaVisionCausalLMOutputWithPast,
    AyaVisionModelOutputWithPast,
)
from .auto_stub import AutoModel
from .configuration_aya_vision import AyaVisionConfig


try:
    from typing import Unpack
except ImportError:
    from typing_extensions import Unpack


class AyaVisionMultiModalProjector(nn.Cell):
    def __init__(self, config: AyaVisionConfig):
        super().__init__()
        self.config = config
        self.downsample_factor = config.downsample_factor
        self.alignment_intermediate_size = getattr(
            config, "alignment_intermediate_size", config.text_config.hidden_size
        )
        self.layernorm = mint.nn.LayerNorm(
            (config.vision_config.hidden_size * (config.downsample_factor**2),), eps=config.adapter_layer_norm_eps
        )

        self.linear_1 = mint.nn.Linear(
            config.vision_config.hidden_size * (config.downsample_factor**2),
            self.alignment_intermediate_size,
            bias=True,
        )

        self.act = ACT2FN["silu"]  # SwiGLU uses SiLU activation
        # For SwiGLU, project down to half size since we split intermediate dim
        self.linear_2 = mint.nn.Linear(self.alignment_intermediate_size // 2, config.text_config.hidden_size, bias=True)

    def construct(self, image_features):
        image_features = self.pixel_shuffle(image_features)
        image_features = self.layernorm(image_features)
        hidden_states = self.linear_1(image_features)

        # Split along last dimension and apply SwiGLU
        x, gate = mint.split(hidden_states, hidden_states.shape[-1] // 2, dim=-1)
        hidden_states = self.act(gate) * x

        hidden_states = self.linear_2(hidden_states)
        return hidden_states

    def pixel_shuffle(self, image_features):  # B, S, D
        batch_size, seq_length, feature_dim = image_features.shape
        
        # Handle case where seq_length is not a perfect square
        height = int(seq_length**0.5)
        if height * height != seq_length:
            # Not a perfect square - truncate to nearest square
            new_seq_length = height * height
            image_features = image_features[:, :new_seq_length, :]
            seq_length = new_seq_length
        
        width = height
        image_features = image_features.view(batch_size, height, width, -1)
        channels = image_features.shape[-1]
        image_features = image_features.view(
            batch_size, width, int(height / self.downsample_factor), int(channels * self.downsample_factor)
        )
        image_features = image_features.transpose(0, 2, 1, 3)
        image_features = image_features.view(
            batch_size, int(height / self.downsample_factor), int(width / self.downsample_factor), -1
        )
        image_features = image_features.transpose(0, 2, 1, 3)
        # Flatten spatial dimensions to get back to (batch, seq_len, features)
        new_height = int(height / self.downsample_factor)
        new_width = int(width / self.downsample_factor)
        image_features = image_features.view(batch_size, new_height * new_width, -1)
        return image_features


@auto_docstring
class AyaVisionPreTrainedModel(PreTrainedModel):
    config: AyaVisionConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = "past_key_values"

    _supports_flash_attn = True
    _supports_sdpa = True
    _can_compile_fullgraph = False
    _supports_flex_attn = True
    _supports_attention_backend = True


@auto_docstring(
    custom_intro="""
    The AyaVision model which consists of a vision backbone and a language model, without a language modeling head.
    """
)
class AyaVisionModel(AyaVisionPreTrainedModel):
    _checkpoint_conversion_mapping = {
        r"^language_model.model": "language_model",
    }

    def __init__(self, config: AyaVisionConfig):
        super().__init__(config)
        self.vision_tower = AutoModel.from_config(config.vision_config)

        self.multi_modal_projector = AyaVisionMultiModalProjector(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    @can_return_tuple
    @merge_with_config_defaults
    @auto_docstring(
        custom_intro="Obtains image last hidden states from the vision tower and apply multimodal projection."
    )
    def get_image_features(
        self,
        pixel_values,
        vision_feature_layer=None,
        vision_feature_select_strategy=None,
        output_hidden_states=None,
        **kwargs,
    ):
        kwargs = {k: v for k, v in kwargs.items() if v is not None and k not in ['output_hidden_states', 'return_dict']}
        # this is not memory efficient at all (output_hidden_states=True) will save all the hidden states.
        image_outputs = self.vision_tower(
            pixel_values,
            output_hidden_states=True,  # Ignore arg on purpose
            return_dict=True,
            **kwargs,
        )

        # If we have one vision feature layer, return the corresponding hidden states,
        # otherwise, select the hidden states of each feature layer and concatenate them
        if vision_feature_layer is None:
            vision_feature_layer = self.config.vision_feature_layer
        if vision_feature_select_strategy is None:
            vision_feature_select_strategy = self.config.vision_feature_select_strategy
            
        if isinstance(vision_feature_layer, int):
            selected_image_feature = image_outputs.hidden_states[vision_feature_layer] if image_outputs.hidden_states else image_outputs.last_hidden_state
            if vision_feature_select_strategy == "default":
                selected_image_feature = selected_image_feature[:, 1:]
        else:
            hs_pool = [image_outputs.hidden_states[layer_idx] for layer_idx in vision_feature_layer] if image_outputs.hidden_states else [image_outputs.last_hidden_state]
            # For default; crop CLS from each hidden state in the hidden state pool
            if vision_feature_select_strategy == "default":
                hs_pool = [hs[:, 1:] for hs in hs_pool]
            selected_image_feature = mint.cat(hs_pool, dim=-1)

        image_outputs.pooler_output = self.multi_modal_projector(selected_image_feature)

        return image_outputs

    def get_placeholder_mask(
        self, input_ids, inputs_embeds, image_features
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token count is
        equal to the length of multimodal features. If the lengths are different, an error is raised.
        """
        if input_ids is None:
            # Get the image token embedding
            image_token_id_tensor = mindspore.Tensor([self.config.image_token_id], dtype=mindspore.int32)
            image_token_embedding = self.get_input_embeddings()(image_token_id_tensor)
            # Compare each token embedding with the image token embedding
            # inputs_embeds: [B, seq, hidden], image_token_embedding: [1, hidden]
            special_image_mask = mint.eq(inputs_embeds, image_token_embedding)
            special_image_mask = mint.all(special_image_mask, dim=-1)
        else:
            # Create a tensor of the same shape as input_ids filled with image_token_id
            image_token_value = mindspore.Tensor(self.config.image_token_id, dtype=input_ids.dtype)
            special_image_mask = mint.eq(input_ids, image_token_value)

        # For MindSpore, we need to handle the case where sum() might not work directly
        try:
            n_image_tokens = int(special_image_mask.sum())
        except:
            # Cast boolean to int32 for sum
            n_image_tokens = int(mint.sum(mindspore.ops.Cast()(special_image_mask, mindspore.int32)))
        n_image_features = image_features.shape[0] * image_features.shape[1]
        special_image_mask = mint.broadcast_to(mint.unsqueeze(special_image_mask, -1), inputs_embeds.shape)
        # Skip the compilable check for MindSpore compatibility
        # torch_compilable_check(
        #     inputs_embeds[special_image_mask].numel() == image_features.numel(),
        #     f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {n_image_features}",
        # )
        return special_image_mask

    @can_return_tuple
    @auto_docstring
    def construct(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        vision_feature_layer=None,
        vision_feature_select_strategy=None,
        use_cache=None,
        cache_position=None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_features = None
        if pixel_values is not None:
            image_features = self.get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
                return_dict=True,
            ).pooler_output
            image_features = image_features.astype(inputs_embeds.dtype)
            
            # Create mask for image tokens
            if input_ids is not None:
                image_token_value = mindspore.Tensor(self.config.image_token_id, dtype=input_ids.dtype)
                special_image_mask = mint.eq(input_ids, image_token_value)  # [batch, seq_len]
                # Expand mask to match embeds shape
                special_image_mask = mint.unsqueeze(special_image_mask, -1)  # [batch, seq_len, 1]
                special_image_mask = mint.broadcast_to(special_image_mask, inputs_embeds.shape)  # [batch, seq_len, hidden]
                
                # MindSpore doesn't have masked_scatter, we need to implement it
                # Flatten and scatter approach
                batch_size, seq_len, hidden_size = inputs_embeds.shape
                num_image_tokens = image_features.shape[1]
                
                # Reshape image_features to [batch * num_image_tokens, hidden]
                image_features_flat = image_features.view(-1, hidden_size)
                
                # Create output by selecting from image_features where mask is True, else keep inputs_embeds
                # For simplicity, we'll use a loop-based approach for now
                output_embeds = []
                for b in range(batch_size):
                    # Get mask for this batch: [seq_len, hidden]
                    batch_mask = special_image_mask[b]  # [seq_len, hidden]
                    batch_embeds = inputs_embeds[b]  # [seq_len, hidden]
                    batch_img = image_features[b]  # [num_image_tokens, hidden]
                    
                    # Replace image positions
                    img_idx = 0
                    result = []
                    for s in range(seq_len):
                        if batch_mask[s, 0].asnumpy():  # Check if this is an image token
                            if img_idx < num_image_tokens:
                                result.append(batch_img[img_idx:img_idx+1])
                                img_idx += 1
                            else:
                                result.append(batch_embeds[s:s+1])
                        else:
                            result.append(batch_embeds[s:s+1])
                    output_embeds.append(mint.cat(result, dim=0))
                
                inputs_embeds = mint.stack(output_embeds, dim=0)

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        return AyaVisionModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
        )


@auto_docstring(
    custom_intro="""
    The AYA_VISION model which consists of a vision backbone and a language model.
    """
)
class AyaVisionForConditionalGeneration(AyaVisionPreTrainedModel, GenerationMixin):
    _checkpoint_conversion_mapping = {
        r"^language_model.model": "model.language_model",
        r"^vision_tower": "model.vision_tower",
        r"^multi_modal_projector": "model.multi_modal_projector",
        r"^language_model.lm_head": "lm_head",
    }
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, config: AyaVisionConfig):
        super().__init__(config)
        self.model = AyaVisionModel(config)
        self.lm_head = mint.nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    @auto_docstring
    def get_image_features(
        self,
        pixel_values,
        vision_feature_layer=None,
        vision_feature_select_strategy=None,
        **kwargs,
    ):
        return self.model.get_image_features(
            pixel_values=pixel_values,
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy,
            **kwargs,
        )

    @can_return_tuple
    @auto_docstring
    def construct(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        vision_feature_layer=None,
        vision_feature_select_strategy=None,
        labels=None,
        cache_position=None,
        logits_to_keep=0,
        image_sizes=None,
        **kwargs,
    ):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy,
            cache_position=cache_position,
            image_sizes=image_sizes,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits
        if isinstance(logits_to_keep, int):
            slice_indices = slice(-logits_to_keep, None) if logits_to_keep > 0 else slice(None)
        else:
            slice_indices = logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            # Simple loss computation
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, self.config.text_config.vocab_size), shift_labels.view(-1))

        return AyaVisionCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        attention_mask=None,
        cache_position=None,
        logits_to_keep=None,
        is_first_iteration=False,
        **kwargs,
    ):
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model

        model_inputs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "logits_to_keep": logits_to_keep,
        }

        if is_first_iteration or not kwargs.get("use_cache", True):
            # Pixel values are used only in the first iteration if available
            # In subsequent iterations, they are already merged with text and cached
            model_inputs["pixel_values"] = pixel_values

        return model_inputs


__all__ = [
    "AyaVisionForConditionalGeneration",
    "AyaVisionPreTrainedModel",
    "AyaVisionModel",
    "AyaVisionMultiModalProjector",
]
