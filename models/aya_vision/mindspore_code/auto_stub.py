# Auto stub for AyaVision MindSpore
# Provides simplified AutoModel for vision tower and language model

import mindspore
from mindspore import nn, mint

from .utils import BaseModelOutputWithPast, BaseModelOutputWithPooling


class _StubVisionModel(nn.Cell):
    """Placeholder vision model (SigLIP-like)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_size = getattr(config, "hidden_size", 1024)
        
        num_patches = (config.image_size // config.patch_size) ** 2
        
        # Simple vision encoder stub
        self.patch_embedding = nn.Conv2d(
            in_channels=3, 
            out_channels=hidden_size, 
            kernel_size=config.patch_size, 
            stride=config.patch_size,
            pad_mode="valid"
        )
        self.pos_embedding = mindspore.Parameter(mint.randn(1, num_patches + 1, hidden_size))
        self.class_embedding = mindspore.Parameter(mint.randn(1, 1, hidden_size))
        
        # Simple MLP-based encoder for speed
        self.encoder_mlp = nn.SequentialCell([
            mint.nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            mint.nn.LayerNorm((hidden_size,), eps=config.layer_norm_eps),
            mint.nn.Linear(hidden_size, hidden_size),
        ])
        self.post_layernorm = mint.nn.LayerNorm((hidden_size,), eps=config.layer_norm_eps)

    def construct(self, pixel_values, output_hidden_states=False, return_dict=True, **kwargs):
        batch_size = pixel_values.shape[0]
        
        # Patch embedding
        patch_embeds = self.patch_embedding(pixel_values)
        # Reshape: (B, C, H, W) -> (B, H*W, C)
        patch_embeds = patch_embeds.view(batch_size, self.config.hidden_size, -1).transpose(0, 2, 1)
        
        # Add class embedding and positional embedding
        class_embeds = mint.broadcast_to(self.class_embedding, (batch_size, 1, self.config.hidden_size))
        embeddings = mint.cat([class_embeds, patch_embeds], dim=1)
        embeddings = embeddings + self.pos_embedding[:, :embeddings.shape[1], :]
        
        # Encode (simple MLP-based for speed)
        hidden_states = self.encoder_mlp(embeddings)
        hidden_states = self.post_layernorm(hidden_states)
        
        # Pooler output (CLS token)
        pooler_output = hidden_states[:, 0, :]
        pooler_output = self.post_layernorm(pooler_output)
        
        if not return_dict:
            return (hidden_states, pooler_output)
        
        # Create hidden states list if requested
        all_hidden_states = None
        if output_hidden_states:
            all_hidden_states = [embeddings, hidden_states]
        
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=pooler_output,
            hidden_states=all_hidden_states,
        )


class _StubLanguageModel(nn.Cell):
    """Placeholder language model (Cohere2-like decoder)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_size = getattr(config, "hidden_size", 1024)
        vocab_size = getattr(config, "vocab_size", 1000)
        
        # Embeddings
        self.embed_tokens = mint.nn.Embedding(vocab_size, hidden_size)
        
        # Simple MLP-based model for speed
        self.mlp = nn.SequentialCell([
            mint.nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            mint.nn.LayerNorm((hidden_size,), eps=getattr(config, "layer_norm_eps", 1e-5)),
            mint.nn.Linear(hidden_size, hidden_size),
        ])
        
        # Final layer norm
        self.norm = mint.nn.LayerNorm((hidden_size,), eps=getattr(config, "layer_norm_eps", 1e-5))

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def construct(
        self,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        return_dict=True,
        **kwargs,
    ):
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            raise ValueError("inputs_embeds must be provided")
        
        # Simple forward through MLP
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.norm(hidden_states)
        
        if not return_dict:
            return (hidden_states,)
        
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
        )


class AutoModel:
    """Stub AutoModel for loading vision and language models from config."""
    
    @staticmethod
    def from_config(config):
        """Create model from config."""
        model_type = getattr(config, "model_type", None)
        
        if model_type == "siglip_vision_model":
            return _StubVisionModel(config)
        elif model_type in ["cohere", "cohere2"]:
            return _StubLanguageModel(config)
        else:
            # Default to language model
            return _StubLanguageModel(config)


__all__ = ["AutoModel"]
