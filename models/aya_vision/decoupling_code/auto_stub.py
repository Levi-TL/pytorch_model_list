# Auto stub for AyaVision decoupling
# Provides simplified AutoModel for vision tower and language model

import torch
from torch import nn

from .utils import BaseModelOutputWithPast, BaseModelOutputWithPooling


class _StubVisionModel(nn.Module):
    """Placeholder vision model (SigLIP-like)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_size = getattr(config, "hidden_size", 1152)
        num_heads = getattr(config, "num_attention_heads", 14)
        
        # Ensure hidden_size is divisible by num_heads
        if hidden_size % num_heads != 0:
            head_dim = hidden_size // num_heads
            hidden_size = head_dim * num_heads
        
        num_patches = (config.image_size // config.patch_size) ** 2
        
        # Simple vision encoder stub
        self.patch_embedding = nn.Conv2d(
            in_channels=3, 
            out_channels=hidden_size, 
            kernel_size=config.patch_size, 
            stride=config.patch_size
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, hidden_size))
        self.class_embedding = nn.Parameter(torch.randn(1, 1, hidden_size))
        
        # Simple MLP-based encoder for speed (much faster than full transformer)
        # For testing purposes, a simple feedforward network is sufficient
        self.encoder_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size, eps=config.layer_norm_eps),
            nn.Linear(hidden_size, hidden_size),
        )
        self.post_layernorm = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)

    def forward(self, pixel_values, output_hidden_states=False, return_dict=True, **kwargs):
        batch_size = pixel_values.shape[0]
        
        # Patch embedding
        patch_embeds = self.patch_embedding(pixel_values)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # (B, num_patches, hidden)
        
        # Add class embedding and positional embedding
        class_embeds = self.class_embedding.expand(batch_size, -1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        hidden_states = embeddings + self.pos_embedding[:, :embeddings.size(1), :]
        
        # Encode (simple MLP-based for speed)
        hidden_states = self.encoder_mlp(hidden_states)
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


class _StubLanguageModel(nn.Module):
    """Placeholder language model (Cohere2-like decoder)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_size = getattr(config, "hidden_size", 4096)
        vocab_size = getattr(config, "vocab_size", 256000)
        
        # Embeddings
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        
        # Simple MLP-based model for speed (much faster than full transformer)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size, eps=getattr(config, "layer_norm_eps", 1e-5)),
            nn.Linear(hidden_size, hidden_size),
        )
        
        # Final layer norm
        self.norm = nn.LayerNorm(hidden_size, eps=getattr(config, "layer_norm_eps", 1e-5))

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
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
