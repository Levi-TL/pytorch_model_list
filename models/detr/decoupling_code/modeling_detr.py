# Copyright 2021 DETR model - decoupled PyTorch version (simplified)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    DetrModelOutput,
    logging, relu
)
from configuration_detr import DetrConfig

logger = logging.get_logger(__name__)

class DetrSinePositionEmbedding(nn.Module):
    """Sinusoidal position encoding for DETR."""
    def __init__(self, d_model=256, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, pixel_values, mask=None):
        if mask is None:
            mask = torch.zeros((pixel_values.shape[0], pixel_values.shape[2], pixel_values.shape[3]), 
                               device=pixel_values.device, dtype=torch.bool)
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.d_model // 2, dtype=torch.float32, device=pixel_values.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.d_model)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos

class DetrBackbone(nn.Module):
    """Simplified backbone (ResNet-like)."""
    def __init__(self, num_channels=3, d_model=256):
        super().__init__()
        # Simplified backbone
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Simplified stages - stride 1 for these layers to maintain spatial size
        self.layer1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),  # Changed stride to 1
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),  # Changed stride to 1
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        
        self.proj = nn.Conv2d(256, d_model, kernel_size=1)

    def forward(self, pixel_values):
        x = self.conv1(pixel_values)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.proj(x)
        return x

class DetrEncoder(nn.Module):
    """Simplified transformer encoder for DETR."""
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.encoder_attention_heads,
                dim_feedforward=config.encoder_ffn_dim,
                dropout=config.dropout,
                activation=config.activation_function,
                batch_first=True
            ) for _ in range(config.encoder_layers)
        ])

    def forward(self, hidden_states, pos_embed=None):
        # Add position embedding
        if pos_embed is not None:
            hidden_states = hidden_states + pos_embed
        
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        
        return hidden_states

class DetrDecoder(nn.Module):
    """Simplified transformer decoder for DETR."""
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=config.d_model,
                nhead=config.decoder_attention_heads,
                dim_feedforward=config.decoder_ffn_dim,
                dropout=config.dropout,
                activation=config.activation_function,
                batch_first=True
            ) for _ in range(config.decoder_layers)
        ])

    def forward(self, hidden_states, encoder_hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states, encoder_hidden_states)
        return hidden_states

class DetrModel(PreTrainedModel):
    """DETR model for object detection"""
    config_class = DetrConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        
        # Backbone
        self.backbone = DetrBackbone(config.num_channels, config.d_model)
        
        # Position encoding
        self.position_embedding = DetrSinePositionEmbedding(config.d_model)
        
        # Transformer encoder-decoder
        self.encoder = DetrEncoder(config)
        self.decoder = DetrDecoder(config)
        
        # Object queries
        self.query_position_embeddings = nn.Embedding(config.num_queries, config.d_model)
        
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.init_std)

    def forward(self, pixel_values):
        batch_size = pixel_values.shape[0]
        
        # Backbone
        features = self.backbone(pixel_values)
        _, _, H, W = features.shape
        
        # Position encoding - generate for feature map size, not original image
        dummy_features = torch.zeros((batch_size, 3, H, W), device=pixel_values.device, dtype=pixel_values.dtype)
        pos_embed = self.position_embedding(dummy_features)
        pos_embed = pos_embed.flatten(2).permute(0, 2, 1)
        
        # Flatten spatial dimensions
        features = features.flatten(2).permute(0, 2, 1)
        
        # Encoder
        encoder_hidden_states = self.encoder(features, pos_embed)
        
        # Object queries
        query_embeds = self.query_position_embeddings.weight.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Decoder
        decoder_hidden_states = self.decoder(query_embeds, encoder_hidden_states)
        
        return DetrModelOutput(
            last_hidden_state=decoder_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
        )

__all__ = [
    "DetrConfig",
    "DetrModel",
]
