# Copyright 2023 Bros model - decoupled PyTorch version (simplified)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Absolute imports within package
import sys
import os
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import PreTrainedModel, BaseModelOutputWithPast, logging
from configuration_bros import BrosConfig

logger = logging.get_logger(__name__)

class BrosEmbeddings(nn.Module):
    """Bros embeddings with text + bbox"""
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))

    def forward(self, input_ids, bbox=None, token_type_ids=None, position_ids=None):
        input_shape = input_ids.size()
        seq_length = input_shape[1]
        
        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]
        
        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=input_ids.device)
        
        word_embeds = self.word_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        token_type_embeds = self.token_type_embeddings(token_type_ids)
        
        embeddings = word_embeds + position_embeds + token_type_embeds
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class BrosSelfAttention(nn.Module):
    """Bros self-attention"""
    def __init__(self, config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout_output = nn.Dropout(config.hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask=None):
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask
        
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_context_layer_shape)
        
        output = self.dense(context_layer)
        output = self.dropout_output(output)
        output = self.LayerNorm(output + hidden_states)
        return output

class BrosMLP(nn.Module):
    """Bros FFN"""
    def __init__(self, config):
        super().__init__()
        self.dense_1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.dense_2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states):
        output = self.dense_1(hidden_states)
        output = F.gelu(output)
        output = self.dense_2(output)
        output = self.dropout(output)
        output = self.LayerNorm(output + hidden_states)
        return output

class BrosLayer(nn.Module):
    """Bros transformer layer"""
    def __init__(self, config):
        super().__init__()
        self.attention = BrosSelfAttention(config)
        self.mlp = BrosMLP(config)

    def forward(self, hidden_states, attention_mask=None):
        attention_output = self.attention(hidden_states, attention_mask)
        layer_output = self.mlp(attention_output)
        return layer_output

class BrosPreTrainedModel(PreTrainedModel):
    """Base class for Bros"""
    config_class = BrosConfig
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

class BrosModel(BrosPreTrainedModel):
    """Bros base model"""
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = BrosEmbeddings(config)
        self.encoder = nn.ModuleList([BrosLayer(config) for _ in range(config.num_hidden_layers)])
        self.pooler = nn.Linear(config.hidden_size, config.hidden_size)
        self.pooler_activation = nn.Tanh()
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def forward(self, input_ids, bbox=None, attention_mask=None, token_type_ids=None):
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask = (1.0 - attention_mask) * -10000.0
        
        embedding_output = self.embeddings(input_ids, bbox, token_type_ids)
        
        hidden_states = embedding_output
        for layer in self.encoder:
            hidden_states = layer(hidden_states, attention_mask)
        
        pooled_output = self.pooler_activation(self.pooler(hidden_states[:, 0]))
        
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
        )

class BrosForTokenClassification(BrosPreTrainedModel):
    """Bros for token classification"""
    def __init__(self, config):
        super().__init__(config)
        self.bros = BrosModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def forward(self, input_ids, bbox=None, attention_mask=None, token_type_ids=None, labels=None):
        outputs = self.bros(input_ids, bbox, attention_mask, token_type_ids)
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)
        return logits

__all__ = [
    "BrosConfig",
    "BrosPreTrainedModel",
    "BrosModel",
    "BrosForTokenClassification",
]
