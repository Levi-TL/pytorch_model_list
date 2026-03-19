# Copyright 2023 Bros MindSpore model (simplified)
try:
    from utils import PreTrainedModel, BaseModelOutputWithPast
    from configuration_bros import BrosConfig
except ImportError:
    from .utils import PreTrainedModel, BaseModelOutputWithPast
    from .configuration_bros import BrosConfig

import mindspore
from mindspore import nn, mint

class BrosEmbeddings(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)

    def construct(self, input_ids):
        seq_length = input_ids.shape[1]
        position_ids = mint.arange(seq_length).expand_dims(0)
        word_embeds = self.word_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        embeddings = word_embeds + position_embeds
        embeddings = self.LayerNorm(embeddings)
        return embeddings

class BrosModel(PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = BrosEmbeddings(config)
        self.pooler = mint.nn.Linear(config.hidden_size, config.hidden_size)

    def construct(self, input_ids):
        embedding_output = self.embeddings(input_ids)
        pooled = self.pooler(embedding_output[:, 0])
        return BaseModelOutputWithPast(last_hidden_state=embedding_output)

class BrosForTokenClassification(PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bros = BrosModel(config)
        self.classifier = mint.nn.Linear(config.hidden_size, 8)  # num_labels=8

    def construct(self, input_ids):
        outputs = self.bros(input_ids)
        logits = self.classifier(outputs.last_hidden_state)
        return logits

__all__ = ["BrosConfig", "BrosModel", "BrosForTokenClassification"]
