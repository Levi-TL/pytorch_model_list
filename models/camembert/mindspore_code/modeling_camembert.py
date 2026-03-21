"""MindSpore CamemBERT model."""

import math
from typing import Optional, Tuple

from mindspore import Tensor, nn, mint, ops
from mindspore import dtype as mstype

try:
    from configuration_camembert import CamembertConfig
    from utils import (
        PreTrainedModel,
        ACT2FN,
        BaseModelOutput,
        BaseModelOutputWithPooling,
        MaskedLMOutput,
        SequenceClassifierOutput,
        TokenClassifierOutput,
        QuestionAnsweringModelOutput,
        MultipleChoiceModelOutput,
    )
except ImportError:
    from .configuration_camembert import CamembertConfig
    from .utils import (
        PreTrainedModel,
        ACT2FN,
        BaseModelOutput,
        BaseModelOutputWithPooling,
        MaskedLMOutput,
        SequenceClassifierOutput,
        TokenClassifierOutput,
        QuestionAnsweringModelOutput,
        MultipleChoiceModelOutput,
    )


class CamembertEmbeddings(nn.Cell):
    """Construct the embeddings from word, position and token_type embeddings."""

    def __init__(self, config):
        super().__init__()
        self.word_embeddings = mint.nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = mint.nn.Embedding(
            config.max_position_embeddings, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.token_type_embeddings = mint.nn.Embedding(config.type_vocab_size, config.hidden_size)

        self.LayerNorm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

        # position_ids (1, len position emb)
        self.position_ids = mint.arange(config.max_position_embeddings).expand_dims(0)
        self.token_type_ids = mint.zeros(self.position_ids.shape, dtype=mstype.int32)

        self.padding_idx = config.pad_token_id

    def construct(
        self,
        input_ids: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        past_key_values_length: int = 0,
    ) -> Tensor:
        if position_ids is None:
            if input_ids is not None:
                # Create position ids from input token ids
                position_ids = self.create_position_ids_from_input_ids(
                    input_ids, self.padding_idx, past_key_values_length
                )
            else:
                position_ids = self.create_position_ids_from_inputs_embeds(inputs_embeds, self.padding_idx)

        if input_ids is not None:
            input_shape = input_ids.shape
        else:
            input_shape = inputs_embeds.shape[:-1]

        batch_size, seq_length = input_shape

        if token_type_ids is None:
            if hasattr(self, "token_type_ids"):
                buffered_token_type_ids = self.token_type_ids.broadcast_to((position_ids.shape[0], -1))
                buffered_token_type_ids = mint.gather(buffered_token_type_ids, 1, position_ids)
                token_type_ids = buffered_token_type_ids.broadcast_to((batch_size, seq_length))
            else:
                token_type_ids = mint.zeros(input_shape, dtype=mstype.int32)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = inputs_embeds + token_type_embeddings

        position_embeddings = self.position_embeddings(position_ids)
        embeddings = embeddings + position_embeddings

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

    def create_position_ids_from_inputs_embeds(self, inputs_embeds, padding_idx):
        """Create position ids from embeddings directly."""
        input_shape = inputs_embeds.shape[:-1]
        sequence_length = input_shape[1]

        position_ids = mint.arange(
            padding_idx + 1, sequence_length + padding_idx + 1, dtype=mstype.int32
        )
        return position_ids.expand_dims(0).broadcast_to(input_shape)

    def create_position_ids_from_input_ids(self, input_ids, padding_idx, past_key_values_length=0):
        """Create position ids from input ids."""
        mask = input_ids.ne(padding_idx).astype(mstype.int32)
        incremental_indices = (mint.cumsum(mask, 1) + past_key_values_length) * mask
        return incremental_indices.astype(mstype.int32) + padding_idx


class CamembertSelfAttention(nn.Cell):
    """Multi-headed attention mechanism."""

    def __init__(self, config, is_causal: bool = False):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                f"The hidden size ({config.hidden_size}) is not a multiple of the number of attention heads"
            )

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.scaling = self.attention_head_size ** -0.5

        self.query = mint.nn.Linear(config.hidden_size, self.all_head_size)
        self.key = mint.nn.Linear(config.hidden_size, self.all_head_size)
        self.value = mint.nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = mint.nn.Dropout(config.attention_probs_dropout_prob)
        self.is_decoder = config.is_decoder
        self.is_causal = is_causal

    def transpose_for_scores(self, x):
        new_x_shape = x.shape[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.reshape(new_x_shape)
        return mint.permute(x, (0, 2, 1, 3))

    def construct(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        encoder_hidden_states: Optional[Tensor] = None,
        is_cross_attention: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        batch_size, seq_length, _ = hidden_states.shape

        if is_cross_attention and encoder_hidden_states is not None:
            key = self.key(encoder_hidden_states)
            value = self.value(encoder_hidden_states)
            query = self.query(hidden_states)
        else:
            key = self.key(hidden_states)
            value = self.value(hidden_states)
            query = self.query(hidden_states)

        query = self.transpose_for_scores(query)
        key = self.transpose_for_scores(key)
        value = self.transpose_for_scores(value)

        # Take the dot product between "query" and "key" to get raw attention scores
        attention_scores = mint.matmul(query, mint.permute(key, (0, 1, 3, 2))) * self.scaling

        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask

        # Normalize attention scores to probabilities
        attention_probs = mint.nn.functional.softmax(attention_scores, -1)
        attention_probs = self.dropout(attention_probs)

        context_layer = mint.matmul(attention_probs, value)

        context_layer = mint.permute(context_layer, (0, 2, 1, 3))
        new_context_layer_shape = context_layer.shape[:-2] + (self.all_head_size,)
        context_layer = context_layer.reshape(new_context_layer_shape)

        return context_layer, attention_probs


class CamembertSelfOutput(nn.Cell):
    """Output layer for self-attention."""

    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(self, hidden_states: Tensor, input_tensor: Tensor) -> Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class CamembertAttention(nn.Cell):
    """Complete attention module."""

    def __init__(self, config, is_cross_attention: bool = False):
        super().__init__()
        self.self = CamembertSelfAttention(config)
        self.output = CamembertSelfOutput(config)
        self.is_cross_attention = is_cross_attention

    def construct(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        encoder_hidden_states: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        self_outputs, attention_probs = self.self(
            hidden_states,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            is_cross_attention=self.is_cross_attention,
        )
        attention_output = self.output(self_outputs, hidden_states)
        return attention_output, attention_probs


class CamembertIntermediate(nn.Cell):
    """Intermediate feed-forward layer."""

    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.intermediate_size)
        if isinstance(config.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[config.hidden_act]
        else:
            self.intermediate_act_fn = config.hidden_act

    def construct(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class CamembertOutput(nn.Cell):
    """Output layer for transformer block."""

    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(self, hidden_states: Tensor, input_tensor: Tensor) -> Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class CamembertLayer(nn.Cell):
    """Single transformer layer."""

    def __init__(self, config):
        super().__init__()
        self.attention = CamembertAttention(config)
        self.is_decoder = config.is_decoder
        self.add_cross_attention = config.add_cross_attention

        if self.add_cross_attention:
            if not self.is_decoder:
                raise ValueError(f"{self} should be used as a decoder model if cross attention is added")
            self.crossattention = CamembertAttention(config, is_cross_attention=True)

        self.intermediate = CamembertIntermediate(config)
        self.output = CamembertOutput(config)

    def construct(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        encoder_hidden_states: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        self_attention_outputs, attention_probs = self.attention(
            hidden_states,
            attention_mask=attention_mask,
        )
        attention_output = self_attention_outputs

        if self.is_decoder and encoder_hidden_states is not None:
            if not hasattr(self, "crossattention"):
                raise ValueError("Cross-attention layers not found")

            cross_attention_outputs, cross_attention_probs = self.crossattention(
                attention_output,
                attention_mask=None,
                encoder_hidden_states=encoder_hidden_states,
            )
            attention_output = cross_attention_outputs

        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)

        return layer_output, attention_probs


class CamembertEncoder(nn.Cell):
    """Complete transformer encoder."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer = nn.CellList([CamembertLayer(config) for _ in range(config.num_hidden_layers)])

    def construct(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        encoder_hidden_states: Optional[Tensor] = None,
    ) -> BaseModelOutput:
        all_attentions = None

        for layer_module in self.layer:
            hidden_states, layer_attentions = layer_module(
                hidden_states,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
            )

        return BaseModelOutput(last_hidden_state=hidden_states)


class CamembertPooler(nn.Cell):
    """Pooler layer to extract sentence representation."""

    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = mint.tanh

    def construct(self, hidden_states: Tensor) -> Tensor:
        # Pool by taking the hidden state of the first token
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


class CamembertPreTrainedModel(PreTrainedModel):
    """Base class for all CamemBERT models."""

    config_class = CamembertConfig
    base_model_prefix = "roberta"


class CamembertModel(CamembertPreTrainedModel):
    """The bare CamemBERT model."""

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        self.config = config

        self.embeddings = CamembertEmbeddings(config)
        self.encoder = CamembertEncoder(config)
        self.pooler = CamembertPooler(config) if add_pooling_layer else None

        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def construct(
        self,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        encoder_hidden_states: Optional[Tensor] = None,
    ) -> BaseModelOutputWithPooling:
        if (input_ids is None) and (inputs_embeds is None):
            raise ValueError("You must specify either input_ids or inputs_embeds")
        if (input_ids is not None) and (inputs_embeds is not None):
            raise ValueError("You cannot specify both input_ids and inputs_embeds")

        if input_ids is not None:
            input_shape = input_ids.shape
        else:
            input_shape = inputs_embeds.shape[:-1]

        if attention_mask is None:
            if input_ids is not None:
                attention_mask = mint.ones(input_shape, dtype=mstype.int32)
            else:
                attention_mask = mint.ones(input_shape, dtype=mstype.int32)

        # Prepare attention mask
        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape)

        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )

        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            encoder_hidden_states=encoder_hidden_states,
        )
        sequence_output = encoder_outputs.last_hidden_state
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None

        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
        )

    def get_extended_attention_mask(self, attention_mask, input_shape):
        """Make attention mask broadcastable for attention scores."""
        if len(attention_mask.shape) == 3:
            extended_attention_mask = attention_mask.expand_dims(1)
        elif len(attention_mask.shape) == 2:
            extended_attention_mask = attention_mask.expand_dims(1).expand_dims(1)
        else:
            raise ValueError(f"Wrong shape for attention_mask (shape {attention_mask.shape})")

        # Convert to float and apply mask
        extended_attention_mask = extended_attention_mask.astype(mstype.float32)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        return extended_attention_mask


class CamembertLMHead(nn.Cell):
    """Head for masked language modeling."""

    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.decoder = mint.nn.Linear(config.hidden_size, config.vocab_size)
        self.bias = nn.Parameter(mint.zeros(config.vocab_size))

    def construct(self, features: Tensor) -> Tensor:
        x = self.dense(features)
        x = mint.nn.functional.gelu(x)
        x = self.layer_norm(x)
        x = self.decoder(x) + self.bias
        return x


class CamembertForMaskedLM(CamembertPreTrainedModel):
    """CamemBERT model with a masked language modeling head."""

    def __init__(self, config):
        super().__init__(config)

        if config.is_decoder:
            raise ValueError("CamembertForMaskedLM should not be used as a decoder")

        self.lm_head = CamembertLMHead(config)
        self.roberta = CamembertModel(config, add_pooling_layer=False)

        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, new_embeddings):
        self.lm_head.decoder = new_embeddings

    def construct(
        self,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
    ) -> MaskedLMOutput:
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        sequence_output = outputs.last_hidden_state
        prediction_scores = self.lm_head(sequence_output)

        masked_lm_loss = None
        if labels is not None:
            # Compute cross entropy loss
            masked_lm_loss = self.compute_loss(prediction_scores, labels)

        return MaskedLMOutput(
            loss=masked_lm_loss,
            logits=prediction_scores,
        )

    def compute_loss(self, logits, labels):
        """Compute cross entropy loss."""
        batch_size, seq_length, vocab_size = logits.shape
        logits_flat = logits.reshape(-1, vocab_size)
        labels_flat = labels.reshape(-1)

        # Create mask for ignored indices
        mask = labels_flat.ne(-100)
        valid_labels = labels_flat * mask.astype(labels_flat.dtype)

        # Compute negative log likelihood
        log_probs = mint.nn.functional.log_softmax(logits_flat, -1)
        nll_loss = mint.nn.functional.nll_loss(log_probs, valid_labels.astype(mstype.int32), reduction='none')
        nll_loss = nll_loss * mask.astype(nll_loss.dtype)

        return nll_loss.sum() / (mask.astype(mstype.float32).sum() + 1e-8)


class CamembertClassificationHead(nn.Cell):
    """Head for sentence-level classification tasks."""

    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = mint.nn.Dropout(classifier_dropout)
        self.out_proj = mint.nn.Linear(config.hidden_size, config.num_labels)

    def construct(self, features: Tensor) -> Tensor:
        x = features[:, 0, :]  # take <s> token (equiv. to [CLS])
        x = self.dropout(x)
        x = self.dense(x)
        x = mint.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class CamembertForSequenceClassification(CamembertPreTrainedModel):
    """CamemBERT model for sequence classification."""

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.config = config
        self.classifier = CamembertClassificationHead(config)
        self.roberta = CamembertModel(config, add_pooling_layer=False)

        self.post_init()

    def construct(
        self,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
    ) -> SequenceClassifierOutput:
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        sequence_output = outputs.last_hidden_state
        logits = self.classifier(sequence_output)

        loss = None
        if labels is not None:
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1:
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss = self.mse_loss(logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss = self.cross_entropy_loss(logits, labels)
            elif self.config.problem_type == "multi_label_classification":
                loss = self.bce_with_logits_loss(logits, labels)

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
        )

    def mse_loss(self, logits, labels):
        """MSE loss for regression."""
        if self.num_labels == 1:
            return ((logits.squeeze() - labels.squeeze()) ** 2).mean()
        return ((logits - labels) ** 2).mean()

    def cross_entropy_loss(self, logits, labels):
        """Cross entropy loss for classification."""
        batch_size = logits.shape[0]
        logits_flat = logits.reshape(-1, self.num_labels)
        labels_flat = labels.reshape(-1).astype(mstype.int32)
        log_probs = mint.nn.functional.log_softmax(logits_flat, -1)
        return mint.nn.functional.nll_loss(log_probs, labels_flat)

    def bce_with_logits_loss(self, logits, labels):
        """BCE with logits loss for multi-label classification."""
        return -(labels.astype(mstype.float32) * mint.nn.functional.log_sigmoid(logits) +
                 (1 - labels.astype(mstype.float32)) * mint.nn.functional.log_sigmoid(-logits)).mean()


class CamembertForMultipleChoice(CamembertPreTrainedModel):
    """CamemBERT model for multiple choice tasks."""

    def __init__(self, config):
        super().__init__(config)
        self.roberta = CamembertModel(config, add_pooling_layer=True)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)
        self.classifier = mint.nn.Linear(config.hidden_size, 1)

        self.post_init()

    def construct(
        self,
        input_ids: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
    ) -> MultipleChoiceModelOutput:
        num_choices = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]

        flat_input_ids = input_ids.reshape(-1, input_ids.shape[-1]) if input_ids is not None else None
        flat_position_ids = position_ids.reshape(-1, position_ids.shape[-1]) if position_ids is not None else None
        flat_token_type_ids = token_type_ids.reshape(-1, token_type_ids.shape[-1]) if token_type_ids is not None else None
        flat_attention_mask = attention_mask.reshape(-1, attention_mask.shape[-1]) if attention_mask is not None else None
        flat_inputs_embeds = (
            inputs_embeds.reshape(-1, inputs_embeds.shape[-2], inputs_embeds.shape[-1])
            if inputs_embeds is not None
            else None
        )

        outputs = self.roberta(
            flat_input_ids,
            position_ids=flat_position_ids,
            token_type_ids=flat_token_type_ids,
            attention_mask=flat_attention_mask,
            inputs_embeds=flat_inputs_embeds,
        )
        pooled_output = outputs.pooler_output

        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        reshaped_logits = logits.reshape(-1, num_choices)

        loss = None
        if labels is not None:
            log_probs = mint.nn.functional.log_softmax(reshaped_logits, -1)
            loss = mint.nn.functional.nll_loss(log_probs, labels.astype(mstype.int32))

        return MultipleChoiceModelOutput(
            loss=loss,
            logits=reshaped_logits,
        )


class CamembertForTokenClassification(CamembertPreTrainedModel):
    """CamemBERT model for token classification tasks."""

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = mint.nn.Dropout(classifier_dropout)
        self.classifier = mint.nn.Linear(config.hidden_size, config.num_labels)
        self.roberta = CamembertModel(config, add_pooling_layer=False)

        self.post_init()

    def construct(
        self,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
    ) -> TokenClassifierOutput:
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        sequence_output = outputs.last_hidden_state

        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)

        loss = None
        if labels is not None:
            batch_size, seq_length, _ = logits.shape
            logits_flat = logits.reshape(-1, self.num_labels)
            labels_flat = labels.reshape(-1).astype(mstype.int32)
            log_probs = mint.nn.functional.log_softmax(logits_flat, -1)
            loss = mint.nn.functional.nll_loss(log_probs, labels_flat)

        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
        )


class CamembertForQuestionAnswering(CamembertPreTrainedModel):
    """CamemBERT model for question answering tasks."""

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.qa_outputs = mint.nn.Linear(config.hidden_size, config.num_labels)
        self.roberta = CamembertModel(config, add_pooling_layer=False)

        self.post_init()

    def construct(
        self,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        start_positions: Optional[Tensor] = None,
        end_positions: Optional[Tensor] = None,
    ) -> QuestionAnsweringModelOutput:
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        sequence_output = outputs.last_hidden_state

        logits = self.qa_outputs(sequence_output)
        start_logits, end_logits = logits.split(2, -1)
        start_logits = start_logits.squeeze(-1)
        end_logits = end_logits.squeeze(-1)

        total_loss = None
        if start_positions is not None and end_positions is not None:
            if len(start_positions.shape) > 1:
                start_positions = start_positions.squeeze(-1)
            if len(end_positions.shape) > 1:
                end_positions = end_positions.squeeze(-1)

            ignored_index = start_logits.shape[1]
            start_positions = mint.clamp(start_positions, 0, ignored_index)
            end_positions = mint.clamp(end_positions, 0, ignored_index)

            log_probs_start = mint.nn.functional.log_softmax(start_logits, -1)
            log_probs_end = mint.nn.functional.log_softmax(end_logits, -1)

            start_loss = mint.nn.functional.nll_loss(
                log_probs_start, start_positions.astype(mstype.int32)
            )
            end_loss = mint.nn.functional.nll_loss(
                log_probs_end, end_positions.astype(mstype.int32)
            )
            total_loss = (start_loss + end_loss) / 2

        return QuestionAnsweringModelOutput(
            loss=total_loss,
            start_logits=start_logits,
            end_logits=end_logits,
        )


__all__ = [
    "CamembertEmbeddings",
    "CamembertSelfAttention",
    "CamembertSelfOutput",
    "CamembertAttention",
    "CamembertIntermediate",
    "CamembertOutput",
    "CamembertLayer",
    "CamembertEncoder",
    "CamembertPooler",
    "CamembertPreTrainedModel",
    "CamembertModel",
    "CamembertLMHead",
    "CamembertForMaskedLM",
    "CamembertClassificationHead",
    "CamembertForSequenceClassification",
    "CamembertForMultipleChoice",
    "CamembertForTokenClassification",
    "CamembertForQuestionAnswering",
]
