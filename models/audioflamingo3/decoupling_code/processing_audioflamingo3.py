# Copyright 2025 NVIDIA CORPORATION and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import numpy as np
import torch

from .utils import (
    BatchFeature,
    ProcessingKwargs,
    ProcessorMixin,
    TextInput,
    AudioInput,
    make_list_of_audio,
    logging,
)


logger = logging.get_logger(__name__)


class AudioFlamingo3ProcessorKwargs(ProcessingKwargs):
    _defaults = {
        "text_kwargs": {
            "padding": True,
        },
        "audio_kwargs": {
            "sampling_rate": 16000,
            "chunk_length": 30.0,
            "return_attention_mask": True,
            "padding": "max_length",
        },
        "common_kwargs": {
            "return_tensors": "pt",
            "padding_side": "left",
        },
    }


class AudioFlamingo3Processor(ProcessorMixin):
    r"""
    Constructs an AudioFlamingo3 processor which wraps an AudioFlamingo3 feature extractor and an AudioFlamingo3
    tokenizer into a single processor.

    [`AudioFlamingo3Processor`] offers all the functionalities of feature extraction and tokenization.

    Args:
            feature_extractor: The feature extractor is a required input.
            tokenizer: The tokenizer is a required input.
            chat_template (`Optional[str]`, *optional*):
                The Jinja template to use for formatting the conversation. If not provided, the tokenizer's default chat
                template will be used.
            audio_token (`Optional[str]`, *optional*, defaults to `"<sound>"`):
                Special token used to represent audio inputs in the chat template.
            default_transcription_prompt (`str`, *optional*, defaults to `"Transcribe the input speech."`):
                Default prompt to use for transcription tasks when applying transcription requests.
            max_audio_len (`int`, *optional*, defaults to 600):
                Maximum length of audio sequences in seconds. Audio longer than this will be truncated.
    """

    def __init__(
        self,
        feature_extractor,
        tokenizer,
        chat_template=None,
        audio_token="<sound>",
        default_transcription_prompt="Transcribe the input speech.",
        max_audio_len=600,
    ):
        self.audio_token = audio_token
        self.audio_token_id = tokenizer.convert_tokens_to_ids(audio_token) if hasattr(tokenizer, 'convert_tokens_to_ids') else 0
        self.default_transcription_prompt = default_transcription_prompt
        self.max_audio_len = max_audio_len
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.chat_template = chat_template

    def _get_audio_token_length(self, audio_lengths: "torch.Tensor") -> "torch.Tensor":
        conv_output_lengths = (audio_lengths - 1) // 2 + 1  # After conv2 downsampling
        audio_tokens_lengths = (conv_output_lengths - 2) // 2 + 1  # After avg pooling
        return audio_tokens_lengths

    def __call__(
        self,
        text: TextInput | list = None,
        audio: AudioInput | None = None,
        output_labels: bool | None = False,
        **kwargs,
    ) -> BatchFeature:
        r"""
        Main method to prepare one or several text sequence(s) and audio waveform(s) for the model. This
        method expands `<sound>` placeholders in the text based on the post-pool frame counts of the
        audio windows, then tokenizes the provided strings as-is, and extracts log-mel features.
        If `audio` is `None`, no audio processing is performed and the text is tokenized as-is (LM-only behavior).

        Args:
            text (`str` or `list[str]`):
                Input sequence or batch of sequences.
            audio (`np.ndarray` or `list[np.ndarray]`):
                Input audio or batch of audios as NumPy arrays. If provided, there must be as many `text` inputs as
                `audio` inputs.
            output_labels (bool, *optional*, default=False):
                Whether to return labels for training.

        Returns:
            [`BatchFeature`]: A dictionary with tokenized text (`input_ids`, `attention_mask`) and
            audio features (`input_features`, `input_features_mask`).
        """

        if text is None:
            text = []

        if isinstance(text, str):
            text = [text]
        elif not (isinstance(text, (list, tuple)) and all(isinstance(t, str) for t in text)):
            raise ValueError("Invalid input text. Please provide a string, or a list of strings")

        audio_inputs = {}
        if audio is not None:
            audio = make_list_of_audio(audio)
            if len(text) != len(audio):
                raise ValueError(f"Got {len(text)} text but {len(audio)} audios; they must match 1:1.")

            # Determine number of chunks per sample, and flatten
            sampling_rate = kwargs.get("sampling_rate", 16000)
            chunk_length = kwargs.get("chunk_length", 30.0)
            window_size = int(sampling_rate * chunk_length)
            max_windows = int(self.max_audio_len // chunk_length)

            per_sample_windows: list = []
            flat_chunks: list = []

            for audio_el in audio:
                n_samples = int(audio_el.shape[0])
                n_win = max(1, (n_samples + window_size - 1) // window_size)
                if n_win > max_windows:
                    n_win = max_windows
                per_sample_windows.append(n_win)

                time_cap = min(n_samples, n_win * window_size)
                for i in range(n_win):
                    start = i * window_size
                    end = min((i + 1) * window_size, time_cap)
                    flat_chunks.append(audio_el[start:end])

            # Feature extraction
            audio_inputs = self._extract_features(flat_chunks, **kwargs)
            padding_mask = audio_inputs.pop("attention_mask", None)
            if padding_mask is not None:
                audio_inputs["input_features_mask"] = padding_mask

                # Compute sequence lengths token counting
                audio_lengths = torch.stack([s.sum() for s in torch.split(padding_mask.sum(-1), per_sample_windows)])
                audio_tokens_lengths = self._get_audio_token_length(audio_lengths)

                # expand audio tokens in text
                for i, audio_length in enumerate(audio_tokens_lengths):
                    expanded = re.sub(re.escape(self.audio_token), self.audio_token * int(audio_length), text[i])
                    text[i] = expanded

        # Tokenize
        text_inputs = self._tokenize(text, **kwargs)

        data = {**text_inputs, **audio_inputs}
        if output_labels:
            labels = data["input_ids"].clone() if "input_ids" in data else None
            if labels is not None:
                labels[labels == self.audio_token_id] = -100
                if hasattr(self.tokenizer, 'pad_token_id'):
                    labels[labels == self.tokenizer.pad_token_id] = -100
                data["labels"] = labels

        return BatchFeature(data=data)

    def _extract_features(self, audio_chunks, **kwargs):
        """Stub for feature extraction."""
        # Simplified feature extraction - returns dummy features
        # In practice, this should use a proper feature extractor like WhisperFeatureExtractor
        num_mel_bins = kwargs.get("num_mel_bins", 128)
        max_length = max([len(chunk) for chunk in audio_chunks]) if audio_chunks else 3000

        batch_size = len(audio_chunks)
        features = []
        masks = []

        for chunk in audio_chunks:
            # Simplified: create dummy log-mel features
            # Real implementation should compute actual log-mel spectrogram
            seq_len = min(len(chunk) // 160, 3000)  # 16kHz, 10ms hop -> 160 samples per frame
            feat = torch.randn(num_mel_bins, seq_len)
            mask = torch.ones(seq_len)
            features.append(feat)
            masks.append(mask)

        # Pad to max length
        max_seq_len = max([f.shape[1] for f in features]) if features else 1
        padded_features = []
        padded_masks = []

        for feat, mask in zip(features, masks):
            if feat.shape[1] < max_seq_len:
                pad_len = max_seq_len - feat.shape[1]
                feat = torch.nn.functional.pad(feat, (0, pad_len))
                mask = torch.nn.functional.pad(mask, (0, pad_len))
            padded_features.append(feat)
            padded_masks.append(mask)

        if padded_features:
            input_features = torch.stack(padded_features)
            attention_mask = torch.stack(padded_masks)
        else:
            input_features = torch.randn(batch_size, num_mel_bins, 3000)
            attention_mask = torch.ones(batch_size, 3000)

        return {
            "input_features": input_features,
            "attention_mask": attention_mask,
        }

    def _tokenize(self, text, **kwargs):
        """Stub for tokenization."""
        # Simplified tokenization
        # In practice, this should use a proper tokenizer like Qwen2TokenizerFast
        max_length = kwargs.get("max_length", 512)
        padding = kwargs.get("padding", True)

        batch_size = len(text)
        # Dummy tokenization - return random token IDs
        input_ids = torch.randint(0, 32000, (batch_size, max_length))
        attention_mask = torch.ones(batch_size, max_length)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    @property
    def model_input_names(self) -> list:
        tok_names = self.tokenizer.model_input_names if hasattr(self.tokenizer, 'model_input_names') else ["input_ids"]
        fea_names = self.feature_extractor.model_input_names if hasattr(self.feature_extractor, 'model_input_names') else ["input_features"]
        return list(dict.fromkeys(tok_names + fea_names + ["input_features_mask"]))

    def batch_decode(self, *args, strip_prefix=False, **kwargs):
        """
        Forward arguments to tokenizer's batch_decode and optionally remove the assistant framing the model
        was trained to produce.

        AF3 transcription requests respond with sentences such as `"The spoken content of the audio is \"...\"."`.
        Setting `strip_prefix=True` trims the fixed prefix for just the transcription text.
        """
        if hasattr(self.tokenizer, 'batch_decode'):
            decoded = self.tokenizer.batch_decode(*args, **kwargs)
        else:
            decoded = [""]

        if strip_prefix:
            decoded = [self._strip_assistant_prefix_and_quotes(text) for text in decoded]
        return decoded

    def _strip_assistant_prefix_and_quotes(self, text: str) -> str:
        """
        Remove the assistant prefix and surrounding quotes from a decoded transcription string.
        """

        stripped = text.strip()

        for prefix in (
            "The spoken content of the audio is",
            "The transcription of the audio is",
        ):
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix):].strip()
                break

        if stripped.endswith("."):
            stripped = stripped[:-1].strip()

        if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
            stripped = stripped[1:-1].strip()

        return stripped


__all__ = ["AudioFlamingo3Processor"]
