# Auto stub for AyaVision model - decoupled version
# Provides simple stub implementations for Auto classes

from .configuration_aya_vision import AyaVisionConfig
from .modeling_aya_vision import AyaVisionForConditionalGeneration, AyaVisionModel


class AutoModel:
    """Stub for AutoModel"""
    @classmethod
    def from_config(cls, config):
        """Create a model from config"""
        if hasattr(config, "model_type"):
            if config.model_type == "aya_vision":
                return AyaVisionModel(config)
        # For vision or text sub-configs
        return None


class AutoConfig:
    """Stub for AutoConfig"""
    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        """Load config from pretrained"""
        return AyaVisionConfig.from_pretrained(model_name, **kwargs)


class AutoProcessor:
    """Stub for AutoProcessor"""
    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        """Load processor from pretrained"""
        class SimpleProcessor:
            def __init__(self):
                self.tokenizer = SimpleTokenizer()

            def __call__(self, *args, **kwargs):
                return {}

            def apply_chat_template(self, *args, **kwargs):
                return {}

        return SimpleProcessor()


class SimpleTokenizer:
    """Simple tokenizer stub"""
    def __init__(self):
        self.vocab_size = 256000

    def decode(self, ids, **kwargs):
        return ""

    def encode(self, text, **kwargs):
        return []


__all__ = ["AutoModel", "AutoConfig", "AutoProcessor"]
