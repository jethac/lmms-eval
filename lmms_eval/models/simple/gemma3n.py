from transformers import AutoModelForImageTextToText

from lmms_eval.api.registry import register_model
from lmms_eval.models.simple.gemma4 import Gemma4


@register_model("gemma3n")
class Gemma3n(Gemma4):
    """
    Gemma 3n model wrapper with text, image, and audio input support.

    Example:
        python -m lmms_eval --model gemma3n --model_args pretrained=google/gemma-3n-E4B-it --tasks librispeech_test_clean
    """

    def __init__(self, pretrained: str = "google/gemma-3n-E4B-it", **kwargs) -> None:
        super().__init__(pretrained=pretrained, **kwargs)

    def _load_model(self, pretrained: str, **model_kwargs):
        return AutoModelForImageTextToText.from_pretrained(pretrained, **model_kwargs)
