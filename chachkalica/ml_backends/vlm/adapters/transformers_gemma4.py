"""Gemma 4 adapter.

Gemma 4's processor takes the image inside the chat message and tokenizes the
whole conversation in ``apply_chat_template`` itself, unlike Qwen's two-step
template-then-processor dance. Its template also has a reasoning mode, switched
off here: a frame answer is a short reply, and a thinking preamble would both
cost tokens and land in the alert text.

The 31B checkpoint is 62 GB in bf16, so on a 24 GB card it only runs 4-bit
(see ``quantization_kwargs``). The vision tower is left unquantized: it is
~550M parameters, a rounding error next to the language model, and it is what
box coordinates come out of.
"""

from __future__ import annotations

from PIL import Image

from .base import VlmAdapter, device_map, quantization_kwargs, torch_dtype

#: Module-name fragments kept in bf16 when quantizing.
_KEEP_UNQUANTIZED = ["vision_tower", "embed_vision", "lm_head"]


class Gemma4Adapter(VlmAdapter):
    def __init__(self, weights: str, quantization: str = ""):
        self.weights = weights
        self.quantization = quantization
        self.label = f"gemma4:{weights}"
        self.model = None
        self.processor = None

    def load(self) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        kwargs = {
            "dtype": torch_dtype(self.quantization),
            "device_map": device_map(),
            **quantization_kwargs(self.quantization, skip_modules=_KEEP_UNQUANTIZED),
        }
        self.model = AutoModelForImageTextToText.from_pretrained(self.weights, **kwargs)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.weights)

    def _inputs(self, image_path: str, prompt: str):
        image = Image.open(image_path).convert("RGB")
        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }]
        return self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", enable_thinking=False,
        ).to(self.model.device)

    def infer(self, image_path: str, prompt: str, max_new_tokens: int) -> str:
        import torch

        inputs = self._inputs(image_path, prompt)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                            do_sample=False)

        trimmed = generated[:, inputs["input_ids"].shape[-1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
