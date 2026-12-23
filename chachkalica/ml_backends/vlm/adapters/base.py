"""The one interface every VLM adapter implements.

Deliberately tiny. ``infer(image_path, prompt, max_new_tokens) -> str`` is the
entire contract between this container and the rest of the system, which is what
makes adding a second backend (Ollama) a matter of writing one class rather than
touching the worker, the HTTP client, the models, or the admin.

Frames arrive as *paths* on the shared ``data/`` mount rather than as bytes over
the wire — the convention the trainer's ``/predict_image`` and the camera
live-inference path already follow.
"""

from __future__ import annotations


class VlmAdapter:
    """A loaded vision-language model that can answer a question about an image."""

    #: Set by concrete adapters so the service can report what is warm.
    label: str = "vlm"

    def load(self) -> None:
        """Bring the model into memory. Called once, before the first infer."""
        raise NotImplementedError

    def infer(self, image_path: str, prompt: str, max_new_tokens: int) -> str:
        """Answer ``prompt`` about the image at ``image_path``."""
        raise NotImplementedError

    def score_yes_no(self, image_path: str, prompt: str,
                     max_new_tokens: int = 8) -> tuple[str, float | None]:
        """Answer a yes/no ``prompt`` and return ``(text, P(yes))``.

        The confidence comes from the model's own next-token distribution, not
        from a number it writes: at the first generated position that is a
        yes/no token, P(yes) is ``softmax`` over the yes-variants against the
        no-variants. That is a real, thresholdable score, which a "rate your
        confidence 0-100" answer is not (models cluster those at 80-95 whether
        right or wrong).

        Works for any adapter that exposes ``model``, ``processor`` and
        ``_inputs(image_path, prompt)`` (the transformers ones). ``P(yes)`` is
        None when the answer never contained a yes/no token.
        """
        if not hasattr(self, "_inputs"):
            raise NotImplementedError(
                f"{self.label}: this backend cannot report token probabilities, "
                f"so it cannot run a confidence-scored eval")
        import torch

        inputs = self._inputs(image_path, prompt)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                return_dict_in_generate=True, output_scores=True, output_logits=True,
            )
        prompt_len = inputs["input_ids"].shape[-1]
        generated = out.sequences[0, prompt_len:]
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        steps = getattr(out, "logits", None) or out.scores
        return text, yes_probability(generated, steps, tokenizer)


#: Spellings whose single-token forms count as "yes" / "no".
_YES = ("yes", "Yes", "YES")
_NO = ("no", "No", "NO")
_answer_ids_cache: dict[int, tuple[frozenset, frozenset]] = {}


def _single_token_ids(tokenizer, words) -> set[int]:
    ids = set()
    for word in words:
        for variant in (word, " " + word):
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            if len(encoded) == 1:
                ids.add(encoded[0])
    return ids


def answer_token_ids(tokenizer) -> tuple[frozenset, frozenset]:
    """The token ids that spell yes and no for this tokenizer (cached)."""
    key = id(tokenizer)
    if key not in _answer_ids_cache:
        yes, no = _single_token_ids(tokenizer, _YES), _single_token_ids(tokenizer, _NO)
        _answer_ids_cache[key] = (frozenset(yes - no), frozenset(no - yes))
    return _answer_ids_cache[key]


def yes_probability(generated, steps, tokenizer) -> float | None:
    """P(yes) at the first generated step that chose a yes or no token.

    Searching for that step, rather than reading step 0, tolerates a template
    that opens the turn with a channel marker or whitespace token. Only the
    yes and no masses are compared, so probability spent on "Sure" or a
    newline does not dilute the score.
    """
    import torch

    yes_ids, no_ids = answer_token_ids(tokenizer)
    if not yes_ids or not no_ids:
        return None
    for step, logits in enumerate(steps):
        if step >= len(generated):
            break
        token = int(generated[step])
        if token not in yes_ids and token not in no_ids:
            continue
        logp = torch.log_softmax(logits[0].float(), dim=-1)
        log_yes = torch.logsumexp(logp[list(yes_ids)], dim=0)
        log_no = torch.logsumexp(logp[list(no_ids)], dim=0)
        return float(torch.sigmoid(log_yes - log_no))
    return None


def torch_dtype(quantization: str):
    """The dtype to load in when not quantizing.

    bf16 where the GPU supports it, fp16 otherwise, fp32 on CPU — VLMs are large
    enough that fp32 on a shared GPU is rarely the right default.
    """
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def quantization_kwargs(quantization: str, skip_modules: list[str] | None = None) -> dict:
    """``from_pretrained`` kwargs for an optional bitsandbytes quantization.

    4-bit is NF4 with bf16 compute: bitsandbytes' own defaults (FP4, fp32
    compute) are both less accurate and slower. ``skip_modules`` names modules
    to leave in full precision, e.g. a vision tower.
    """
    if not quantization:
        return {}
    import torch
    from transformers import BitsAndBytesConfig

    extra = {"llm_int8_skip_modules": skip_modules} if skip_modules else {}
    if quantization == "8bit":
        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True, **extra)}
    if quantization == "4bit":
        compute = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                   else torch.float16)
        return {"quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute,
            bnb_4bit_use_double_quant=True, **extra)}
    raise ValueError(f"unknown quantization: {quantization!r}")


def device_map() -> str:
    import torch

    return "auto" if torch.cuda.is_available() else "cpu"
