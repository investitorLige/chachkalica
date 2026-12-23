"""The one interface every generative image editor implements.

``edit(image, prompt, seed, params) -> image`` is the whole contract between
this container and the rest of the system. FireRed is the first model behind
it; Qwen-Image-Edit, LongCat or anything else instruction-driven is one more
class and one registry row, with no change to the Django side, the dataset
builder or the validator.

Two promises every editor keeps, because the labels depend on them:

* **The output has the input's exact pixel size.** Editors work at whatever
  resolution their model likes, then resize back. Source boxes are copied onto
  the result unchanged, so a size change would silently misplace every one.
* **A given (image, prompt, seed, params, references) is deterministic** as
  far as the model allows, so the builder's cache key means what it says.

``references`` are extra images the prompt may point at (an object to put
into the scene, say). The image being edited is always "Picture 1" to the
model and the references are "Picture 2", "Picture 3", … in order; the output
is still the size and framing of Picture 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # PIL lives in the backend image only; Django imports this too.
    from PIL import Image


@dataclass
class EditParams:
    negative_prompt: str = " "
    num_inference_steps: int = 40
    true_cfg_scale: float = 4.0


class GenerativeImageEditor:
    """A loaded instruction-driven image editor."""

    #: Set by concrete editors so the service can report what is warm.
    label: str = "editor"

    def load(self) -> None:
        """Bring the model into memory. Called once, before the first edit."""
        raise NotImplementedError

    #: Whether the editor can condition on reference images at all.
    supports_references: bool = False

    def edit(self, image: "Image.Image", prompt: str, seed: int, params: EditParams,
             references: "list[Image.Image] | None" = None) -> "Image.Image":
        """Return ``image`` edited per ``prompt``, at ``image``'s exact size."""
        raise NotImplementedError

    def unload(self) -> None:
        """Release the model's memory. The default is enough for most editors."""

    def describe(self) -> dict:
        """What the service reports about the warm editor (device, dtype, …)."""
        return {"label": self.label}
