"""Material textures from photos (Texture Studio).

  pipeline   the standard OpenCV extraction (default, no AI): region → perspective → pattern → alignment →
             distortion → light → tile and seamless joins → quality checks
  ai         optional, only when the person chooses it: a vision model reads the photo (structured answer), OpenCV
             carries out its instructions, and only if that cannot recover the texture an image model redraws it,
             labelled as an AI approximation and checked by the same deterministic quality checks
"""

from .common import TextureError, encode
from .pipeline import VERSION, Result, run

__all__ = ["Result", "TextureError", "VERSION", "encode", "run"]
