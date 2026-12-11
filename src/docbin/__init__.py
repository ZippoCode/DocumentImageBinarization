"""Document image binarization with Fast Fourier Convolution."""

from docbin.inference import Binarizer
from docbin.models import build_model

__all__ = ["Binarizer", "build_model", "__version__"]
__version__ = "0.1.0"
