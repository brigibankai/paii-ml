"""
OCR support via Tesseract. Turns images — or PDF pages with no
extractable text layer (scanned documents) — into plain text, so they
flow through the same chunk -> embed -> index pipeline as any other
text source. Nothing downstream (db.py, app.py's add_bulk) knows or
cares that a chunk's text came from OCR instead of a PDF text layer.
"""

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

logger = logging.getLogger(__name__)


class OCRProcessor:
    """Thin wrapper around pytesseract/Tesseract.

    Requires the Tesseract binary to be installed separately — pytesseract
    is just a Python wrapper around the `tesseract` command-line tool, it
    doesn't bundle the engine itself:
        macOS:          brew install tesseract
        Debian/Ubuntu:  apt install tesseract-ocr
    """

    def __init__(self, lang: str = "eng"):
        try:
            import pytesseract
        except ImportError:
            raise ImportError(
                "pytesseract not installed. Run: pip install -e '.[ocr]' "
                "(this also requires the Tesseract binary itself — see "
                "this class's docstring for how to install it)."
            )

        self._pytesseract = pytesseract
        self.lang = lang
        self._check_binary()

    def _check_binary(self) -> None:
        try:
            self._pytesseract.get_tesseract_version()
        except EnvironmentError as exc:
            raise EnvironmentError(
                "pytesseract is installed but the Tesseract binary isn't on "
                "your PATH. Install it separately: `brew install tesseract` "
                "on macOS, `apt install tesseract-ocr` on Debian/Ubuntu."
            ) from exc

    def extract_text(self, image: "PILImage") -> str:
        """Run OCR on a single in-memory image, return the recognized text."""
        return self._pytesseract.image_to_string(image, lang=self.lang)

    def extract_text_from_path(self, image_path: str) -> str:
        """Run OCR on an image file (png/jpg/tiff/...)."""
        from PIL import Image

        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        with Image.open(path) as img:
            return self.extract_text(img)
