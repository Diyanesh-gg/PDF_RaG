"""PDF text extraction, OCR and passage segmentation."""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pymupdf


@dataclass(frozen=True)
class Passage:
    file: str
    page: int
    method: str
    text: str

    @property
    def source(self):
        return f"{self.file}, p. {self.page} ({self.method})"


def clean(text):
    text = unicodedata.normalize("NFKC", text).replace("\xad", "")
    text = re.sub(r"(?<=\w)-\s*\n(?=[a-z])", "", text)
    return " ".join(text.split())


@lru_cache(maxsize=1)
def engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def recognize(page):
    scale = min(3, 3000 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
    pixels = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    rows, _ = engine()(pixels[:, :, ::-1].copy())
    return [clean(line) for _, line, score in rows or [] if float(score) >= 0.65]


def segments(text):
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text):
        words = sentence.split()
        for i in range(0, len(words), 75):
            yield " ".join(words[i : i + 95])
            if i + 95 >= len(words):
                break


def extract(
    name: str, data: bytes, force: bool = False
) -> tuple[list[Passage], list[str]]:
    passages, warnings = [], []
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                return [], [f"{name} is locked. Upload an unlocked copy."]
            for page in doc:
                number = page.number + 1
                label = f"{name}, p. {number}"
                native = ""
                scan = True
                try:
                    native = clean(page.get_text("text", sort=True))
                    if native.count("\ufffd") > len(native) * 0.02:
                        native = ""
                    scan = force or len(native) < 40 or bool(page.get_image_info())
                except (RuntimeError, ValueError, OSError, pymupdf.FileDataError):
                    warnings.append(f"{label} has a damaged text layer.")
                parts = [("text", native)]
                if scan:
                    try:
                        lines = recognize(page)
                        novel = [
                            s for s in lines if s.casefold() not in native.casefold()
                        ]
                        parts.append(("OCR", " ".join(novel)))
                        if not lines:
                            warnings.append(f"{label} yielded no confident OCR text.")
                    except Exception as exc:  # noqa: BLE001 - isolate native OCR failures per page
                        warnings.append(f"{label} OCR failed ({type(exc).__name__}).")
                for method, content in parts:
                    passages.extend(
                        Passage(name, number, method, s) for s in segments(content)
                    )
    except (RuntimeError, ValueError, OSError, pymupdf.FileDataError) as exc:
        warnings.append(f"{name} could not be fully read ({type(exc).__name__}).")
    return passages, warnings
