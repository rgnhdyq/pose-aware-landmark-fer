"""Decode a user-selected static image in memory, without opening the supplied path."""
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import PureWindowsPath

import numpy as np
from PIL import Image, ImageOps


MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 32_000_000
MAX_FRAME_SIDE = 1920
FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "AVIF")


@dataclass(frozen=True, slots=True, eq=False)
class ImageInput:
    frame: np.ndarray = field(repr=False)
    name: str
    width: int
    height: int


def _filename(name: str) -> str:
    # Also strip Windows drive prefixes and backslashes on non-Windows hosts.
    leaf = PureWindowsPath(name).name
    safe = "".join(c for c in leaf if c.isprintable() and c not in '<>:"|?*')
    return safe[:255].strip(" .") or "图片"


class _InvalidImage(ValueError):
    """Validation messages suitable for the user, unlike decoder exceptions."""


def _check_header(image: Image.Image) -> None:
    if image.format not in FORMATS:
        raise _InvalidImage("仅支持 JPEG、PNG、WebP、BMP 或 AVIF 图片。")
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise _InvalidImage("图片超过 3200 万像素，请缩小后重试。")
    if getattr(image, "is_animated", False) or getattr(image, "n_frames", 1) != 1:
        raise _InvalidImage("不支持动图或多帧图片，请选择静态图片。")


def _frame(image: Image.Image) -> np.ndarray:
    if image.mode.startswith("I;16"):
        # Match the transparent sample at full precision before reducing to 8 bits.
        samples = np.asarray(image)
        gray = np.empty(samples.shape, dtype=np.uint8)
        np.right_shift(samples, 8, out=gray, casting="unsafe")
        if "transparency" in image.info:
            gray[samples == image.info["transparency"]] = 255
        image = Image.fromarray(gray)
    if image.has_transparency_data:
        image = image.convert("RGBA")
    elif image.mode in ("P", "1"):
        image = image.convert("RGB")
    image.thumbnail((MAX_FRAME_SIDE, MAX_FRAME_SIDE), Image.Resampling.LANCZOS)
    if image.mode == "RGBA":
        rgb = Image.new("RGB", image.size, "white")
        rgb.paste(image, mask=image.getchannel("A"))
    else:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
    return np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])


def decode_image(data: bytes, name: str) -> ImageInput:
    """Return a bounded BGR frame and its original dimensions after EXIF rotation."""
    if not isinstance(data, bytes) or not data:
        raise ValueError("图片内容为空或无效，请重新选择图片。")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("图片文件不能超过 20 MB。")
    if not isinstance(name, str):
        raise ValueError("图片文件名无效。")
    try:
        # PNG verify checks chunk integrity, including CRCs skipped by load().
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            with Image.open(BytesIO(data), formats=("PNG",)) as png:
                _check_header(png)
                png.verify()
        with Image.open(BytesIO(data), formats=FORMATS) as image:
            _check_header(image)
            ImageOps.exif_transpose(image, in_place=True)
            width, height = image.size
            return ImageInput(_frame(image), _filename(name), width, height)
    except _InvalidImage:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("图片像素过多，请缩小至 3200 万像素以内。") from exc
    except Exception as exc:
        # The native format plugins report malformed data with different errors.
        raise ValueError("图片损坏或格式不支持，请选择有效的 JPEG、PNG、WebP、BMP 或 AVIF 静态图片。") from exc
