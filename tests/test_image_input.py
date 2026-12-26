"""All image fixtures are generated in memory."""
from io import BytesIO
import struct
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image, features

from core import image_input as images


def encode(im, fmt="PNG", **options):
    stream = BytesIO()
    im.save(stream, fmt, **options)
    return stream.getvalue()


class ImageInputTests(unittest.TestCase):
    def test_five_static_formats_are_decoded_by_content_in_bgr(self):
        for fmt in ("JPEG", "PNG", "WEBP", "BMP", "AVIF"):
            with self.subTest(fmt=fmt):
                if fmt in ("WEBP", "AVIF") and not features.check(fmt.lower()):
                    self.skipTest(f"Pillow lacks {fmt}")
                data = encode(Image.new("RGB", (18, 12), (220, 60, 10)), fmt)
                result = images.decode_image(data, "照片.bin")
                self.assertIsInstance(result, images.ImageInput)
                self.assertEqual((result.width, result.height), (18, 12))
                self.assertEqual(result.frame.shape, (12, 18, 3))
                self.assertEqual(result.frame.dtype, np.uint8)
                self.assertTrue(result.frame.flags.c_contiguous and result.frame.flags.writeable)
                np.testing.assert_allclose(result.frame[6, 9], [10, 60, 220], atol=5)

    def test_exif_is_applied_before_reporting_size_and_resizing(self):
        im = Image.new("RGB", (2400, 120), "red")
        im.paste("blue", (1200, 0, 2400, 120))
        exif = Image.Exif()
        exif[274] = 6
        result = images.decode_image(encode(im, "JPEG", exif=exif), "横拍.jpg")
        self.assertEqual((result.width, result.height), (120, 2400))
        self.assertEqual(result.frame.shape, (1920, 96, 3))
        self.assertGreater(result.frame[0, 0, 2], 245)
        self.assertGreater(result.frame[-1, 0, 0], 245)

    def test_transparency_is_composited_on_white(self):
        rgba = Image.new("RGBA", (2, 1), (255, 0, 0, 128))
        rgba.putpixel((0, 0), (0, 0, 255, 0))
        result = images.decode_image(encode(rgba), "透明.png")
        self.assertEqual(result.frame.tolist(), [[[255, 255, 255], [127, 127, 255]]])
        palette = Image.new("P", (1, 1))
        palette.putpalette([0, 0, 0])
        result = images.decode_image(encode(palette, transparency=0), "调色板.png")
        self.assertEqual(result.frame.tolist(), [[[255, 255, 255]]])

    def test_16bit_grayscale_preserves_midtones(self):
        gray = Image.fromarray(np.array([[0, 256, 32768, 65535]], np.uint16))
        result = images.decode_image(encode(gray, transparency=256), "灰度.png")
        np.testing.assert_array_equal(result.frame[0, :, 0], [0, 255, 128, 255])

    def test_only_a_clean_leaf_name_is_returned(self):
        data = encode(Image.new("L", (1, 1)))
        for name, expected in [(r"C:\fakepath\自拍 1.png", "自拍 1.png"),
                               ("../../相册/图\n\0\u202e<片>.png", "图片.png"),
                               ("..", "图片"), ("", "图片")]:
            with self.subTest(name=name):
                self.assertEqual(images.decode_image(data, name).name, expected)

    def test_animated_formats_are_refused(self):
        for fmt in ("PNG", "WEBP", "AVIF"):
            with self.subTest(fmt=fmt):
                if fmt != "PNG" and not features.check(fmt.lower()):
                    self.skipTest(f"Pillow lacks {fmt}")
                data = encode(Image.new("RGB", (8, 8), "red"), fmt, save_all=True,
                              append_images=[Image.new("RGB", (8, 8), "blue")], duration=100)
                with self.assertRaisesRegex(ValueError, "动图"):
                    images.decode_image(data, "动画.png")

    def test_corrupt_and_disallowed_images_use_chinese_errors(self):
        im = Image.new("RGB", (16, 16))
        damaged = bytearray(encode(im))
        damaged[damaged.index(b"IDAT") + 4] ^= 1
        for data in (None, b"", b"invalid", bytes(damaged), encode(im, "JPEG")[:-6],
                     encode(im, "TIFF"), encode(im, "GIF")):
            with self.assertRaisesRegex(ValueError, "图片"):
                images.decode_image(data, "假冒.png")

    def test_file_limit_is_inclusive_and_checked_before_open(self):
        self.assertEqual(images.MAX_IMAGE_BYTES, 20 * 1024 * 1024)
        data = encode(Image.new("RGB", (1, 1)))
        with patch.object(images, "MAX_IMAGE_BYTES", len(data)):
            self.assertEqual(images.decode_image(data, "a.png").width, 1)
            with patch.object(Image, "open") as opened, self.assertRaisesRegex(ValueError, "20 MB"):
                images.decode_image(data + b"x", "a.png")
            opened.assert_not_called()

    def test_pixel_limit_is_checked_without_allocating_large_buffers(self):
        data = bytearray(encode(Image.new("RGB", (1, 1))))
        data[16:24] = struct.pack(">II", 8000, 4001)
        data[29:33] = struct.pack(">I", zlib.crc32(data[12:29]))
        with (patch.object(images.ImageOps, "exif_transpose") as transpose,
              self.assertRaisesRegex(ValueError, "3200 万")):
            images.decode_image(bytes(data), "大图.png")
        transpose.assert_not_called()


if __name__ == "__main__":
    unittest.main()
