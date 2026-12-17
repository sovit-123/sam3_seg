"""Optional end-to-end checks using real SAM 3 weights and a user-supplied image."""
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps

from sam3_seg import Segmenter


@unittest.skipUnless(os.getenv("SAM3_TEST_IMAGE"), "Set SAM3_TEST_IMAGE for real GPU inference")
class InferenceTests(unittest.TestCase):
    def test_all_modes(self):
        engine = Segmenter(os.getenv("SAM3_CHECKPOINT"))
        with Image.open(os.environ["SAM3_TEST_IMAGE"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        width, height = image.size
        mask = Image.new("L", image.size)
        mask.paste(255, (width // 4, height // 4, width * 3 // 4, height * 3 // 4))
        with ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second:
            for options in ({"mask": [mask, mask]}, {"text": "person"}, {}):
                for index, worker in enumerate((first, second)):
                    with self.subTest(mode=list(options), worker=index):
                        result = worker.submit(engine.segment, image, **options).result()
                        self.assertEqual(result.masks.shape, (len(result.scores), height, width))
                        if "mask" in options:
                            self.assertEqual(len(result.scores), 2)
