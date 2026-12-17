"""Exercise PyTorch dtype handling across two independent request threads."""
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from sam3_seg import Segmenter

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch required for precision regression test")
class PrecisionTests(unittest.TestCase):
    def test_repeat_on_another_worker(self):
        # Exercise actual BF16/FP32 matrix operations without CUDA or checkpoints.
        autocast = torch.autocast
        weight = torch.ones(2, 2, dtype=torch.float32)

        def load():
            # Meta's tracker enters autocast on the construction thread.
            context = autocast("cpu", dtype=torch.bfloat16)
            context.__enter__()
            return SimpleNamespace(context=context)

        class Processor:
            def __init__(self, model, confidence_threshold):
                self.model = model

            def set_image(self, image):
                if not hasattr(self.model, "features"):
                    self.model.features = weight @ weight
                return self.model.features @ weight

            def set_text_prompt(self, prompt, state):
                scores = (state @ weight).mean().reshape(1)
                return {"masks": torch.ones(1, 1, 2, 2, dtype=torch.bool), "scores": scores}

        def cpu_autocast(device_type, **kwargs):
            self.assertEqual(device_type, "cuda")
            return autocast("cpu", **kwargs)

        engine = Segmenter()

        def request():
            result = engine.segment(Image.new("RGB", (2, 2)), text="car")
            return result.scores.tolist(), torch.is_autocast_enabled("cpu")

        module = SimpleNamespace(Sam3Processor=Processor)
        with (
            patch.dict(sys.modules, {"sam3.model.sam3_image_processor": module}),
            patch.object(engine, "_load", side_effect=load) as loader,
            patch.object(torch, "autocast", side_effect=cpu_autocast),
            ThreadPoolExecutor(1) as first,
            ThreadPoolExecutor(1) as second,
        ):
            a = first.submit(request).result()
            b = second.submit(request).result()
            self.assertEqual(a, ([8.0], False))
            self.assertEqual(a, b)
            self.assertEqual(engine._model.features.dtype, torch.bfloat16)
            loader.assert_called_once()
