import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from sam3_seg import Result, Segmenter, binary_mask, mask_logits
from sam3_seg.segment import automatic
from sam3_seg.ui import AUTO, MASK, TEXT, build_app, run


class AppTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (12, 8))
        self.mask = np.zeros((8, 12), np.uint8)
        self.mask[2:6, 3:9] = 255
        self.engine = Mock()
        self.engine.segment.return_value = Result(self.mask[None] > 0, np.array([0.92]), "Predicted IoU")

    def test_binary_formats(self):
        for mask in (self.mask, self.mask > 0, self.mask // 255, Image.fromarray(self.mask).convert("RGB")):
            binary = binary_mask(mask, self.image.size)
            logits = mask_logits(binary, (4, 6))
            self.assertEqual(logits.shape, (1, 4, 6))
            self.assertEqual(logits.dtype, np.float32)
            self.assertEqual(set(np.unique(logits)), {-10, 10})
            self.assertEqual(logits[0, 2, 3], 10)

    def test_invalid_before_model_load(self):
        for mask in (self.mask.T, self.mask // 2, self.mask * 0):
            with self.assertRaises(ValueError):
                Segmenter().segment(self.image, mask=mask)

    def test_interactive(self):
        engine = Segmenter()
        model = engine._model = Mock()
        model.inst_interactive_predictor.model.sam_prompt_encoder.mask_input_size = (4, 6)
        model.predict_inst.return_value = (self.mask[None], [0.91], None)
        result = engine._predict(None, {}, self.image.size, None, self.mask > 0, .5, 3)
        self.assertEqual(model.predict_inst.call_args.kwargs["mask_input"].shape, (1, 4, 6))
        options = model.predict_inst.call_args.kwargs
        self.assertEqual(set(options), {"mask_input", "multimask_output"})
        self.assertFalse(options["multimask_output"])
        self.assertEqual(set(np.unique(options["mask_input"])), {-3, 3})
        np.testing.assert_array_equal(result.union, self.mask > 0)

    def test_multiple_png(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for n, mask in enumerate((self.mask, self.mask // 255)):
                path = Path(directory) / f"{n}.png"
                Image.fromarray(mask).save(path)
                paths.append(str(path))
            self.engine.segment.return_value = Result(
                np.stack([self.mask > 0] * 2), np.array([0.9, 0.8]), "Predicted IoU"
            )
            _, union, gallery, _ = run(self.engine, self.image, MASK, "ignored", paths, .85, .5, 4)
            self.engine.segment.assert_called_once()
            self.assertEqual(self.engine.segment.call_args.kwargs["mask_strength"], 4)
            uploads = self.engine.segment.call_args.kwargs["mask"]
            self.assertEqual([np.asarray(m).max() for m in uploads], [255, 1])
            self.assertEqual(len(gallery), 2)
            np.testing.assert_array_equal(np.asarray(union), self.mask)

    def test_missing_masks_and_invalid_strength(self):
        with self.assertRaises(ValueError):
            run(self.engine, self.image, MASK, "", [], .85, .5)
        self.engine.segment.assert_not_called()
        for mask, strength in [([], 10), (self.mask, 0), (self.mask, 11)]:
            with self.assertRaises(ValueError):
                Segmenter().segment(self.image, mask=mask, mask_strength=strength)

    def test_grid(self):
        model = Mock()
        model.predict_inst.return_value = (self.mask[None] > 0, [0.9], None)
        self.assertEqual(len(automatic(model, {}, self.image.size, 0.8, grid=2)), 1)
        self.assertEqual(model.predict_inst.call_count, 4)
        self.assertFalse(automatic(model, {}, self.image.size, 0.95, grid=1))

    def test_empty_and_text(self):
        self.engine.segment.return_value = Result(np.empty((0, 8, 12), bool), np.array([]), "")
        _, union, gallery, status = run(self.engine, self.image, TEXT, "car", None, 0.8, 0.4)
        self.engine.segment.assert_called_once_with(self.image, text="car", threshold=0.4)
        self.assertIsNone(union.getbbox())
        self.assertFalse(gallery)
        self.assertIn("No foreground", status)
        run(self.engine, self.image, AUTO, "ignored", None, 0.8, 0.4)
        self.engine.segment.assert_called_with(self.image, threshold=0.8)

    def test_modes_are_separate(self):
        with self.assertRaises(ValueError):
            Segmenter().segment(self.image, text="car", mask=self.mask)
        switch = build_app(self.engine).fns[0].fn
        for mode, visible in (
            (AUTO, [False, False, True, False, False]),
            (TEXT, [True, False, False, True, False]),
            (MASK, [False, True, False, False, True]),
        ):
            self.assertEqual([item["visible"] for item in switch(mode)], visible)

    def test_ui(self):
        self.assertIsNotNone(build_app(self.engine).queue())
