"""Reusable SAM 3 inference with one model and per-image state."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from .masks import binary_mask, distinct_masks, mask_logits


@dataclass(frozen=True)
class Result:
    masks: np.ndarray  # boolean (N, height, width)
    scores: np.ndarray
    metric: str

    @property
    def union(self):
        return self.masks.any(axis=0)


def automatic(model, state, size, threshold, grid=6):
    """Sample independent foreground clicks, reusing the image embedding."""
    width, height = size
    proposals = []
    for row in range(grid):
        for col in range(grid):
            point = [[(col + 0.5) * width / grid, (row + 0.5) * height / grid]]
            masks, scores, _ = model.predict_inst(
                state, point_coords=np.asarray(point, dtype=np.float32),
                point_labels=np.array([1], dtype=np.int32), multimask_output=True,
            )
            for mask, score in zip(masks, scores):
                if score >= threshold and 0 < mask.mean() < 0.98:
                    proposals.append((mask.astype(bool), float(score)))
            # Bound host memory for large images and repetitive scenes.
            if len(proposals) > 40:
                proposals = distinct_masks(proposals)
    return distinct_masks(proposals)


class Segmenter:
    def __init__(self, checkpoint=None):
        self.checkpoint = Path(checkpoint).expanduser().resolve() if checkpoint else None
        if self.checkpoint and not self.checkpoint.is_file():
            raise FileNotFoundError(f"Missing SAM 3 checkpoint: {self.checkpoint}")
        self._model = None
        self._lock = Lock()

    def _load(self):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("SAM 3 requires CUDA in this app. Check your GPU and PyTorch installation.")
        from sam3.model_builder import build_sam3_image_model
        return build_sam3_image_model(
            device="cuda", enable_inst_interactivity=True,
            checkpoint_path=str(self.checkpoint) if self.checkpoint else None,
            load_from_HF=self.checkpoint is None,
        )

    def segment(self, image: Image.Image, *, text=None, mask=None, threshold=None, mask_strength=10.0) -> Result:
        """Use one or more independent binary prompts, one concept, or automatic proposals if neither is supplied."""
        if not isinstance(image, Image.Image):
            raise ValueError("Provide a PIL image.")
        image = image.convert("RGB")
        if text is not None and (mask is not None or not text.strip()):
            raise ValueError("Supply a nonempty concept or a binary mask separately.")
        if not 0.5 <= mask_strength <= 10:
            raise ValueError("Mask strength must be between 0.5 and 10.")
        if threshold is None:
            threshold = 0.5 if text else 0.85
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        prompts = mask if isinstance(mask, (list, tuple)) else [mask]
        if not prompts:
            raise ValueError("Supply at least one binary mask.")
        binaries = [binary_mask(m, image.size) for m in prompts] if mask is not None else [None]
        # Meta's interactive predictor temporarily stores features on the model.
        with self._lock:
            if self._model is None:
                # Meta's tracker enters a persistent autocast context in its
                # constructor. Keep that thread-local state off Gradio workers.
                with ThreadPoolExecutor(max_workers=1) as loader:
                    self._model = loader.submit(self._load).result()
            import torch
            from sam3.model.sam3_image_processor import Sam3Processor
            # Gradio may dispatch successive requests to different threads.
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                processor = Sam3Processor(self._model, confidence_threshold=threshold)
                state = processor.set_image(image)
                results = [
                    self._predict(processor, state, image.size, text, binary, threshold, mask_strength)
                    for binary in binaries
                ]
                if len(results) == 1:
                    return results[0]
                return Result(
                    np.concatenate([r.masks for r in results]),
                    np.concatenate([r.scores for r in results]),
                    results[0].metric,
                )

    def _predict(self, processor, state, size, text, binary, threshold, mask_strength=10.0):
        model = self._model
        if text:
            output = processor.set_text_prompt(prompt=text.strip(), state=state)
            masks = output["masks"][:, 0].cpu().numpy()
            scores = output["scores"].float().cpu().numpy().reshape(-1)
            return Result(masks.astype(bool), scores, "Detection confidence")
        if binary is not None:
            encoder = model.inst_interactive_predictor.model.sam_prompt_encoder
            prompt = mask_logits(binary, encoder.mask_input_size, mask_strength)
            masks, scores, _ = model.predict_inst(
                state, mask_input=prompt, multimask_output=False
            )
            return Result(masks.astype(bool), np.asarray(scores), "Predicted IoU")
        pairs = automatic(model, state, size, threshold)
        masks = np.empty((len(pairs), size[1], size[0]), dtype=bool)
        for index, (mask, _) in enumerate(pairs):
            masks[index] = mask
        return Result(masks, np.array([score for _, score in pairs]), "Predicted IoU")
