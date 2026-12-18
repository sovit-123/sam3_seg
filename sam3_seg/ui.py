"""Gradio adapter and local launcher."""
import argparse
import logging
import os

import gradio as gr
from PIL import Image

from .render import render
from .segment import Segmenter

AUTO = "Automatic"
TEXT = "Text prompt"
MASK = "Binary masks"


def run(segmenter, image, mode, text, files, quality, confidence, strength=10):
    if not isinstance(image, Image.Image):
        raise ValueError("Upload an image first.")
    if mode == MASK:
        if not files:
            raise ValueError("Upload at least one binary PNG.")
        masks = []
        for path in files:
            with Image.open(path, formats=["PNG"]) as mask:
                masks.append(mask.copy())
        result = segmenter.segment(image, mask=masks, mask_strength=strength)
    elif mode == TEXT:
        if not text or not text.strip():
            raise ValueError("Enter a concept such as 'red car'.")
        result = segmenter.segment(image, text=text, threshold=confidence)
    else:
        result = segmenter.segment(image, threshold=quality)
    count = len(result.masks)
    coverage = result.union.mean()
    status = f"**{count} {'mask' if count == 1 else 'masks'}** · {coverage:.1%} of image covered"
    if not coverage:
        status = "No foreground found. Try another prompt or a lower threshold."
    return (*render(image, result), status)


def build_app(segmenter=None):
    engine = segmenter if segmenter is not None else Segmenter()

    def submit(*args):
        try:
            return run(engine, *args)
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            logging.exception("Segmentation failed")
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            logging.exception("SAM 3 inference failed")
            raise gr.Error("Inference failed. Check the terminal and SAM 3 checkpoint access.") from exc

    def switch(mode):
        return tuple(gr.update(visible=mode == target) for target in (TEXT, MASK, AUTO, TEXT, MASK))

    with gr.Blocks(title="SAM 3 · Image segmentation") as demo:
        gr.Markdown("# SAM 3 · Image segmentation\nUpload an image to discover regions, find a concept or refine masks.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Source image", type="pil", sources=["upload"],
                                 image_mode="RGB", format="png", height=330)
                mode = gr.Radio([AUTO, TEXT, MASK], value=AUTO, label="Segmentation mode")
                text = gr.Textbox(label="Concept", placeholder="e.g. red car", visible=False)
                files = gr.File(label="Binary PNGs · white foreground, same size as image",
                                file_count="multiple", file_types=[".png"], type="filepath", visible=False)
                quality = gr.Slider(0, 1, value=0.85, step=0.01, label="Minimum predicted IoU",
                                    info="Automatic mode samples a 6 × 6 point grid. Small objects may be missed.")
                confidence = gr.Slider(0, 1, value=0.5, step=0.01,
                                       label="Minimum detection confidence", visible=False)
                strength = gr.Slider(0.5, 10, value=10, step=0.5, label="Mask prompt strength",
                                     info="Magnitude of foreground and background logits.", visible=False)
                button = gr.Button("Segment image", variant="primary")
            with gr.Column():
                status = gr.Markdown("The first run loads the SAM 3 checkpoint.")
                overlay = gr.Image(label="Overlay", format="png", interactive=False, height=330)
                union = gr.Image(label="Combined binary mask", format="png", interactive=False, height=220)
        gallery = gr.Gallery(label="Individual masks", format="png", columns=4, interactive=False)
        mode.change(switch, mode, [text, files, quality, confidence, strength], queue=False)
        button.click(submit, [image, mode, text, files, quality, confidence, strength],
                     [overlay, union, gallery, status], concurrency_limit=1)
    return demo


def main():
    parser = argparse.ArgumentParser(description="Run the SAM 3 Gradio app locally.")
    parser.add_argument("--checkpoint", default=os.getenv("SAM3_CHECKPOINT"),
                        help="Local sam3.pt file. Otherwise use Hugging Face.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    demo = build_app(Segmenter(args.checkpoint))
    demo.queue().launch(server_name="127.0.0.1", server_port=args.port, share=False)
