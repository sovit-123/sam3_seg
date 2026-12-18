# SAM 3 image segmentation

A local Gradio app and importable Python package for Meta SAM 3. Upload a photo alone, search for a concept, or refine one or more binary masks. The app returns a color overlay, a combined black-and-white PNG and individual masks with scores.

| Mode | Input | Score |
| --- | --- | --- |
| Automatic | Image alone | Predicted mask IoU |
| Text prompt | Image and a short phrase | Detection confidence |
| Binary masks | Image and one or more aligned binary PNGs | Predicted mask IoU |

## Manual setup

These instructions target Linux x86-64, Python 3.12 and an NVIDIA GPU with a driver compatible with the PyTorch CUDA 12.8 wheels. Inference uses CUDA and BF16 autocasting. Use a fresh environment because the project requires NumPy below 2.

The setup uses Git and Conda. The package name is `sam3-seg`, the Python import is `sam3_seg`, and Meta's upstream package is `sam3`.

### 1. Get the model

Request access to [facebook/sam3](https://huggingface.co/facebook/sam3) and accept the model terms. Wait until approved. If you already have the original Meta **sam3.pt** checkpoint, skip login and pass its path when launching.

### 2. Create the environment

Install the [matching PyTorch and torchvision wheels](https://pytorch.org/get-started/previous-versions/).

```bash
nvidia-smi
conda create -n sam3-seg python=3.12 -y
conda activate sam3-seg
python -m pip install --upgrade pip "setuptools>=69,<81" wheel
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
```

### 3. Install Meta SAM 3

With the same environment active, choose where to keep [Meta's repository](https://github.com/facebookresearch/sam3#installation). Run these commands from the directory where you want Git to create the `sam3` folder.

```bash
git clone https://github.com/facebookresearch/sam3.git
cd sam3
python -m pip install -e .
```

If you already have a clone, run `python -m pip install -e .` from its root. Keep the checkout in place for the editable install. To record the upstream revision, run `git rev-parse HEAD` inside that checkout.

### 4. Install this app

Switch to the `sam3_seg` project root containing `app.py` and `pyproject.toml`. Keep the same Python environment active.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "from sam3.model_builder import build_sam3_image_model; from sam3_seg.ui import build_app; print('Imports OK')"
```

[requirements.txt](requirements.txt) installs the local package in editable mode with both the `inference` and `ui` extras. [pyproject.toml](pyproject.toml) lists the dependencies and version constraints. You can edit the Python source without reinstalling.

PyTorch and Meta SAM 3 are installed separately so you control the CUDA build and upstream revision. The inference extra keeps setuptools below 81 because Meta's builder imports pkg_resources.

## Launch locally

For an approved Hugging Face account, [log in](https://huggingface.co/docs/huggingface_hub/en/guides/cli#hf-auth-login) with a read token. The first segmentation request fetches and caches the weights.

```bash
hf auth login
hf auth whoami
sam3-seg
```

Or use an existing local checkpoint without a Hugging Face download.

```bash
sam3-seg --checkpoint /absolute/path/to/sam3.pt
```

Open [localhost:7860](http://127.0.0.1:7860). The server binds to loopback with public sharing disabled. Use `--port 7861` if needed. Running `python app.py` accepts the same options. The environment variable `SAM3_CHECKPOINT` supplies a default checkpoint path. Use Meta's original SAM 3 weights for images. SAM 3.1 multiplex video weights and Transformers safetensors are incompatible with this loader.

## Using the app

- **Automatic** accepts just an image. The app samples a 6 × 6 grid of independent foreground clicks, filters by predicted IoU, skips masks covering at least 98% of the image, and removes overlapping duplicates above 0.8 mask IoU. It retains up to 32 proposals. This heuristic can miss small objects, include background, or produce nested regions. Lower the quality threshold to see more candidates.
- **Text prompt** accepts a short concept such as “red car”. The threshold filters detection confidence. A blank combined mask means there were no foreground pixels.
- **Binary masks** accepts one or multiple aligned PNG files. Each file is one independent prompt. Use the displayed image dimensions and orientation, black background (0) and white foreground (255 or 1). Flatten transparency, remove antialiasing and export losslessly. A file containing several regions is still one prompt. Use separate files for distinct objects. Adjust **Mask prompt strength** from 0.5 to 10 (default 10). The model can change the boundaries or return an empty result. Refinement does not guarantee an improvement.

Use the image download controls for PNG outputs. Gradio may cache uploads and results in temporary storage. The package itself does not write predictions to disk. For a CUDA memory error, try a smaller source image, reduce other GPU workloads and restart the app. For an access error, confirm the logged-in account is approved for the gated repository or pass a local checkpoint.

## Use as a Git submodule

From a parent project, add the published repository as a submodule, then install from its directory into the same environment as Meta SAM 3. Replace the example URL with your own.

```bash
git submodule add https://github.com/YOUR_ACCOUNT/sam3_seg.git vendor/sam3_seg
git submodule update --init --recursive
python -m pip install -e "vendor/sam3_seg[inference]"
```

Use `vendor/sam3_seg[inference,ui]` instead if the parent project also needs the Gradio app.

## Python API

Gradio is optional for Python callers. Reuse one `Segmenter` across requests to load the model once. A list of masks reuses one image embedding.

```python
from PIL import Image, ImageOps
from sam3_seg import Segmenter

engine = Segmenter(checkpoint="/absolute/path/to/sam3.pt")
image = ImageOps.exif_transpose(Image.open("photo.jpg")).convert("RGB")
regions = engine.segment(image)
cars = engine.segment(image, text="car", threshold=0.5)
refined = engine.segment(image, mask=Image.open("mask.png"), mask_strength=3)
print(refined.masks.shape, refined.scores, refined.metric)
```

Results contain boolean masks shaped (N, H, W), scores shaped (N,), the metric name and a boolean union shaped (H, W). Binary prompts can be PIL images, 2D NumPy arrays or lists of those. External masks are resized with nearest-neighbor sampling to the encoder's reported prompt size and mapped to signed logits (default −10/+10). This conversion is a heuristic. The app does not accept raw logits or probability maps.

## Verification

The first command runs the offline tests after setup. The precision regression test uses PyTorch on CPU. The GPU test runs only when `SAM3_TEST_IMAGE` is set.

The second command runs each mode twice on separate worker threads using one model. It checks output shapes and counts. Review the overlays separately to assess segmentation quality.

```bash
python -m unittest discover -s tests -v
SAM3_TEST_IMAGE=/absolute/path/to/photo.jpg SAM3_CHECKPOINT=/absolute/path/to/sam3.pt python -m unittest discover -s tests -p test_gpu.py -v
```

## Local files

Keep checkpoints in `checkpoints/` and private inputs and predictions in `uploads/` and `outputs/`. Git ignores these directories at the project root. Sample images elsewhere can still be tracked. Keep Hugging Face credentials out of the repository. The app reads `SAM3_CHECKPOINT` from the shell environment and does not load `.env` files.

## Upstream references

[Meta image processor](https://github.com/facebookresearch/sam3/blob/main/sam3/model/sam3_image_processor.py) · [Interactive image predictor](https://github.com/facebookresearch/sam3/blob/main/sam3/model/sam1_task_predictor.py) · [Prompt encoder](https://github.com/facebookresearch/sam3/blob/main/sam3/sam/prompt_encoder.py) · [Gradio image component](https://github.com/gradio-app/gradio/blob/main/gradio/components/image.py) · [Gradio gallery](https://github.com/gradio-app/gradio/blob/main/gradio/components/gallery.py)
