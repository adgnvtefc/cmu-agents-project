"""Model backend: one interface over MLX (Apple silicon) and PyTorch/transformers (CUDA).

Mirrors the three mlx_vlm calls the codebase uses, so callers only change their import:
    model, processor = load(model_path, adapter_path=None)
    prompt = apply_chat_template(processor, model.config, messages, num_images=k)
    res = generate(model, processor, prompt, image=[paths], max_tokens=256, temperature=0.0)
    res.text, res.prompt_tokens

Backend choice: BACKEND=mlx|torch, default mlx on macOS and torch elsewhere.
Torch adapters are PEFT directories (adapter_config.json + adapter_model.safetensors);
MLX adapters (adapters.safetensors) only load under MLX.

Image size: the 1288x812 viewport is a multiple of 28, so Qwen2.5-VL's smart_resize is the identity
as long as max_pixels >= 1288*812. We pin min/max pixels here so every screenshot keeps its size.
"""

import os
import platform
from pathlib import Path
from types import SimpleNamespace

BACKEND = os.environ.get("BACKEND") or ("mlx" if platform.system() == "Darwin" else "torch")

MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1600 * 28 * 28  # 1,254,400 >= 1288*812 = 1,045,856


def default_model() -> str:
    root = Path(__file__).resolve().parents[1] / "models"
    return str(root / ("UI-TARS-1.5-7B-mlx-bf16" if BACKEND == "mlx" else "UI-TARS-1.5-7B-hf"))


if BACKEND == "mlx":
    from mlx_vlm import generate, load  # noqa: F401
    from mlx_vlm.prompt_utils import apply_chat_template  # noqa: F401

else:
    import torch

    def _device() -> str:
        return os.environ.get("TORCH_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

    def load_processor(model_path: str):
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(model_path, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        ip = proc.image_processor
        if hasattr(ip, "size") and isinstance(ip.size, dict):
            ip.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
        for k, v in (("min_pixels", MIN_PIXELS), ("max_pixels", MAX_PIXELS)):
            if hasattr(ip, k):
                setattr(ip, k, v)
        return proc

    def load(model_path: str, adapter_path: str | None = None, dtype=None, load_4bit: bool = False):
        """load_4bit: NF4 weights via bitsandbytes (e.g. a 32B writer on one 48 GB GPU)."""
        from transformers import AutoModelForImageTextToText
        if load_4bit:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
            model = AutoModelForImageTextToText.from_pretrained(
                model_path, quantization_config=q, dtype=torch.bfloat16, attn_implementation="sdpa",
                device_map={"": _device()})
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                model_path, dtype=dtype or torch.bfloat16, attn_implementation="sdpa").to(_device())
        if adapter_path:
            if not (Path(adapter_path) / "adapter_config.json").exists():
                raise FileNotFoundError(f"{adapter_path} is not a PEFT adapter (MLX adapters need BACKEND=mlx)")
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        return model, load_processor(model_path)

    def apply_chat_template(processor, config, messages, num_images: int = 0, **_):
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _images(image):
        from PIL import Image
        if image is None:
            return None
        image = image if isinstance(image, (list, tuple)) else [image]
        out = [im if isinstance(im, Image.Image) else Image.open(im).convert("RGB") for im in image]
        return out or None

    @torch.inference_mode()
    def generate(model, processor, prompt: str, image=None, max_tokens: int = 256,
                 temperature: float = 0.0, verbose: bool = False, **_):
        imgs = _images(image)
        inputs = processor(text=[prompt], images=imgs, return_tensors="pt").to(model.device)
        kw = {"do_sample": False} if temperature <= 0 else {"do_sample": True, "temperature": temperature}
        out = model.generate(**inputs, max_new_tokens=max_tokens, **kw)
        n_in = inputs["input_ids"].shape[1]
        text = processor.batch_decode(out[:, n_in:], skip_special_tokens=False)[0]
        text = text.split("<|im_end|>")[0].replace("<|endoftext|>", "")
        if verbose:
            print(text)
        return SimpleNamespace(text=text, prompt_tokens=n_in, generation_tokens=out.shape[1] - n_in)
