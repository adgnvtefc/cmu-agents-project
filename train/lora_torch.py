"""LoRA SFT for UI-TARS with PyTorch + PEFT (CUDA). Drop-in for `python -m mlx_vlm.train`.

Accepts the subset of mlx_vlm.train flags that train/train_adapters.py passes, reads the same
<data>/train.jsonl rows (train/build_sft.py: {"images": [...], "messages": [...]}), trains on the
final assistant turn only, and prints `loss=X` every --steps-per-report steps so the divergence
guard in train_adapters.py works unchanged. Saves a PEFT adapter to --output-path.

Recipe notes: LoRA on the language model's linear layers only (vision tower + merger frozen),
batch size 1, AdamW, linear warmup then constant LR, bf16 weights, gradient checkpointing.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image

from agent.backend import load_processor

LM_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def encode(processor, row: dict, max_len: int):
    """Tokenize one sample; labels mask everything before the final assistant turn."""
    msgs, target = row["messages"][:-1], row["messages"][-1]["content"][0]["text"]
    prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    text = prompt + target + "<|im_end|>\n"
    imgs = [Image.open(p).convert("RGB") for p in row["images"]] or None
    enc = processor(text=[text], images=imgs, return_tensors="pt")
    ids = enc["input_ids"][0]
    # position of the last "<|im_start|>assistant\n": everything up to and including it is prompt
    start_tok = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
    starts = (ids == start_tok).nonzero().flatten().tolist()
    n_prompt = starts[-1] + len(processor.tokenizer("<|im_start|>assistant\n")["input_ids"])
    labels = ids.clone()
    labels[:n_prompt] = -100
    if ids.shape[0] > max_len:
        raise ValueError(f"sample has {ids.shape[0]} tokens > max_seq_length {max_len}")
    enc["labels"] = labels.unsqueeze(0)
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--train-type", default="lora")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--learning-rate", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--steps-per-report", type=int, default=10)
    ap.add_argument("--train-on-completions", action="store_true")
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--grad-clip", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--init-adapter", default=None, help="continue from an existing PEFT adapter")
    args = ap.parse_args()
    assert args.batch_size == 1, "only batch size 1 is implemented"

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    processor = load_processor(args.model)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        cfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                         target_modules=LM_TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    # LoRA weights in fp32 for stable updates; base weights stay bf16
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    rows = [json.loads(l) for l in (Path(args.data) / "train.jsonl").read_text().splitlines() if l.strip()]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup_steps)))

    model.train()
    order, window, t0 = [], [], time.time()
    for it in range(args.iters):
        if not order:
            order = list(range(len(rows)))
            random.shuffle(order)
        enc = encode(processor, rows[order.pop()], args.max_seq_length).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16):
            loss = model(**enc).loss
        if not torch.isfinite(loss):
            print(f"Iter {it + 1}: loss=nan", flush=True)
            raise SystemExit(1)
        loss.backward()
        if args.grad_clip:
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        window.append(loss.item())
        if (it + 1) % args.steps_per_report == 0 or it + 1 == args.iters:
            avg = sum(window) / len(window)
            window = []
            print(f"Iter {it + 1}/{args.iters}: loss={avg:.4f} lr={sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / (it + 1):.2f}s/it mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB",
                  flush=True)
    out = Path(args.output_path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    print(f"saved adapter → {out}", flush=True)


if __name__ == "__main__":
    main()
