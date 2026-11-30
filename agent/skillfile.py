"""C2: induce a SKILL.md from a user's demos of one skill.

The writer sees the same information as the other arms (instructions, step thoughts, actions with
the element each click hit and the text typed), never the persona card.

Writers (--writer):
  claude:<model>   Claude API (default claude:claude-opus-5-5; needs ANTHROPIC_API_KEY). PLAN.md's C2.
  local:<path>     local VLM through agent.backend (MLX or torch), the earlier 7B baseline.
Variants (--variant), Experiment 2 in EXPERIMENTS_PLAN.md:
  full     procedure + habits (the original prompt)
  shots    full, plus the screenshot before the last action of up to 2 demos (needs a vision writer)
  habits   only the user's habits, no procedure

  uv run python -m agent.skillfile --demos-root data/oracle --personas alice --skills calendar \
      [--writer claude:claude-opus-5-5] [--variant full]
Output: skills/<demos-root name>[_<tag>]/<persona>/<skill>.md (tag from --tag, default: none for
claude/full, otherwise "<writer kind>_<variant>").
"""

import argparse
import base64
import json
from pathlib import Path

from agent.context import load_demos
from agent.thoughts import template_thought
from apps.personas import PERSONAS
from apps.long_tasks import LONG_SKILLS
from apps.tasks import SKILLS

ROOT = Path(__file__).resolve().parents[1]
WRITER = "claude:claude-opus-5-5"
LOCAL_DEFAULT = "mlx-community/Qwen2.5-VL-7B-Instruct-8bit"

PROMPT = """Below are {n} recorded demonstrations of ONE user doing the same kind of task in a web app.
Write a SKILL.md that lets an assistant do NEW instances of this task exactly the way THIS user does.

Use these sections:
# Skill: <short name>
## When to use
## Steps
(numbered, general: use slots like {{recipient}} or {{date}} for things that change between demos)
## This user's habits
(every value that stays THE SAME across the demos: addresses they always add, folders, names,
durations, times of day, sign-offs, prefixes, checkboxes. Quote exact strings.)
## Done when

Only use information from the demos. Under 250 words.

{demos}
"""


def demo_text(demo_dirs: list[Path]) -> str:
    out = []
    for i, d in enumerate(demo_dirs, 1):
        meta = json.loads((d / "meta.json").read_text())
        steps = [json.loads(line) for line in (d / "steps.jsonl").read_text().splitlines()]
        out.append(f"### Demonstration {i}: \"{meta['instruction']}\"")
        for k, s in enumerate(steps, 1):
            a = s["action"]
            detail = ""
            if a["type"] == "type":
                detail = f" [typed exactly: {a['content']!r}]"
            out.append(f"{k}. {s.get('thought') or template_thought(s)}{detail}")
    return "\n".join(out)


HABITS_PROMPT = """Below are {n} recorded demonstrations of ONE user doing the same kind of task in a web app.
List THIS user's habits so an assistant that already knows how to use the app can do new instances
exactly the way this user would.

# Habits: <short skill name>
- one bullet per habit: every value or choice that stays THE SAME across the demos (addresses they
  always add, folders, file names, durations, times of day, reminders, sign-offs, prefixes,
  checkboxes). Quote exact strings. If a value depends on something in the instruction (e.g. morning
  vs afternoon), state the rule and the value for each case seen.

Do not describe how to operate the app. Only use information from the demos. Under 120 words.

{demos}
"""

SHOTS_NOTE = """
The images show the screen right before the final action of the first demonstrations (the
completed form or view), so you can see settings that the action log may not spell out.
"""


def key_frames(demo_dirs: list[Path], k: int = 2) -> list[Path]:
    out = []
    for d in demo_dirs[:k]:
        steps = [json.loads(line) for line in (d / "steps.jsonl").read_text().splitlines()]
        if len(steps) >= 2:
            out.append(d / steps[-2]["obs"])
    return out


def build_prompt(demo_dirs: list[Path], variant: str) -> str:
    tmpl = HABITS_PROMPT if variant == "habits" else PROMPT
    text = tmpl.format(n=len(demo_dirs), demos=demo_text(demo_dirs))
    return text + (SHOTS_NOTE if variant == "shots" else "")


def load_env(path: Path = ROOT / ".env") -> None:
    """Read KEY=VALUE lines from the repo's gitignored .env into os.environ (without overriding)."""
    import os
    if path.exists():
        for line in path.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k and not k.startswith("#"):
                os.environ.setdefault(k, v.strip().strip("'\""))


def write_skill_claude(model_id: str, demo_dirs: list[Path], variant: str) -> str:
    import anthropic
    load_env()
    client = anthropic.Anthropic()
    content = []
    if variant == "shots":
        for f in key_frames(demo_dirs):
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                            "data": base64.standard_b64encode(f.read_bytes()).decode()}})
    content.append({"type": "text", "text": build_prompt(demo_dirs, variant)})
    resp = client.beta.messages.create(
        model=model_id, max_tokens=16000, output_config={"effort": "high"},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        messages=[{"role": "user", "content": content}])
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"writer refused: {resp.stop_details}")
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def write_skill(model, processor, demo_dirs: list[Path], variant: str = "full") -> str:
    """Local VLM writer (agent.backend). The 'shots' variant passes the key frames as images."""
    from agent.backend import apply_chat_template, generate
    imgs = [str(f) for f in key_frames(demo_dirs)] if variant == "shots" else []
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": build_prompt(demo_dirs, variant)}]
    prompt = apply_chat_template(processor, model.config, [{"role": "user", "content": content}], num_images=len(imgs))
    return generate(model, processor, prompt, image=imgs or None, max_tokens=800, temperature=0.0,
                    verbose=False).text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos-root", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--personas", nargs="+", default=list(PERSONAS))
    ap.add_argument("--skills", nargs="+", default=SKILLS + LONG_SKILLS,
                    help="skills/long templates to write (those without demos under the root are skipped)")
    ap.add_argument("--writer", default=WRITER, help="claude:<model id> or local:<model path>")
    ap.add_argument("--variant", default="full", choices=["full", "shots", "habits"])
    ap.add_argument("--tag", default=None, help="output dir suffix (skills/<root>_<tag>)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--load-4bit", action="store_true", help="local writer in 4-bit (e.g. Qwen2.5-VL-32B)")
    args = ap.parse_args()
    kind, _, name = args.writer.partition(":")
    if kind not in ("claude", "local"):
        kind, name = "local", args.writer
    name = name or LOCAL_DEFAULT
    tag = args.tag if args.tag is not None else ("" if (kind, args.variant) == ("claude", "full")
                                                 else f"{kind}_{args.variant}")
    model = processor = None
    if kind == "local":
        from agent.backend import load
        model, processor = load(name, load_4bit=args.load_4bit)
    root = Path(args.demos_root)
    out_root = ROOT / "skills" / (root.name + (f"_{tag}" if tag else ""))
    for p in args.personas:
        for s in args.skills:
            demos = load_demos(root, p, s)
            out = out_root / p / f"{s}.md"
            if not demos or (out.exists() and not args.overwrite):
                continue
            md = (write_skill_claude(name, demos, args.variant) if kind == "claude"
                  else write_skill(model, processor, demos, args.variant))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(md + "\n")
            (out.with_suffix(".json")).write_text(json.dumps(
                {"writer": args.writer, "variant": args.variant, "demos": [str(d) for d in demos]}, indent=1))
            print(f"{p}/{s}: {len(demos)} demos → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
