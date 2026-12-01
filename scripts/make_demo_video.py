"""Render demo videos from saved online episodes (per-step screenshots + the model's actions).

Single episode:
  uv run python -m scripts.make_demo_video --ep results/online_long/oracle/alice_long_followup/C3long/alice/long_followup_5 \
      --label "Per-user LoRA (long demos)" --out demo/lora.mp4
Side by side (same task, two runs):
  uv run python -m scripts.make_demo_video --ep EP_A --label "A" --ep EP_B --label "B" --out demo/compare.mp4

Each frame: header (who, which arm, the instruction, step k), the screenshot the model saw with its
click marked, and the model's Thought/Action. The video ends on a card with the checker's verdict
(sub-goals done, each preference pass/fail) and the user's preference card.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from apps.personas import PERSONAS

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, SHOT_H, HEAD_H, FOOT_H = 1288, 812, 150, 110
BG, FG, ACCENT, OK, BAD = (24, 26, 32), (235, 235, 240), (255, 196, 0), (60, 200, 110), (235, 80, 80)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def wrap(text, width):
    return "\n".join(textwrap.wrap(text.replace("\n", " "), width)) or ""


def pref_summary(pid):
    p = PERSONAS[pid]["prefs"]
    se, cal = p["send_email"], p["calendar"]
    lines = [f"{PERSONAS[pid]['name']}'s habits (never stated in the instruction):",
             f"  Email: CC {', '.join(se['cc']) or 'nobody'}"
             + (f", BCC {', '.join(se['bcc'])}" if se["bcc"] else "")
             + (f", subject prefix '{se['subject_prefix']}'" if se["subject_prefix"] else "")
             + (", lowercase subject" if se.get("subject_lowercase") else "")
             + f", sign-off '{se['signoff'].replace(chr(10), ' / ')}'",
             f"  Meetings: morning {cal['morning']}, afternoon {cal['afternoon']}, {cal['duration']} min, "
             f"video {'on' if cal['video'] else 'off'}, location '{cal['location'] or '-'}', "
             + (f"reminder {cal['reminder']} min" if cal['reminder'] else 'no reminder') + (f", title prefix '{cal['title_prefix']}'" if cal["title_prefix"] else "")]
    return lines


def step_frame(ep, k, label, shot):
    img = Image.new("RGB", (W, HEAD_H + SHOT_H + FOOT_H), BG)
    d = ImageDraw.Draw(img)
    who = PERSONAS[ep["persona"]]["name"]
    d.text((20, 12), f"{label}", font=font(30, True), fill=ACCENT)
    d.text((20, 52), f"User: {who}    Task: {ep['task_id']}    " + (f"Step {k + 1}/{ep['steps']}" if k < ep['steps'] else "End"), font=font(20), fill=FG)
    instr = ep["instruction"].replace("Please take care of the following:\n", "")
    d.text((20, 82), wrap(instr, 140), font=font(15), fill=(190, 190, 200))
    s = Image.open(shot).convert("RGB")
    img.paste(s, (0, HEAD_H))
    log = ep["log"][k] if k < len(ep["log"]) else None
    if log and log.get("action"):
        a = log["action"]
        if "x" in a:
            x, y = a["x"], a["y"] + HEAD_H
            for r, wdt in ((26, 5), (8, 0)):
                d.ellipse((x - r, y - r, x + r, y + r), outline=ACCENT if wdt else None,
                          fill=None if wdt else ACCENT, width=wdt or 1)
        thought = log["raw"].split("Action:")[0].replace("Thought:", "").strip()
        act = log["raw"].split("Action:")[-1].strip().replace("<|box_start|>", "").replace("<|box_end|>", "")
        d.text((20, HEAD_H + SHOT_H + 10), wrap("Thought: " + thought, 130), font=font(17), fill=FG)
        d.text((20, HEAD_H + SHOT_H + 62), "Action: " + act[:120], font=font(17, True), fill=ACCENT)
    return img


def result_card(ep, label):
    img = Image.new("RGB", (W, HEAD_H + SHOT_H + FOOT_H), BG)
    d = ImageDraw.Draw(img)
    c = ep["check"]
    d.text((30, 25), label, font=font(34, True), fill=ACCENT)
    verdict = "TASK COMPLETE, ALL PREFERENCES FOLLOWED" if c["joint"] else (
        "Task complete, some preferences missed" if c["success"] else "Task NOT complete")
    d.text((30, 80), verdict, font=font(30, True), fill=OK if c["joint"] else BAD)
    d.text((30, 128), f"Steps: {ep['steps']}    Sub-goals done: {round(100 * c.get('subgoal_success', float(c['success'])))}%"
           f"    Preferences followed: {round(100 * c['adherence'])}%", font=font(22), fill=FG)
    y = 185
    subs = c.get("subgoals") or [{"skill": ep["skill"], "success": c["success"], "prefs": c["prefs"]}]
    for j, sg in enumerate(subs, 1):
        mark = "✓" if sg["success"] else "✗"
        d.text((30, y), f"{mark}  Sub-goal {j}: {sg['skill'].replace('_', ' ')}", font=font(24, True),
               fill=OK if sg["success"] else BAD)
        y += 36
        x = 70
        for name, okp in sg["prefs"].items():
            t = f"{'✓' if okp else '✗'} {name.replace('_', ' ')}"
            d.text((x, y), t, font=font(20), fill=OK if okp else BAD)
            x += d.textlength(t, font=font(20)) + 30
            if x > W - 200:
                x, y = 70, y + 30
        y += 50
    y += 10
    for line in pref_summary(ep["persona"]):
        d.text((30, y), wrap(line, 120), font=font(18), fill=(190, 190, 200))
        y += 28 * (1 + len(wrap(line, 120).splitlines()) - 1) + 6
    return img


def frames_for(ep_dir: Path, label: str):
    ep = json.loads((ep_dir / "episode.json").read_text())
    out = []
    for k in range(ep["steps"]):
        shot = ep_dir / f"{k:03d}.png"
        if shot.exists():
            out.append(step_frame(ep, k, label, shot))
    final = ep_dir / "final.png"
    if final.exists():  # end state after the last action
        img = step_frame(ep, ep["steps"], label, final)
        ImageDraw.Draw(img).text((W - 260, 52), "Final screen", font=font(20, True), fill=ACCENT)
        out.append(img)
    return out, result_card(ep, label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", action="append", required=True)
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sec-per-step", type=float, default=1.2)
    ap.add_argument("--card-sec", type=float, default=6)
    ap.add_argument("--scale", type=float, default=None, help="default 1.0 single, 0.6 side by side")
    args = ap.parse_args()
    runs = [frames_for(Path(e), l) for e, l in zip(args.ep, args.label)]
    scale = args.scale or (1.0 if len(runs) == 1 else 0.6)
    n = max(len(r[0]) for r in runs)
    fps = 10
    per_step, per_card = max(1, round(args.sec_per_step * fps)), round(args.card_sec * fps)
    tmp = Path(tempfile.mkdtemp())
    idx = 0

    def compose(imgs):
        imgs = [im.resize((int(im.width * scale), int(im.height * scale))) for im in imgs]
        w = sum(im.width for im in imgs) + 10 * (len(imgs) - 1)
        h = max(im.height for im in imgs)
        canvas = Image.new("RGB", (w + w % 2, h + h % 2), (0, 0, 0))
        x = 0
        for im in imgs:
            canvas.paste(im, (x, 0))
            x += im.width + 10
        return canvas

    for k in range(n):  # shorter runs hold their final screen
        frame = compose([r[0][min(k, len(r[0]) - 1)] for r in runs])
        for _ in range(per_step):
            frame.save(tmp / f"{idx:06d}.png"); idx += 1
    card = compose([r[1] for r in runs])
    for _ in range(per_card):
        card.save(tmp / f"{idx:06d}.png"); idx += 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio_ffmpeg  # bundled ffmpeg with libx264 (system builds may lack it)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "%06d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)], check=True)
    shutil.rmtree(tmp)
    print(f"{out} ({idx / fps:.0f} s)")


if __name__ == "__main__":
    main()
