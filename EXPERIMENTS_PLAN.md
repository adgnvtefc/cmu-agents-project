# Experiments plan: SFT, skill files, and long-trajectory tasks

Branch: `exp/sft-skill-longhorizon`. Builds on [PLAN.md](PLAN.md) and [STATUS.md](STATUS.md).

## Starting point (from STATUS.md)
- Pipeline (mock apps, recorder, C0–C5 arms, offline + online eval) works end to end, but **only on
  Apple silicon via MLX** (`mlx_vlm` in `agent/run.py`, `eval/offline.py`, `train/*`, `agent/skillfile.py`).
- Results so far are **oracle (scripted) demos, 2 of 12 (user, skill) pairs, 1 seed**.
  With the dated prompt, C3 (per-user LoRA) is the best arm online (Alice×calendar 4/6, Bob×send_email 5/6);
  C1 (demos in prompt) is best offline and on preference adherence. C2 (skill file) has only been tested
  with a local 7B writer.
- Every current task finishes in about 10–20 steps. No long-horizon tasks exist.
- `data/`, `models/`, `adapters/`, `results/`, `skills/` are gitignored, so they are not in the clone.

## Phase 0: port to this machine (blocks everything else)
This server has 2× RTX A6000 (48 GB each) and no MLX, so the MLX code paths must be ported to
PyTorch (HF `transformers` + `peft`). UI-TARS-1.5-7B in bf16 needs ~16 GB for inference, and LoRA
training with gradient checkpointing fits on one A6000.

- [x] 0.1 `uv sync` on Linux: make `mlx-vlm` an optional macOS-only dependency; add `torch`, `transformers`,
      `peft`, `accelerate`, `qwen-vl-utils`.
- [x] 0.2 Add a backend layer `agent/backend.py` with one interface (`load(model, adapter)`, `generate(messages, images)`),
      giving both an MLX and a torch implementation, and switch `agent/run.py`, `eval/offline.py` and `agent/skillfile.py` to it.
- [x] 0.3 Download UI-TARS-1.5-7B (HF weights) to `models/`. Pin `max_pixels` so the 1288×812 viewport is not resized.
- [x] 0.4 Port `train/train_adapters.py` to a torch/PEFT trainer (`train/train_lora_torch.py`): same SFT rows from
      `train/build_sft.py`, loss on the current turn only, the same recipe (r16, α16, lr 5e-5, warmup 20, 4 epochs),
      and the NaN/divergence guard.
- [x] 0.5 Parity check: regenerate oracle demos (`scripts.make_oracle_demos`), then reproduce the C0/C1/C3 rows for
      Alice×calendar (dated prompt) within noise. The torch numbers become the new baseline.
- [ ] 0.6 Get any human demos (`data/raw/`) and trained adapters from Hanmo, if they exist.

## Experiment 1: supervised fine-tuning on recorded trajectories (C3 and variants)
Goal: make the per-(user, skill) LoRA competitive on all 12 pairs, not just 2.
- [ ] 1.1 Recipe sweep on 2 dev pairs (the deferred decision 3 in STATUS): epochs {4, 8} × lr {5e-5, 1e-4} × rank {16, 32},
      choosing by held-out step accuracy (not loss). Freeze the winner.
- [x] 1.2 Train C3 for all 12 pairs, plus C5 (other users, same skill) and C6 (pooled) controls, 2 seeds for C3/C5.
- [ ] 1.3 Data-scaling curve: k ∈ {1, 3, 5} demos (N4), to show how fast each arm learns.
- [ ] 1.4 Optional, if time allows: C3 + demos in context (N3) or a C1→C3 distillation (train on C1's own rollouts), since
      the two arms win on different things (procedure vs preference values).
- [x] 1.5 Offline + online eval on the test split, summarised with `eval/summarize*.py`.

## Experiment 2: skill file summarised from trajectories (C2/C4)
Goal: a fair test of "skill in the prompt" with a strong writer.
- [ ] 2.1 Upgrade `agent/skillfile.py` to a frontier writer (Claude API, `claude-opus-5-5`) behind a `--writer` flag;
      keep the local 7B writer as an ablation. Same inputs as today (instructions, step thoughts, actions); never the persona card.
- [x] 2.2 Writer variants: (a) text-only actions, (b) actions plus 1–2 key screenshots, (c) a "habits only" short file.
      This tests whether the file needs procedure, preferences, or both.
- [x] 2.3 Generate skill files for all 12 pairs; manually spot-check for hallucinated habits (the "always 14:00" bug).
- [x] 2.4 Evaluate C2 (skill file) and C4 (LoRA + skill file) offline and online on the same test tasks as Exp 1.

## Experiment 3: long-trajectory tasks (LoRA vs skill file at long horizon)
Goal: test whether the ranking flips when tasks need 30–60 steps, where in-context demos get
long, history gets truncated, and errors compound.
- [x] 3.1 Design ~6 long task templates by composing existing skills, with persona preferences at several points, e.g.
      - "Process this week's receipts": find 4 receipt emails → file each → save each attachment into the persona's Drive folder with their naming habit.
      - "Prep for the vendor meeting": find the contract email, file it, schedule the meeting, email the attendees an agenda.
      - "Inbox zero for Finance": file 6 emails by type, then send one summary email to Leo.
      Each template gets train (5), test (3), and dev instances, as for the short tasks.
- [x] 3.2 Implement them in `apps/tasks.py` + `apps/checkers.py` (per-subgoal success, per-preference adherence, collateral damage),
      plus oracle drivers in `recorder/oracle.py`. Extend `scripts/validate_checkers.py` (oracle passes, no-op fails, no cross-persona pass).
- [x] 3.3 Record oracle demos (and human demos if feasible); confirm the median length is ≥30 steps.
- [x] 3.4 Arms: C0, C1 (demos in context, which will hit context limits: report truncation), C2 skill file, C3 LoRA trained on
      long demos, C3-short (LoRA trained only on the component short-task demos, which tests compositional transfer), C4.
- [x] 3.5 Metrics: full-task success, **subgoal completion rate**, preference adherence, **success vs step index**
      (where each arm breaks down), loops, tokens/step, latency. Raise the online step cap (≥80).

## Deliverables
- [x] Results tables per experiment in `results/` and a short write-up appended to STATUS.md.
- [x] Commits on `exp/sft-skill-longhorizon`, pushed to origin when each phase works.

## Open decisions
1. **Compute:** local A6000s (recommended: free, enough for 7B LoRA) vs Modal/AWS.
2. **Skill writer:** needs an Anthropic API key for Exp 2.1.
3. **Data:** are there human demos yet? If not, run everything on oracle demos first and treat human demos as a later rerun.
4. **Scope if time is short** (poster is Nov 30/Dec 1): order is Phase 0 → Exp 2 (cheapest) → Exp 3 design + oracle → Exp 1 sweep → full runs.

## Outcome (Nov 30)
Done with these deviations; results in STATUS.md §8–9.
- 0.6 (human demos/adapters from the teammate) not done: everything uses re-recorded oracle demos.
- 1.1 recipe sweep, 1.3 k-demo curve, 1.4 distillation, and a 2nd seed: not run (deadline).
  1.2 ran C3 for all 12 pairs; C5 for send_email + calendar only; C6 with 1 epoch.
- 2.1: no API credits, so the skill writers are local Qwen2.5-VL-7B and Qwen2.5-VL-32B (4-bit).
- 3.x: 6 long templates built and validated; arms run on long_mixed, long_finance, long_followup for
  Alice and on long_followup for Bob and Carol.
