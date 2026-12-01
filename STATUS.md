# Status — Sat Nov 21 (autonomous block, 14:53–16:50)

Architecture (unchanged from PLAN.md): **mock apps → recorder → demos → {C1 demos-in-prompt,
C2 skill file, C3 per-(user, skill) LoRA, C5/C6 controls} → offline + online evaluation.**
Everything runs locally on the Mac Studio (M5 Ultra, 96 GB) via MLX. No cloud.

## 1. What is true now

| Layer | State | Evidence |
|---|---|---|
| Mock apps (Mail, Calendar, Drive) | ✅ done | 32 task instances × 3 personas; checkers pass all 96 scripted demos, fail no-op, never pass another persona's prefs |
| Recorder | ✅ done, 3 bugs fixed today | element map per frame; event time taken in-page; 601/608 recorded clicks self-consistent (the 7 others are in 3 demos recorded under GPU load, flagged stale; see §4) |
| Demo data | ⚠️ oracle only | `data/oracle/`: 96 scripted demos (dev data). **Human demos: 0 recorded yet** |
| Model runtime | ✅ local | UI-TARS-1.5-7B bf16 in MLX: 2–3 s per agent step, 18 GB |
| Training (C3/C5/C6/N1) | ✅ pipeline works, recipe being tuned | `train/train_adapters.py`, divergence guard; ~25 min per adapter (70 samples × 4 epochs); see §3 |
| Full-study batch | ✅ written, not run | `scripts/overnight.sh` (skill files → C3/C5/C6 → offline eval of all arms) |
| C1 demos in prompt | ✅ | `agent/context.py` |
| C2 skill file | ⚠️ provisional writer | `agent/skillfile.py` uses local Qwen2.5-VL-7B; PLAN says frontier model (needs API key) |
| Offline eval | ✅ | element-level click scoring + preference-critical split (`eval/summarize.py`) |
| Online eval (live agent) | ✅ | `agent/run.py`; zero-shot gate passed; loop detector |
| Router (R) | ✅ simple version | `agent/router.py`: 33/36 held-out instructions to the right skill; the 3 misses fall back to the base model (0 wrong-adapter routes) |

## 2. Results so far (oracle demos, Alice × calendar, 3 test demos = 42 steps)

**Offline** (teacher-forced next action; click correct if it would hit the same element):

| Arm | What the model gets | All steps (n=42) | Pref-critical (n=9) | Other steps (n=33) |
|---|---|---|---|---|
| C0 | nothing (zero-shot) | 31% | 3/9 | 30% |
| C1 | Alice's 5 demos as text in the prompt | **81%** | **9/9** | **76%** |
| C2 | skill file written from the 5 demos | 69% | 8/9 | 64% |
| C3 | per-(Alice, calendar) LoRA, no prompt context | 62% | 6/9 | 61% |
| C4 | LoRA + skill file | 71% | 6/9 | 73% |
| C5 | calendar LoRA trained on **Bob's + Carol's** demos (control) | 45% | **0/9** | 58% |

95% CIs are about ±14 points on all-steps and ±30 on pref-critical, so only C0 vs the rest is
clearly separated. Read these as a pipeline dry run, not a result.

What the errors show:
- **C5 is the key control, and it behaves as the design needs:** an adapter trained on other
  users' calendar demos gets 0/9 of Alice's preference steps. It applies *their* habits instead:
  it types Bob's 15:00 / 11:00 start times where Alice uses 14:00 / 10:00. Alice's own adapter
  (C3) gets 6/9. So the per-user adapter carries *that user's* choices, not just "how to use the
  calendar app".
- **C3 learned Alice's values but not all of her steps.** It types her 14:00 / 10:00 start
  times and picks her 10-minute reminder, but in all 3 test demos it skips clicking "30 min"
  (it goes straight to Guests, leaving the 60-minute default). It also sometimes repeats the
  previous step's action, the same "where am I" failure seen in the one-demo overfit test.
- **C2's one critical miss is the writer's fault:** the local model wrote "start time is always
  14:00", so the agent booked a morning meeting at 14:00. A stronger writer should fix this.
- **Some offline 'errors' are harmless:** C3 types "Theo Brooks" where the demo typed the email
  address; the app accepts names. The online checker (below) is the fairer judge.
- **Oracle demos flatter C1:** scripted demos repeat an identical procedure, so copying them from
  the prompt is easy. Human demos will vary more.

**Online** (agent operates the app live; checker scores the final state; same 3 test tasks):

| Arm | Task success | All prefs + success | Pref adherence | Avg steps | Stuck in a loop | Prompt tokens / step | s / step |
|---|---|---|---|---|---|---|---|
| C0 zero-shot | 0/3 | 0/3 | 0% | 19.3 | 2/3 | 4,999 | 3.1 |
| C1 demos in prompt | 0/3 | 0/3 | **87%** | 14.3 | 0/3 | 6,814 | 3.3 |
| C2 skill file | 0/3 | 0/3 | 0% | 18.7 | 3/3 | 5,295 | 3.2 |
| C3 per-user LoRA | **2/3** | 0/3 | 40% | **11.0** | 0/3 | **4,114** | **2.4** |
| C4 LoRA + skill file | 0/3 | 0/3 | **93%** | 15.3 | 0/3 | 4,642 | 2.6 |

Why each arm fails (read from the episode logs):
- **C0 / C2** never save the event: they click ~26 px below the "Save" button and repeat until the
  loop detector stops them. The skill file does not fix this; it is a grounding problem.
- **C1 / C4** do Alice's whole procedure (14:00/10:00, 30 min, video, 10-min reminder) but type the
  **wrong date** for relative days ("Thursday" → 2026-11-21 instead of 11-19). Date arithmetic,
  not personalization, is what fails them.
- **C3** is the only arm that reliably completes the task (it learned exactly where "Save" is
  and the date pattern) but skips Alice's 30-min / video / reminder steps.

**The picture this suggests (n = 3, oracle demos, so a hypothesis, not a finding):** the adapter
carries *how to operate the UI* (grounding, step order, finishing), while prompt context carries
*this user's choices*. That matches the split the literature predicts and is exactly what the
full C1–C5 comparison on human demos is designed to test.

Preference-critical step = a step where Alice's correct action differs from every other persona's
on the same task (e.g. typing "14:00", clicking "30 min", "10 min before"). 9 of 42 steps.

Zero-shot live gate (base model, Alice, one test task per skill): 2/4 tasks completed
(send email, file email); 1/4 also matched all preferences (file email, by coincidence:
"file it" → Archive is Alice's habit). Failures: calendar — repeatedly clicks 26 px below
"Save"; receipts — never opens files to find the right one.

## 3. Training recipe findings

1. **Average loss hides the decision.** In UI-TARS output, almost every target token is
   boilerplate; the action is decided by 1–2 tokens (e.g. first coordinate digit, first word typed).
   An adapter at loss 0.16 still picked the wrong action on 10/15 training steps; the decision
   tokens were at 2–2.5 nats. → Judge adapters by held-out step accuracy, not loss.
2. **Stability.** lr 2e-4 → NaN; lr 1e-4 + mlx-vlm grad-clip → NaN by iter 25; lr 1e-4 (α=32)
   diverged after ~40 iters on 70 samples. Current recipe: **lr 5e-5, rank 16, α 16, warmup 20,
   4 epochs, no grad-clip**, with an automatic divergence guard.
3. Step thoughts are now templated from the recorded element (e.g. *Next, I'll click the Start
   time field.*) instead of empty, so the model keeps its native Thought→Action style.

## 4. Bugs found and fixed today
- Element map could come from a later page (captured after the screenshot) → captured first, URL checked.
- Click events were timestamped on arrival in Python; under GPU load they arrived late, so
  post-click frames were used as "pre-action" frames → events now carry page-side timestamps.
- `mlx_vlm.train --epochs` crashes without a config file → we pass `--iters` instead.

## 5. Not done / decisions for you
**Not done**
- **No human demos yet.** All numbers above come from scripted oracle demos of 1 persona × 1
  skill. The paper needs the 96 human recordings (recorder is ready; see README).
- C5 (same skill, other users), C6 (pooled) and N1 are implemented in `train/train_adapters.py`
  but not trained yet. Each run takes ~25–50 min on this Mac, so they belong in an overnight batch.
- Router is lexical (TF-IDF over the user's demo instructions); paraphrases with no shared
  words fall back to the base model. An embedding router is an easy upgrade if needed.
- 3 oracle demos still have flagged stale frames (recorded under GPU load); re-record when idle.
- The proposal's "record → train → use" end-user flow has no single UI yet (recorder CLI +
  training CLI + agent CLI exist separately).

**Decisions for you**
1. **When do the 96 human demos get recorded, and who plays which persona?** Everything
   downstream waits on this. Two people can cover 3 personas (one person plays two).
2. **C2 skill writer:** add an Anthropic API key so a frontier model writes the skill files (as
   PLAN.md says), or accept the local 7B writer and report it as a limitation.
3. **LoRA recipe before the full batch:** current recipe (lr 5e-5, 4 epochs) is stable but trails
   in-context demos. Proposed: one overnight sweep on 2 dev pairs (epochs 4 vs 8, lr 5e-5 vs
   1e-4 with warmup), picked by held-out step accuracy, then freeze it for all adapters.
4. **Calendar dates:** relative days ("next Tuesday") make every arm fail on date arithmetic,
   which hides the personalization signal. Recommended: keep the wording but add the date
   ("Thursday, Nov 19") to calendar instructions, so success measures the skill, not arithmetic.
   This changes 8 task instances; human recording should start after this is decided.

## 6. C3-improvement study (Sat Nov 21, 17:48–23:40) — dev split, oracle demos, seed 0
Five ways to improve the per-(user, skill) LoRA, each using only what a deployed system has (the
user's demos, other users' demos, the base model, the app, persona-independent task checks).
Code: `train/improve.py`, `train/weighted_sft.py`, `scripts/improve_pair.sh`.
Research behind the five: `reports/Improving per user LoRA adapters.md`.

| Arm | Change vs C3 | Alice×calendar offline all / critical (18) | online success · pref adherence | Bob×send_email offline all / critical (12) | online success · pref adherence |
|---|---|---|---|---|---|
| C0 | base model | 42% / 5 | 0/6 · 0% | 44% / 0 | 3/6 · 25% |
| C1 | demos in prompt | **85% / 18** | 1/6 · **77%** | 74% / 3 | 2/6 · 29% |
| C3 | per-user LoRA | 71% / 12 | 2/6 · 40% | 80% / 5 | **5/6 · 75%** |
| A1 | + self-training on C3+demos rollouts | 51% / 6 | 0/6 · 0% | **87%** / 6 | 0/6 · 75% |
| A2 | + DPO vs other users' actions | 76% / **17** | 0/6 · 0% | 72% / 3 | 2/6 · 33% |
| A3 | init from C5, then user demos | 52% / 6 | 4/6* · 40% | — (C5 hit NaN) | — |
| A4 | habit thoughts, ×3 upsampling | 37% / 8 | 0/6 · 0% | — (hit NaN) | — |
| A5 | hard-token weighted loss | 50% / 0 | 0/6 · 0% | 80% / 5 | 5/6 · 75% |

\* A3 never emits `finished`; it starts a second event in 2 of 6 runs, so 4/6 overstates it.

**Result: no approach beats plain C3 on both pairs.**
- A2 is the only arm that adds the missing *click* preferences (it clicks "30 min"; C3 never
  does), but online its Thought and Action stop matching and it loses track of the form → 0/6.
  On Bob (preferences inside typed text) it is worse than C3.
- A1 is best offline on Bob but online sends emails with no body (clicks Message, then Send).
- A4 and A5 degrade the model on Alice (A4 types without clicking fields; A5 types garbage).
- Biggest confound: relative weekdays ("Tuesday") → every arm types wrong dates; this, not
  preferences, decides most calendar failures (see decision 4).
- Instability: 2 of 8 trainings hit NaN in bf16 (Bob C5, Bob A4).
- Bob's sign-off ("- Bob") is missed by every arm: the one preference inside long free text.

Caveats: oracle (scripted) demos, 6 dev tasks per pair, one seed, step CIs are optimistic.

## 7. Rerun with today's date in the prompt + A2b (Sun Nov 22–Mon Nov 23) — dev split, oracle demos, seed 0
`PROMPT_DATE=1` adds "Today is Monday, November 16, 2026" to every prompt (training and eval); C3
retrained with it. A2b = A2 + SFT anchor (ORPO from C3 over every demo step). Script:
`scripts/dated_pair.sh`; results under `results/*/oracle_dated/`.

| Arm | Alice×calendar offline all / critical | online success · adherence | Bob×send_email offline all / critical | online success · adherence |
|---|---|---|---|---|
| C0 | 40% / 4 of 18 | 0/6 · 0% | 44% / 0 of 12 | 0/6 · 0% |
| C1 | **88%** / 18 | 3/6 · **87%** | 70% / 2 | 3/6 · 29% |
| C3 | 81% / **18** | **4/6** · 67% | **78%** / 3 | **5/6 · 88%** |
| A2b | 67% / 17 | 0/6 · 0% | 70% / 2 | 3/6 · 71% |

- The date line lifted C3 on Alice from 2/6 → 4/6 and 40% → 67% adherence; offline critical 12 → 18/18.
- A2b still fails online on Alice (date typed as 11/17/2026, morning time, then loops) and is below C3 on Bob.
- Bob's emails contain no dates, so his C3 change (75% → 88%) is retraining variance, not the date.
- Scope: 2 of 12 pairs, scripted demos, 6 tasks each, one seed. A pilot finding, not a settled recipe.

## 8. Linux/CUDA port + new experiments (Nov 28–30, branch exp/sft-skill-longhorizon)
Plan: [EXPERIMENTS_PLAN.md](EXPERIMENTS_PLAN.md). Hardware: 2× RTX A6000 (48 GB), PyTorch + PEFT
(`agent/backend.py`, `train/lora_torch.py`); MLX still works on macOS. UI-TARS-1.5-7B bf16: ~4 s per
agent step, LoRA training ~6.3 s/step (26 GB peak), ~30 min per C3 adapter.

**Parity with the MLX runs** (Alice × calendar, dated prompt, dev split, oracle demos, seed 0; compare §7):

| Arm | Offline all (MLX → torch) | Pref-critical (torch) | Online success (MLX → torch) | Pref adherence (torch) |
|---|---|---|---|---|
| C0 zero-shot | 40% → 39% | 5/18 | 0/6 → 0/6 | 0% |
| C1 demos in prompt | 88% → 82% | 18/18 | 3/6 → 3/6 | 90% |
| C3 per-user LoRA | 81% → **96%** | 18/18 | 4/6 → **4/6** | **100%** |

C0/C1 match within noise, so the port is faithful. Torch C3 is stronger offline (loss 0.0004, no
divergence); one seed, 6 tasks. C1 still misses the video toggle on 3/6 online runs.

**Recorder bug found and fixed** (`recorder/record.py`, `recorder/actions.py`, `recorder/oracle.py`):
a screenshot that straddled a page navigation hung for its 3 s timeout, so actions in that window
were paired with a frame of the previous page. Under load this hit 12% of clicks in the long demos
(140/180 demos) and 4.7% in the atomic demos (33/168). Fix: 600 ms screenshot timeout, frames
chosen by matching URL, oracle waits for navigations. Affected demos were moved to
`data/*_stale/` and re-recorded (`scripts/rerecord_demos.sh`): atomic set now 0/1062 inconsistent
clicks. Adapters trained on affected demos were deleted and are being retrained.

**Long-trajectory tasks** (`apps/long_tasks.py`): 6 templates × 10 instances (5 train / 3 test / 2 dev),
3–5 chained sub-goals each, calendar dates explicit; per-sub-goal success + preference checks
(`check_long`); oracle passes / no-op fails / no cross-persona pass on the validated instances.

**In progress:** C3 for all 12 pairs (2 done), N1 (C3-short) for Alice, long demo re-recording,
then Experiment 3 (`scripts/long_horizon.sh`) on long_mixed / long_finance / long_followup.
Experiment 2 (Claude-written skill files) waits on an Anthropic API key.

### 8a. Experiment 3, first template (Alice × long_mixed, 3 test tasks, 5 sub-goals each, step cap 90)
Oracle demos, dated prompt, seed 0. Skill-file arms use Qwen2.5-VL-32B (4-bit) as the writer.

| Arm | Full task | Sub-goals done | Sub-goals with all prefs | Pref adherence | Avg steps | Looped |
|---|---|---|---|---|---|---|
| C0 zero-shot | 0/3 | 13% | 0% | 7% | 34 | 2/3 |
| C1 5 long demos in prompt | 0/3 | 27% | 0% | 23% | 54 | 0/3 |
| C2short atomic skill files (concatenated) | 0/3 | 0% | 0% | 7% | 23 | 3/3 |
| **C3long LoRA on 5 long demos** | 0/3 | **47%** | **27%** | **54%** | 59 | 0/3 |
| C3short per-user LoRA on atomic demos (N1) | 0/3 | 20% | 13% | 21% | 36 | 0/3 |
| C2long / C4 | pending (long skill files are written after the GPU 1 pipeline) | | | | | |

No arm finishes a whole 5-part task, but the LoRA trained on long demos completes about 2× the
sub-goals of in-context demos and follows 54% of preferences (C1: 23%). Short-task skill files
pasted into the prompt do worst (the agent loops); a LoRA trained only on short tasks transfers
weakly (20% sub-goals). One template, one persona, 3 tasks: a first signal, not a finding.

### 8b. Experiment 1: all 12 (user, skill) pairs, test split (36 tasks)
Oracle demos (re-recorded with the recorder fix), dated prompt, seed 0, per-user LoRA recipe
unchanged (r16, α16, lr 5e-5, 4 epochs). Offline = teacher-forced next action on the 3 test demos
per pair (365 steps); online = live agent on the 3 test tasks per pair, checker on the final state.

| Arm | Offline step acc. | Online success | Success + all prefs | Pref adherence | Looped |
|---|---|---|---|---|---|
| C0 zero-shot | 37.3% | 18/36 | 0/36 | 22% | 12/36 |
| C1 5 demos in prompt | 77.0% | 22/36 | 7/36 | 43% | 7/36 |
| **C3 per-user LoRA** | **96.7%** | **32/36** | **30/36** | **97%** | **0/36** |

Online by skill (success / success+all prefs, out of 9):

| Arm | send_email | file_email | calendar | organize_files |
|---|---|---|---|---|
| C0 | 7 / 0 | 8 / 0 | 0 / 0 | 3 / 0 |
| C1 | 9 / 0 | 9 / 5 | 0 / 0 | 4 / 2 |
| C3 | 9 / 8 | 8 / 8 | 6 / 6 | 9 / 8 |

On scripted demos the per-user LoRA dominates on every skill: it completes 32/36 tasks and gets
every preference right on 30, against 7/36 for in-context demos. C1 knows the preferences
offline (it often types the right values) but fails online on calendar (0/9: for Bob and Carol it
never saves the event, 6/6 loop or time out; for Alice it saves the event on the wrong date, one day off,
without the topic keyword in the title)
and drops preferences inside long free text (send_email sign-offs/prefixes). Caveat: oracle demos are
identical in procedure, which favours a LoRA; human demos will vary more. One seed.

### 8c. Experiment 3, second template (Alice × long_finance, 3 test tasks, 5 sub-goals each)

| Arm | Full task | Sub-goals done | Sub-goals with all prefs | Pref adherence | Avg steps | Looped |
|---|---|---|---|---|---|---|
| C0 zero-shot | 0/3 | 7% | 0% | 18% | 18 | 3/3 |
| C1 5 long demos in prompt | 0/3 | 33% | 13% | 35% | 35 | 1/3 |
| C2short atomic skill files | 0/3 | 7% | 0% | 18% | 29 | 3/3 |
| **C3long LoRA on 5 long demos** | **1/3** | **67%** | **67%** | **83%** | 42 | 0/3 |
| C3short per-user LoRA on atomic demos | 0/3 | 7% | 0% | 18% | 23 | 0/3 |

Same ordering as long_mixed, wider gap: the long-demo LoRA completes 2× the sub-goals of in-context
demos with all preferences on every sub-goal it finishes, and solves one whole 5-part task. A LoRA
trained only on short tasks does not transfer (7% sub-goals); C2long/C4 pending.

### 8d. Experiment 3, third template (Alice × long_followup: email, meeting, email; 3 test tasks)

| Arm | Full task | Sub-goals done | Sub-goals with all prefs | Pref adherence | Avg steps | Looped |
|---|---|---|---|---|---|---|
| C0 zero-shot | 0/3 | 22% | 0% | 6% | 20 | 3/3 |
| C1 5 long demos in prompt | 0/3 | 44% | 0% | 28% | 52 | 0/3 |
| C2short atomic skill files | 0/3 | 0% | 0% | 0% | 19 | 3/3 |
| **C3long LoRA on 5 long demos** | **2/3** | **89%** | **89%** | **100%** | 37 | 0/3 |
| C3short per-user LoRA on atomic demos | 1/3 (prefs 0/3) | 78% | 56% | 95% | 36 | 0/3 |

### 8e. Experiment 3 so far, pooled over the 3 templates (Alice, 9 long test tasks, 39 sub-goals)

| Arm | Full tasks | Sub-goals done (mean of templates) | Pref adherence (mean) |
|---|---|---|---|
| C0 zero-shot | 0/9 | 14% | 10% |
| C1 long demos in prompt | 0/9 | 35% | 29% |
| C2short atomic skill files | 0/9 | 2% | 8% |
| **C3long LoRA on long demos** | **3/9** | **68%** | **79%** |
| C3short LoRA on atomic demos | 1/9 | 35% | 45% |

The long-demo LoRA is the only arm that finishes whole long tasks (3/9) and roughly doubles the
sub-goals of in-context demos on every template. Transfer from a short-task LoRA depends on the
template: strong when the long task is mostly the same short skills in sequence (long_followup:
78% sub-goals), weak on mixed or finance chains (7–20%). Pasting short-task skill files into the
prompt hurts (loops). Pending: C2long / C4 (skill file written from the long demos), other personas.

### 8f. Experiment 3 with the long-demo skill file (C2long) and LoRA + skill file (C4), Alice, 3 templates
Skill files written by Qwen2.5-VL-32B (4-bit) from the same 5 long demos. Sub-goals done / pref adherence:

| Arm | long_mixed | long_finance | long_followup | Mean sub-goals | Mean adherence | Full tasks |
|---|---|---|---|---|---|---|
| C1 long demos in prompt | 27% / 23% | 33% / 35% | 44% / 28% | 35% | 29% | 0/9 |
| C2long skill file from long demos | 27% / 14% | 13% / 24% | 22% / 17% | 21% | 18% | 0/9 |
| **C3long LoRA on long demos** | 47% / 54% | **67% / 83%** | **89% / 100%** | **68%** | **79%** | **3/9** |
| C4 LoRA + skill file | **60% / 82%** | 67% / 78% | 44% / 54% | 57% | 71% | 1/9 |

The skill file alone is weaker than raw demos in context (21% vs 35% sub-goals). Adding it to the
LoRA helps on the most heterogeneous template (long_mixed) but hurts on long_followup, so pooled the
LoRA alone stays best: H3 ("C4 ≥ best single arm") does not hold here. One persona, 3 tasks per
template; Bob and Carol runs started (GPU 1).

### 8g. Experiment 2: skill files summarized from demos (all 12 pairs, 36 test tasks)
Local writers, no API: Qwen2.5-VL-7B-Instruct (the writer used before) and Qwen2.5-VL-32B-Instruct
(4-bit). Variants: full (procedure + habits), shots (+ screenshots of 2 completed demos), habits
(preferences only). The agent is always UI-TARS-1.5-7B; the skill file goes in its prompt.

| Arm | Offline step acc. | Online success | Success + all prefs | Pref adherence | Looped |
|---|---|---|---|---|---|
| C0 zero-shot | 37.3% | 18/36 | 0/36 | 22% | 12 |
| C1 5 demos in prompt | 77.0% | 22/36 | 7/36 | 43% | 7 |
| C2 Qwen-7B, full | 71.8% | 16/36 | 9/36 | 46% | 11 |
| C2 Qwen-32B, full | 76.4% | 20/36 | 8/36 | 47% | 11 |
| C2 Qwen-32B, shots | 76.4% | 14/36 | 7/36 | 40% | 11 |
| C2 Qwen-32B, habits only | 71.8% | 21/36* | 10/36* | 49% | 10 |
| **C3 per-user LoRA** | **96.7%** | **32/36** | **30/36** | **97%** | **0** |
| C4 LoRA + Qwen-32B skill file | 89.0% | 21/36 | 16/36 | 75% | 0 |

\* 2 episodes first lost to an agent crash on an unknown key name were re-run after the fix (agent/run.py).

Online success + all prefs by skill (out of 9): C2-32B-full send 2, file 6, calendar 0, organize 0;
C4 send 5, file 6, calendar 2, organize 3; C3 send 8, file 8, calendar 6, organize 8.

Findings: (1) a skill file is about as good as raw demos in context (8–9 vs 7 of 36 with all prefs),
not better; neither fixes calendar (0/9 for every C2 variant; the runs inspected loop on the event form). (2) The writer barely
matters: 32B ≈ 7B, and adding screenshots or reducing to habits does not help. (3) Adding the skill
file to the LoRA hurts it (16 vs 30 of 36): the adapter was trained without that text in the prompt,
so the extra context moves it off its training distribution. The demonstrated knowledge works best
in the weights alone.

### 8h. Experiment 3, second persona (Bob × long_followup, 3 test tasks)

| Arm | Full task | Sub-goals done | Sub-goals with all prefs | Pref adherence | Looped |
|---|---|---|---|---|---|
| C0 zero-shot | 0/3 | 22% | 0% | 11% | 3/3 |
| C1 long demos in prompt | 0/3 | 56% | 11% | 38% | 0/3 |
| C2long skill file from long demos | 0/3 | 0% | 0% | 0% | 3/3 |
| C2short atomic skill files | 0/3 | 0% | 0% | 0% | 3/3 |
| **C3long LoRA on long demos** | **2/3** | **89%** | **89%** | **100%** | 0/3 |
| C3short LoRA on atomic demos | 0/3 | 56% | 22% | 73% | 0/3 |
| C4 LoRA + skill file | 1/3 | 67% | 56% | 92% | 0/3 |

Bob reproduces Alice's long_followup result exactly for C3long (2/3 tasks, 89% sub-goals, 100%
prefs). Skill files alone fail outright for Bob (the agent loops), and adding one to the LoRA again
costs a task (C4 1/3 vs C3long 2/3).

### 8i. Experiment 3, third persona (Carol × long_followup) and all three users on long_followup

Carol (3 test tasks):

| Arm | Full task | Sub-goals done | Sub-goals with all prefs | Pref adherence | Looped |
|---|---|---|---|---|---|
| C0 zero-shot | 0/3 | 22% | 0% | 6% | 2/3 |
| C1 long demos in prompt | 1/3 (prefs 0/3) | 56% | 0% | 35% | 1/3 |
| C2long skill file from long demos | 0/3 | 11% | 0% | 17% | 3/3 |
| C2short atomic skill files | 0/3 | 0% | 0% | 0% | 2/3 |
| **C3long LoRA on long demos** | **2/3** | **89%** | **89%** | **100%** | 0/3 |
| C3short LoRA on atomic demos | 2/3 | 78% | 78% | 78% | 0/3 |
| C4 LoRA + skill file | 2/3 | 89% | 89% | 100% | 0/3 |

long_followup, Alice + Bob + Carol pooled (9 tasks, 27 sub-goals):

| Arm | Full tasks (all prefs) | Sub-goals done | Sub-goals with all prefs | Pref adherence |
|---|---|---|---|---|
| C0 zero-shot | 0/9 | 22% | 0% | 8% |
| C1 long demos in prompt | 0/9 | 52% | 4% | 34% |
| C2long skill file from long demos | 0/9 | 11% | 0% | 11% |
| C2short atomic skill files | 0/9 | 0% | 0% | 0% |
| **C3long LoRA on long demos** | **6/9** | **89%** | **89%** | **100%** |
| C3short LoRA on atomic demos | 2/9 | 70% | 52% | 82% |
| C4 LoRA + skill file | 4/9 | 67% | 63% | 82% |

The long-demo LoRA gives the same result for all three users (2/3 tasks, 89% sub-goals, 100%
prefs each). Every in-context arm (demos, skill files) solves no task with all preferences.

### 8j. Controls: is the LoRA personal, or just "how to use the app"? (H4, H5)
C5 = LoRA trained on the **other two users'** demos of the same skill (send_email + calendar, 6 pairs).
C6 = one **pooled** LoRA over all users and all skills (1 epoch). Test split, same tasks as 8b.

send_email + calendar (18 tasks):

| Arm | Offline step acc. | Online success | Success + all prefs | Pref adherence |
|---|---|---|---|---|
| C0 zero-shot | 36.5% | 7/18 | 0/18 | 15% |
| C1 demos in prompt | 78.4% | 9/18 | 0/18 | 30% |
| **C3 this user's LoRA** | **96.4%** | **15/18** | **14/18** | **99%** |
| C5 other users' LoRA | 64.9% | 15/18 | 0/18 | 15% |
| C6 pooled LoRA (sub-sample) | 77.0% | 15/18 | 0/18 | 43% |

All 12 pairs: C6 pooled 30/36 success, **1/36** with all prefs, 35% adherence (C3: 32/36, 30/36, 97%).

**H4 holds:** a LoRA trained on other users' demos completes the task as often as the user's own
(15/18 vs 15/18) but follows none of this user's preferences (adherence 15%, same as zero-shot).
**H5 holds:** pooling all users teaches the app (30/36 success) but averages the preferences away
(1/36 with all prefs). The per-user adapter carries *this user's* choices, not just app skill.

## 9. Summary of the new experiments (Nov 28–30)
All on UI-TARS-1.5-7B, oracle (scripted) demos re-recorded with the recorder fix, dated prompt,
seed 0, 5 demos per (user, skill).

1. **SFT on recorded trajectories works best (Exp 1).** A per-(user, skill) LoRA completes 32/36 short
   test tasks and gets every preference right on 30 (in-context demos: 7/36; zero-shot: 0/36).
2. **It is personal (controls).** The same recipe trained on other users' demos, or pooled over all
   users, completes tasks equally often but loses the preferences (0/18 and 1/36 with all prefs).
3. **Skill files are no better than raw demos (Exp 2).** Skill files written by Qwen-7B or Qwen-32B,
   with or without screenshots, full or habits-only, reach 7–10/36 with all prefs, about the same as
   demos in context. Adding a skill file to the LoRA hurts it (16 vs 30/36): the adapter was trained
   without that text in its prompt.
4. **Long trajectories widen the gap (Exp 3).** On 30–60-step tasks chaining 3–5 skills, the LoRA
   trained on 5 long demos completes 68% of sub-goals across 3 templates (Alice) and, on
   long_followup, 89% of sub-goals with 100% of preferences for all three users (6/9 full tasks).
   No in-context arm (demos or skill files) finishes a long task with all preferences. A LoRA trained
   only on short tasks transfers when the long task repeats those skills (70% sub-goals on
   long_followup) but not on mixed chains (7–20%).

**Caveats.** Scripted demos repeat the same procedure every time, which favours a LoRA; human demos
will vary more. One seed, 3 test tasks per cell, 3 personas. Skill-file writers were local Qwen
models, not a frontier model (no API credits). C5 covers 2 of 4 skills and C6 used 1 epoch.
Experiment 3 for Bob and Carol covers long_followup only.

**Not done.** LoRA recipe sweep, k ∈ {1,3,5} demos, 2nd seed, human demos, frontier-model skill writer.
