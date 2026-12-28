# Qwen4-35B-A3B: the MTP weight update, and why we are not porting layer looping

Status: **MTP update in use; layer looping not adopted, revisit on the triggers in section 4.** Written 2026-12-28. No kernel, plugin or
container was changed for this note. Labels: **Verified** (we checked it), **Reported** (someone else's number, source linked),
**Estimated** (our inference).

"Looping" here means re-running a block of middle layers for each token (a looped transformer), not a model stuck repeating itself.

## 1. MTP weights (2026-12-07 update): nothing left to do

- Qwen replaced the MTP module on 2026-12-07 and left the main weights unchanged ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
- **Verified:** ForgeHost serves `qwen4-35b-a3b-w4nl64-mtp1208.rad`, converted 2026-12-09, with `num-speculative-tokens: 3`.
- **Verified:** the three updated source shards (00031, 00032, 00033 of 33) have the same SHA-256 as Hugging Face listed on 2026-12-28.
- Not measured here: the speed gain over the previous MTP weights.

## 2. Layer looping: the decision

**Do not port a looped adapter into the Qwen4 plugin.** On this model nobody has shown that the loop beats the same fine-tuning without a
loop. Accuracy ties stock, and the extra passes cost close to half the throughput.

The strongest candidate is Jason Titus's
[Looped-Qwen4-35B-A3B v2.2](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B). It re-runs layers 12-27 two or three times. It is not a
LoRA (`lora_rank` 0): it adds 12.8M bridge parameters, trained for 180 steps with Qwen4 frozen.

## 3. Evidence

**Untrained looping breaks the model (Reported).** Tool calling fell from 112/120 to 0/120
([audit](https://github.com/jasontitus/loopedqwen/issues/7)).

**v1's +18-point coding claim was withdrawn by its author** after three independent reruns (all Reported):

| Rerun | Stock | Looped, 3 passes |
|---|---|---|
| [Runguo Li](https://github.com/jasontitus/loopedqwen/issues/7), 1,066 paired trials | 73.08% | 73.17% |
| [Chenjie Luo](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/discussions/8), 454 LiveCodeBench problems | 70.87% | 71.67% (95% CI of the gain: -0.2 to +1.8) |
| [Bojie Li](https://github.com/bojieli/looped-qwen-controlled), 60 LiveCodeBench problems, 3 runs | 61.1% | 60.0% |

**The best control (Reported).** Bojie Li trained looped models beside no-loop twins with the same data, steps and seeds. On Qwen3.5 and
Qwen3.6 the loop shortened thinking, and on Qwen3.6 closing the gate at test time removed the effect; accuracy did not improve. On Qwen4, three looped designs over
two seeds did no better than the twins.

**v2.2:**

- **Accuracy (Reported):** 82.57% against 81.98% stock (p = 0.795). A
  [contributor's later run](https://github.com/jasontitus/loopedqwen/blob/main/docs/FAST_SLOW_THINKING_QWEN4.md) got 81.37% against 82.04%, in
  3,604 s against 1,848 s.
- **The loop carries a small signal.** Verified in the weights: the base state gate has tanh RMS 0.050 and maximum 0.232. Reported in the
  checkpoint's log: no NLL gain with the state removed, and none from a third pass over two (0.28836 against 0.28818).
- **Token savings (Verified: recomputed from the published rows, 3 passes against stock):**

| Suite | Mean thinking tokens, stock -> looped | Median change per problem | Share of the saving from the top 5 problems |
|---|---|---|---|
| Planner (80, the author's own suite) | 2,704 -> 1,381 | -506 | 42% |
| HumanEvalFix (164) | 549 -> 298 | -7 | 87% |
| LiveCodeBench v6 (60) | 10,711 -> 10,747 | 0 | no saving |

- **Stock at low effort is a cheaper route for bug fixing:** 122 thinking tokens at 98.8%, against 298 at 98.8% looped. It is worse on the
  planner (91.25% against 97.5%).
- **Missing:** we found no fine-tune-only (no-loop) control for v2.2.

**Safety of the adapter files:**

- v2.2 is safetensors, and its SHA-256 matches the published metadata (Verified). The vLLM plugin is separate code; we only keyword-searched it.
- A behavioural backdoor cannot be ruled out by inspection. A rank-16 LoRA has been backdoored with
  [25 poisoned examples](https://arxiv.org/html/2605.30189). This matters more for a model that calls tools.
- A keyword scan of the published training file found nothing suspicious. The file has 2,481 rows and a project document counts 2,765, so it
  may be incomplete.
- `SargeDev/Qwen4-35B-A3B-Looped-2X-adapter` and `sakasurya/qwen4-35b-looped` also ship `.pt` files, which can run code when loaded, and
  their cards have no benchmarks. Do not load them.

## 4. When to revisit

Reopen this if **any** of these appears:

1. An independent result where a looped Qwen4-35B-A3B beats a **no-loop twin with the same fine-tuning**, over several seeds.
2. An official looped Qwen release, trained with the loop from the start.
3. A looped adapter with that same control for another model we serve.

Check first: [loopedqwen issues](https://github.com/jasontitus/loopedqwen/issues),
[looped-qwen-controlled](https://github.com/bojieli/looped-qwen-controlled), and the
[v2.2 discussions](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/discussions).

## 5. If it is reopened: outline of a port

Not started, and needs approval first.

1. Add the pass loop to `arch/qwen4exp_fp8`, with separate KV and recurrent state per pass, and the pass count in the prefix-cache key.
   Upstream's `arch/inkling2` runs a layer loop and is the nearest reference.
2. Convert the bridge weights into a **new** `.rad`; use only safetensors and none of the adapter author's code.
3. Gate: one pass must match stock output exactly. Stop if it does not.
4. Compare 1, 2 and 3 passes with MTP off, **including stock at low effort**, on our own evals: quality, thinking tokens, prefill, decode, memory.
5. Turn MTP on and measure again.
6. Test for unexpected tool calls before giving it tools, then add it as a separate Forge config so rollback is a config switch.

Known unknown: v2.2 was evaluated on FP8 weights, not on our 4-bit experts (`w4nl64`).
