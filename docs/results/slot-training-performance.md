# Speed of the slot training: measurements

One campaign of 25 minutes on an RTX PRO 6000 Blackwell under WSL2, from the trained `encoder-adapter` module of step 2,000. Values: [`gpu-campaign.json`](../../results/slot-training-performance/gpu-campaign.json). Method and gate: [`slot-training-performance.md`](../experiments/slot-training-performance.md). Code path and options: [`slot-training-performance.md`](../architecture/slot-training-performance.md).

## Result

- **The fastest form that passed the gate needs 0.195 s per step. The reference needs 1.556 s: 8.0 times faster**, with a third of the energy.
- **The reference is limited by the CPU.** The GPU computes for about 0.30 s of a step. The rest is the time that PyTorch and the driver need to issue 81,000 kernels.
- **After the change the GPU is the main limit.** Its kernels fill about 80% of a step. The assignment on the CPU takes about 6%.
- **Batching gives most of the gain** (5.4 times), layer-wise compilation the next part (1.4 times). Attention backends, fused AdamW, CUDA Graphs and autotuning gave no difference that this campaign can resolve.
- **The full combination was not measured.** See "Combination" below.

The reference stays the scientific reference. No result of a training with the faster path exists.

## Speed, memory and energy

Mean of two passes over the same 15 batches, without a profiler. Seeds per second count 8 categories with 32 seeds.

| Form | s per step | Gain | Seeds per s | Mean / peak W | J per step | Reserved GB | Gate |
|---|---|---|---|---|---|---|---|
| Reference | 1.556 | 1.0 | 165 | 161 / 167 | 251 | 17.1 | |
| 1 category per pass | 1.876 | 0.8 | 136 | 152 / 156 | 300 | 16.9 | pass |
| 2 categories | 0.991 | 1.6 | 258 | 173 / 181 | 176 | 19.4 | pass |
| 4 categories | 0.487 | 3.2 | 526 | 228 / 242 | 112 | 25.3 | pass |
| 8 categories, variable shape | 0.278 | 5.6 | 922 | 346 / 368 | 90 | 39.5 | **fail** |
| 8, fused AdamW | 0.268 | 5.8 | 955 | 344 / 369 | 96 | 39.3 | **fail** |
| 8, fusion recomputed | 0.293 | 5.3 | 873 | 361 / 385 | 104 | 39.6 | **fail** |
| 8, bfloat16 adapter (changes precision) | 0.273 | 5.7 | 936 | 338 / 355 | 91 | 36.9 | **fail** |
| 8, fixed shape | 0.286 | 5.4 | 894 | 389 / 400 | 112 | 35.8 | pass |
| 8, fixed, cuDNN attention | 0.284 | 5.5 | 901 | 377 / 391 | 108 | 34.7 | pass |
| 8, fixed, memory-efficient attention | 0.292 | 5.3 | 877 | 381 / 393 | 114 | 36.5 | pass |
| 8, fixed, plain attention | 0.339 | 4.6 | 755 | 417 / 423 | 137 | 42.6 | pass |
| 8, fixed, FlashAttention | not supported | | | | | | |
| 8, fixed, layers compiled | 0.199 | 7.8 | 1,286 | 420 / 424 | 85 | 32.5 | pass |
| **8, fixed, compiled, CUDA Graphs** | **0.195** | **8.0** | **1,314** | 420 / 423 | 81 | 32.3 | pass |
| **8, fixed, compiled, graphs, autotuned** | **0.195** | **8.0** | **1,316** | 420 / 423 | 82 | 31.4 | pass |
| 8, fixed, whole pass compiled | 0.198 | 7.9 | 1,295 | 420 / 424 | 84 | 32.4 | **fail** |

- The sensor gives about two values per second, so shorter power peaks are missed.
- Use reserved memory for planning. PyTorch reports only 13.9 GB as allocated for the two forms with CUDA Graphs, because it does not count the memory of the graphs there.

**Uncertainty.** Two configurations ran twice by chance. 8 categories: 0.278 and 0.284 s. 4 categories: 0.487 and 0.551 s, a difference of 13%. The reference gave 1.55 to 1.57 s here and 1.557 s in the full training, but its stages added up to about 2.0 s in a later part of the campaign. Forms that the CPU limits therefore vary most. Differences below about 5% between the forms with 8 categories are not established.

## What limits the reference

One step in the profiler. The profiler slows the CPU, so its window is longer than a real step.

| | Reference | 8, fixed | Compiled | Compiled, graphs |
|---|---|---|---|---|
| Operations recorded by PyTorch, nested ones included | 421,963 | 57,482 | 12,899 | 9,003 |
| Kernels run on the GPU | 81,219 | 9,730 | 4,081 | 4,095 |
| Single launches by the CPU | 81,219 | 9,730 | 4,081 | 176, and 72 graph launches |
| Kernel time | 0.298 s | 0.192 s | 0.161 s | 0.156 s |
| Kernels shorter than 10 µs | 95% | 76% | 58% | 59% |
| GPU idle in the window | 87% | 42% | 24% | 19% |
| CPU time in PyTorch operations | 1.96 s | 0.27 s | 0.19 s | 0.17 s |
| of it in launch calls | 0.53 s | 0.07 s | 0.04 s | 0.002 s |
| CPU waits for the GPU | 0.001 s | 0.022 s | 0.057 s | 0.121 s |
| Window | 2.40 s | 0.33 s | 0.21 s | 0.19 s |

| Possible limit of the reference | Verdict | Evidence |
|---|---|---|
| CPU | **Yes** | The CPU almost never waits for the GPU. Every uncompiled form needs 24 to 30 µs of CPU time per kernel, whatever the kernel size |
| Launches | Part of the CPU limit | Launch calls are about 27% of the CPU time in PyTorch operations. Preparing the operations takes the larger part |
| Arithmetic | No | Four times as many seeds give the same time: forward 0.78 and 0.75 s, backward 1.23 and 1.23 s. While kernels run, they reach about 56 of the 421 TFLOP/s that one large bfloat16 product reaches here |
| Memory bandwidth | No | The same seed test, and the GPU is idle for most of the step |

The earlier hypothesis was that kernel launches limit the speed. It is right in direction, but too narrow: the cost per operation inside PyTorch is larger than the launch itself. The share of WSL2 is not known, because no run on native Linux exists.

One category per pass is slower than the reference although it runs slightly fewer kernels. Dropping the recomputation and the unused last layer therefore brings nothing alone. The gain comes from larger passes.

## Remaining limit of the fastest form

A step has 0.195 s. The kernels take about 0.156 s.

| Part | Time | Remark |
|---|---|---|
| bfloat16 matrix products | at least 0.065 s | Seven groups among the twelve longest |
| Attention of the encoder | 0.029 s | Forward and backward |
| Assignment | 0.012 s | On the CPU, while the GPU waits. SciPy is not installed on the test machine, so all forms used the Python solver |
| float32 adapter products | at least 0.010 s | They run as `sgemm` kernels without tensor cores, because TF32 is off |
| Many small kernels | rest | 59% of the kernels are shorter than 10 µs |

The kernels reach about 150 of 421 TFLOP/s. That estimate uses the operation count of the uncompiled fixed shape. The gap can come from small matrices, memory traffic or both. The profile cannot separate them, so a memory bandwidth limit is **neither shown nor excluded**.

With all CPU time removed, a step would still need about 0.156 s. At most a further factor of 1.25 is left without changes to the kernels.

**Larger passes.** With the fixed shape, 64 seeds take 1.7 times as long as 32. With 128 seeds the time jumps by a factor of 7 against 64. A likely cause is that the memory does not fit on the GPU and WSL2 moves it to system memory, but this was not measured. 64 seeds would also change the experiment.

## Attention backends

| Form | Kernels that ran |
|---|---|
| Free choice of PyTorch | Encoder: memory-efficient attention, 35 of 35 layers. Fusion without a mask: FlashAttention, 2 calls |
| cuDNN requested | cuDNN for all 37 calls, forward and backward |
| Memory-efficient requested | Memory-efficient for all 37 calls |
| Plain requested | Matrix products and softmax for all 37 calls |
| FlashAttention requested | **Refused** |

- **FlashAttention is an unsupported configuration and not a defect.** PyTorch gives the reason: "Flash Attention does not support non-null attn_mask." The rows have different prompt lengths and need the mask.
- **PyTorch does not announce its choice.** The reference never uses FlashAttention in the encoder for this batch, although it is enabled. No requested backend was replaced by another one.
- cuDNN needs less kernel time for attention: 0.018 s against at least 0.027 s. It does not show in the step time of the uncompiled form, which the CPU still limits in part. In the compiled form it could save about 0.01 s. **This is an estimate.**

## Preparation

Seconds of the first five batches above the steady time.

| Form | Preparation | Repaid against the uncompiled fixed shape after |
|---|---|---|
| Layers compiled | 10.9 s | About 125 steps |
| CUDA Graphs added | 6.9 s, with compiled layers probably reused in part from the form before. Recording took about 2 s of it | Together with compilation: about 145 steps, estimate |
| Whole pass compiled | 63 s | About 710 steps |
| Autotuned | 129 s | About 1,410 steps, and never against the form without autotuning |

There were no graph breaks. All forms need the prompt states once, 27 s for this arm.

## Does the result stay the same?

Errors against a float32 copy of the encoder, with fixed assignments, on three batches. The limit is 1.25 times the error of the reference.

| Form | Seed inputs | Adapter up | Adapter down | One update | Free assignments equal to float32 |
|---|---|---|---|---|---|
| Limit | 0.0413 | 0.0401 | 0.0387 | 0.0130 | 93.8% |
| Reference | 0.0331 | 0.0319 | 0.0310 | 0.0104 | 98.8% |
| 4 categories | 0.0256 | 0.0335 | 0.0314 | 0.0119 | 98.8% |
| 8, variable shape | **0.0577** | 0.0349 | **0.0387** | 0.0120 | 98.8% |
| 8, fixed shape | 0.0395 | 0.0377 | 0.0292 | 0.0125 | 97.9% |
| 8, fixed, cuDNN | 0.0266 | 0.0351 | 0.0242 | 0.0129 | 98.8% |
| Compiled, with or without graphs | 0.0383 | 0.0293 | 0.0227 | 0.0107 | 97.9% |
| Whole pass compiled | **0.0424** | 0.0279 | 0.0225 | 0.0108 | 97.9% |
| Autotuned | 0.0279 | 0.0341 | 0.0262 | 0.0103 | 98.3% |

- **Assignments.** Almost all agree. The changed ones cost at most 0.00005 more in the float32 matrix, on average. These are near ties and not errors.
- **Gradients.** Every cosine is at least 0.999.
- **Training behaviour.** After 20 updates the parameter movement differs from that of the reference by 12 to 34%. The reference with reversed seed order differs by 33%. So the faster forms separate no more than rounding alone does. The mean loss is 0.164 to 0.168 for all, and 0.169 for the reversed reference. **Twenty updates do not show what happens over 2,000.**
- **CUDA Graphs** give the same errors, losses and movement as the compiled form without them in every recorded digit. No sign of overwritten memory.
- The frozen weights have the same hash before and after.

**The gate cannot rank these forms.** The variable and the fixed shape do the same mathematics and differ only in padding, but one fails and the other passes. Three batches are few, and the error of one form moves by more than the margin when the shape changes. The failures stay failures, because the rule was fixed in advance. They do not show that the variable shape is wrong. The passes near the limit are equally weak.

## Combination

The automatic combination looked only at forms with a variable shape for its basis. The form with 8 categories had failed there, so it fell back to 4 categories without compilation: 0.551 s, slower than the single best forms. That was an error in the selection and is corrected. **The intended combination, with a fixed shape, compiled layers, CUDA Graphs, cuDNN attention, fused AdamW and SciPy, is not measured.** The kernels set its limit near the 0.156 s above, less what cuDNN saves.

## Recommendations

1. **Use the fixed shape with 8 categories and compiled layers (`static`, `compile="default"`) if slot training continues.** 0.199 s per step. 2,000 steps would take about 7 min instead of 52, without checks and evaluations. This is a calculation from the measured step time.
2. **CUDA Graphs are optional.** They give 2% more, which is not established, and add a risk of overwritten memory that needs care in new code.
3. **Do not use autotuning or compilation of the whole pass.** They cost 1 to 2 min and give nothing.
4. **Keep the adapter in float32.** bfloat16 saved nothing that can be resolved.
5. **Do not work on FP8 arithmetic, FlashAttention or an assignment on the GPU for this training.**
6. **Repeat the first arm on the new path before a comparison depends on it.** This is the only test of the trained result.
7. **No second speed campaign now.** Cheap additions to a later run: cuDNN with compiled layers, and SciPy, which would save up to about 0.01 s per step each.

After this change, the 100 to 150 s for each evaluation are as long as a quarter to a third of the training. The evaluation is the next thing to batch.

### What carries over to other work on the encoder

| Carries over | Only for this training |
|---|---|
| Put many short sequences into one pass. The CPU cost follows the number of operations and not their size | Several categories per pass with a separate assignment for each |
| Pad to one shape, then compile the repeated layer once | No recomputation in the fusion |
| One transfer to the CPU per step | The Python or SciPy assignment |
| Check which attention kernel runs. A padding mask excludes FlashAttention | Reuse of the prompt states |
| Compare with float32, and with a second run that differs only in rounding | The values of this gate |
| Low power and a low reported utilization show a CPU limit | The seconds measured here |

Measurements that only read the encoder profit from the first rows as well: their short prompts have the same problem.

## Reproduce

Revision `72c52c9`, software versions and all settings are in the result file. Set `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` and `TMPDIR` to new folders, then:

```
python -m semantic_expansion.slots.benchmark campaign --out <new folder> --weights <turbo.safetensors> \
    --text-encoder <encoder.safetensors> --tokenizer <folder> --states <states.pt> --start <encoder-adapter.resume.pt>
```

`campaign.json` then holds every value, and one compressed trace per form shows each kernel by name. Later revisions select another combination.
