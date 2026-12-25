# Measuring the speed of the slot training

**Status: done on 2026-12-24, one campaign of 25 min.** Results: [`slot-training-performance.md`](../results/slot-training-performance.md). The text below is the plan as it stood before the run, except the note on the combination. No variant starts after 30 minutes. Reasons and source audit: [`slot-training-performance.md`](../architecture/slot-training-performance.md).

## Question

Which form of the slot training is fastest on the reference GPU, and does it still give the gradients of the reference?

## Cost

| | |
|---|---|
| Time | Estimate: 20 to 30 min. No further variant starts after 30 min |
| Downloads, installs, images | None |
| Trained module | None is kept |
| Reads | The model files, tokenizer and `states.pt` of the slot experiment, the saved training state of step 2,000 |
| Writes | One new folder (`--out`) |
| Memory | Estimate: below 60 GB. The peak is recorded |

The estimate uses the measured 1.56 s for a reference step (2,000 steps in 3,114 s). Compilation time on this GPU is unknown and is the largest uncertainty.

**When it pays.** A form that is four times faster saves 15 min for every 20 min of present training time. The campaign is therefore repaid by about 27 min of further training. One more encoder arm (about 1 h) or one run of 8,000 steps (about 3.5 h) is above this. If no further slot training follows, the campaign is not worth its time.

**Limit of the gain.** The first arm took about 60 min in total: 52 min of training, 8 min of checks and evaluations, and the loading. A training that is four times faster makes this about 21 min. Then the evaluations are more than a third of the time, and batching them is the next step.

## Run

```
python -m semantic_expansion.slots.benchmark environment --out <new folder>
python -m semantic_expansion.slots.benchmark campaign --out <new folder> --weights <turbo.safetensors> \
    --text-encoder <encoder.safetensors> --tokenizer <folder> --states <states.pt> --start <encoder-adapter.resume.pt>
```

`--start` names the saved state of a trained module with its optimizer averages. In an untrained module the adapter is zero, and one of its two factors gets no gradient. A second call continues after the last finished variant.

Set `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` and `TMPDIR` to new folders. Otherwise compilers write to the home folder, and an earlier compilation can hide the preparation time.

**Order.** The variants with the most information run first, and autotuning runs last. Three minutes stay free for the combination: all changes that passed the gate and save at least 3% against their own basis. (Changed after the run: the fixed shape can now be the basis when the variable shape fails. In the campaign it could not, so the combination used 4 categories.) The same combination runs once more with the bfloat16 adapter. The time limit cuts the end of the list, and the result names what was skipped.

### Values for each variant

| Kind | Values |
|---|---|
| Speed | Seconds per step in two passes over the same 15 batches, without a profiler. Forward, assignment and backward apart, with waits at each border |
| Preparation | Seconds of the first five batches above the steady value: compilation and CUDA Graph recording. Number of graphs and graph breaks |
| Power | Mean and peak board power over at least 12 s, energy per step. The sensor is read about twice per second, so short peaks are missed |
| Memory | Peak allocated and reserved |
| Profile of one step | Dispatched operations, kernel launches, kernel time, idle GPU time, waits, copies, and the names of the kernels. The attention operator shows which backend ran |
| Failure | The text, the warnings of PyTorch with the reasons, and whether PyTorch refused the configuration or something else failed |

### What limits the speed

| Kind of limit | Evidence |
|---|---|
| CPU or launches | The GPU is idle for much of the profile. **Without the profiler:** forward and backward take almost the same time with 2 and 4 times as many seeds, because the number of kernels is equal |
| CPU against launches | Time inside driver launch calls against time in PyTorch outside them. A loop of 20,000 tiny kernels gives the lowest cost of one launch on this machine |
| Arithmetic | The GPU is busy, time grows with the seeds, and the arithmetic rate is near that of one large bfloat16 product on the same machine |
| Memory bandwidth | The GPU is busy, time grows with the seeds, but the arithmetic rate is far below that value. The profile alone cannot prove this case |

The profiler slows the CPU. Its times therefore compare parts of one step, and are never quoted as speed.

## What each part decides

| Measurement | Decision |
|---|---|
| Profile of the reference | Many short kernels with gaps: launches are the limit. Few long kernels: the hypothesis is wrong, and batching helps less |
| 1, 2, 4, 8 categories together | How far batching helps, and what it costs in memory |
| With and without recomputation | Whether recomputation can go |
| Python solver against SciPy | Whether the solver matters. If SciPy is not installed, both are equal, and an install would be a separate question |
| One fixed shape against variable shapes | Cost of padding, which compilation must win back |
| cuDNN, memory-efficient, FlashAttention and plain attention | Which backend to select, and which one PyTorch selects itself |
| Compiled layers, CUDA Graphs, whole path, autotuning | Whether compilation is repaid within one training of 2,000 steps |
| bfloat16 adapter | Whether a precision change is worth a validation. It is not adopted from this campaign |

## Gate

Fixed before the first GPU measurement. A variant that fails is not used, however fast it is.

Rounding differs between batch sizes, so equality of bits is no useful rule. Every form is compared with **the reference on a float32 copy of the encoder**. The error of the unmodified bfloat16 reference sets the scale. A second reference with the seeds in reverse order shows how much rounding alone changes. The larger of the two errors counts.

| Value, on 3 real batches | Rule |
|---|---|
| Gradient of each parameter group and one parameter update, with fixed assignments | Relative error at most 1.25 times that of the reference |
| Direction of the same values | Cosine at least 0.99, or not below the reference if that is lower |
| Loss and cost matrices, with fixed assignments | Error at most 3 times that of the reference |
| Assignments, solved freely | Agreement with float32 at most 5 points below that of the reference |
| Frozen weights | Equal hash before and after all variants |

Assignments are fixed for the gradients because one changed assignment changes a gradient by much more than rounding does. The gradient rule is the strictest one, because gradients decide the training.

**Reported and not a rule:** the losses and the total movement of the parameters over 20 updates, next to those of the reference with reversed seeds. Also the extra cost of each found assignment in the float32 cost matrix, which tells a tie from an error. Small differences grow over updates, so a limit would be arbitrary.

## Before a faster path is used in an experiment

1. It passes the gate.
2. One arm uses one path from start to end. Results of different paths are not mixed within a comparison of arms.
3. The record names the path and its options.
4. A repeat of the first arm on the new path has hit rates near those of the reference run. This is the only test of the result itself, and it needs its own approval.
