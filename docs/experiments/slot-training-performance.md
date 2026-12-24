# Measuring the speed of the slot training

**Status: proposed. It needs the approval of the project owner, and no part has run on a GPU.** Reasons and source audit: [`slot-training-performance.md`](../architecture/slot-training-performance.md).

## Question

Which form of the slot training is fastest on the reference GPU, and does it still give the gradients of the reference?

## Cost

| | |
|---|---|
| Time | Estimate: 12 to 20 min. No further variant starts after 30 min |
| Downloads, installs, images | None |
| Trained module | None is kept |
| Reads | The model files, tokenizer and `states.pt` of the slot experiment, optionally one of its trained modules |
| Writes | One new folder (`--out`) |
| Memory | Estimate: below 60 GB. The peak is recorded |

The estimate uses the measured 1.85 s for a reference step. Compilation time on this GPU is unknown and is the largest uncertainty.

**When it pays.** A form that is four times faster saves 15 min for every 20 min of present training time. The campaign is therefore repaid by about 27 min of further training. The other three arms (45 to 100 min) or one run of 8,000 steps (about 4 h) are above this. If no further slot training follows, the campaign is not worth its time.

## Run

```
python -m semantic_expansion.slots.benchmark environment --out <new folder>
python -m semantic_expansion.slots.benchmark campaign --out <new folder> --weights <turbo.safetensors> \
    --text-encoder <encoder.safetensors> --tokenizer <folder> --states <states.pt> --start <encoder-adapter.N.pt>
```

`--start` should name a trained module. In an untrained one the adapter is zero, so one of its two factors gets no gradient and cannot be compared. A second call continues after the last finished variant.

Every variant uses the same weights, batches and prompt caches. Each one gives: seconds per step over 20 steps without a profiler, the time of forward, assignment and backward (measured apart, with waits), peak memory, power, energy per step and the time of the first batch. Three variants also get one profiled step with kernel count, idle gaps, copies, waits and the attention kernels that ran. Tensor Core utilization is not measured, because the PyTorch profiler does not report it.

## What each part decides

| Measurement | Decision |
|---|---|
| Profile of the reference | Many short kernels with gaps: launches are the limit. Few long kernels: the hypothesis is wrong, and batching helps less |
| 1, 2, 4, 8 categories together | How far batching helps, and what it costs in memory |
| With and without recomputation | Whether recomputation can go |
| Python solver against SciPy | Whether the solver matters. If SciPy is not installed, both are equal, and an install would be a separate question |
| One fixed shape against variable shapes | Cost of padding, which compilation must win back |
| cuDNN and memory-efficient attention | Which backend to select |
| Compiled layers, CUDA Graphs, whole path, autotuning | Whether compilation is repaid within one training of 2,000 steps |
| bfloat16 adapter | Whether a precision change is worth a validation. It is not adopted from this campaign |

## Gate

Fixed before the first GPU measurement. A variant that fails is not used, however fast it is.

Rounding differs between batch sizes, so equality of bits is no useful rule. Every form is compared with **the reference on a float32 copy of the encoder**. The error of the unmodified bfloat16 reference sets the scale. A second reference with the seeds in reverse order shows how much rounding alone changes. The larger of the two errors counts.

| Value, on 3 real batches | Rule |
|---|---|
| Gradient of each parameter group, with fixed assignments | Relative error at most 1.25 times that of the reference |
| Direction of each gradient, with fixed assignments | Cosine at least 0.99, or not below the reference if that is lower |
| Loss and cost matrices, with fixed assignments | Error at most 3 times that of the reference |
| Assignments, solved freely | Agreement with float32 at most 5 points below that of the reference |
| Frozen weights | Equal hash before and after all variants |

Assignments are fixed for the gradients because one changed assignment changes a gradient by much more than rounding does. The gradient rule is the strictest one, because gradients decide the training.

**Reported and not a rule:** the losses of 20 updates next to those of both references. Small differences grow over updates, so a limit would be arbitrary.

## Before a faster path is used in an experiment

1. It passes the gate.
2. One arm uses one path from start to end. Results of different paths are not mixed within a comparison of arms.
3. The record names the path and its options.
4. A repeat of the first arm on the new path has hit rates near those of the reference run. This is the only test of the result itself, and it needs its own approval.
