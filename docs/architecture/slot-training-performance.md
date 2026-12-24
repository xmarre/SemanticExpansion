# Speed of the slot training: source audit and faster path

**Status: the faster path repeats the reference on tiny models on a CPU. Its speed on a GPU is not measured.** The measurement plan is in [`slot-training-performance.md`](../experiments/slot-training-performance.md). The reference (`semantic_expansion/slots/train.py`, `modules.py`, `objective.py`) is unchanged.

## Main finding

The reference splits one optimizer step into very many small operations. One batch needs about 72,600 tensor operations, counted on a tiny model with the same layer structure ([`source-audit.json`](../../results/slot-training-performance/source-audit.json)). The first full training took 1.56 s per step on average, so each operation has about 21 µs. Each forward pass holds at most 32 seeds with 1 to 4 tokens.

**Hypothesis:** starting kernels limits the speed, and the arithmetic does not. Low board power, a low memory controller load and a high reported utilization at the same time fit this. The reported utilization only says that some kernel was active. A profile must confirm the hypothesis: many kernels of a few microseconds with gaps between them.

Eight categories in one pass need about 8,700 operations, 8.3 times fewer. This is a count and not a speedup. Larger kernels also take longer.

## Suspected bottlenecks

| Suspicion | In the source | Weight |
|---|---|---|
| Eight categories run one after the other, each with its own backward pass | Confirmed, `Trainer.accumulate` | **Main cause, if the hypothesis holds** |
| The cost matrix goes to the CPU, and the assignment goes back | Confirmed, once for each category | Eight waits per step. One is enough |
| Assignment in Python and NumPy | Confirmed | 0.6 to 1.8 ms per category on a cloud CPU, so about 1% of a step. It matters only after the other changes. SciPy needs about 0.02 ms and is also exact |
| `float(loss.detach())` waits for the GPU | Confirmed, once for each category | Small. The loss follows from the cost matrix that is already on the CPU |
| The fusion is recomputed in the backward pass | Confirmed, `fused_slots` | Only about 1% more operations. The arithmetic of the fusion runs twice, which matters more for large passes |
| Targets are sent again in each step | Confirmed. They are also stacked again from the word table | Small |
| `DynamicCache` is built for each pass | Confirmed. It copies the prompt keys twice for every layer | Two operations per layer and tensor |
| The adapter multiplies in float32 | Confirmed: 245 projections, two products each. TF32 is off by default | About three quarters of all matrix products by number, but small ones |
| FP8 weights are expanded to bfloat16 | Confirmed, `expand_scaled_fp8` | No FP8 arithmetic takes place |
| No `torch.compile`, no CUDA Graphs | Confirmed | Next step after batching |

Found in addition:

- **The last encoder layer and the final norm are computed and discarded.** The last tap is the input of layer 36. The backward pass skips that layer already.
- **Slots with two or more tokens use an explicit mask.** `transformers` then repeats the key and value heads four times, and PyTorch cannot use its FlashAttention kernel. Slots with one token use no mask.
- **Already efficient:** AdamW and gradient clipping use the grouped (`foreach`) form by default on CUDA. The clock waits for the GPU only every 10 steps.

## The faster path

`semantic_expansion/slots/fast.py`, class `FastTrainer`. It inherits the training loop, checkpoints and evaluation, and replaces only the computation of one batch.

| Must stay equal | How |
|---|---|
| Categories, wordings, token counts, seeds | Drawn first, with the same calls on the same generator. The generator ends in the same state |
| Prompt conditioning | The caches come from the same call. They are padded on the left and masked, and each row keeps its own positions |
| Different token counts | Shorter rows are padded on the right. The encoder is causal, so a padded token cannot reach a token that the loss reads |
| Assignment within a category | Solved for each category alone, exactly |
| Loss and update | Same weights, one update for eight categories |

**Evidence.** In float64, costs, losses, gradients, a run of several updates and a resumed run agree with the reference, and all assignments are equal. Tolerances: 1e-9 for costs and losses, 1e-6 relative for gradients. In float32 the tiny random models amplify rounding, so that test cannot tell an error from rounding. A compiled run uses one graph for all 35 layers and one for the fusion. New prompts, seeds and weights reach it.

**Not shown:** equal results in bfloat16 on the GPU, speed and memory. Rounding differs between batch sizes, so long runs will separate, as two runs of the reference with another seed order would.

## Options, ranked

| Rank | Change | Numerical risk | Effort | State |
|---|---|---|---|---|
| 1 | Several categories in one pass | Rounding only | Done | `together` |
| 2 | No recomputation, no discarded layer, one transfer, compiled solver | Rounding only | Done | Default |
| 3 | `torch.compile`, one graph shared by all layers | Rounding only | Done | `compile` |
| 4 | CUDA Graphs through `reduce-overhead` | Rounding only. Risk of stale memory, tested only on a CPU without graphs | Done | `compile` |
| 5 | Attention backend (cuDNN or memory-efficient) | Rounding only | Done | `attention` |
| 6 | Fused AdamW | Rounding only | Done | `fused_optimizer` |
| 7 | Adapter in bfloat16 with float32 parameters | **Changes precision** | Done | `adapter_dtype` |
| 8 | One product for Q, K and V, and one for gate and up | Rounding only | Medium | Only if kernels still limit the speed after rank 3 |

Not pursued:

- **FP8 arithmetic with Transformer Engine.** It needs a new package. Its [support matrix](https://nvidia.github.io/TransformerEngine/support_matrix.html) lists no MXFP8 for compute capability 12.0, the class of this GPU. It would also change the frozen encoder, and with it the measured states and the margin limit.
- **Exact assignment on the GPU.** With one transfer per step and a compiled solver, about 0.2 ms per step remain on the CPU.
- **A FlashAttention package.** It is not installed, and these rows need padding masks.

## Known limits of the backends

- CUDA Graph Trees record again for every new input shape and may overwrite earlier outputs ([documentation](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)). The path therefore pads to one shape and marks the start of every pass.
- cuDNN supports the backward pass of attention on this GPU class in bfloat16 with this head size ([documentation](https://docs.nvidia.com/deeplearning/cudnn/latest/operations/Attention.html)).
- An unanswered [report](https://discuss.pytorch.org/t/sdpa-rtx5080-is-different-from-cpu-calculation-result-in-backward-with-long-seq/220872) describes wrong attention gradients on another GPU of the same generation with an older PyTorch version. This is one reason to compare each backend with float32 gradients before use.
- WSL2 can add cost to kernel launches and waits ([NVIDIA](https://developer.nvidia.com/blog/leveling-up-cuda-performance-on-wsl2-with-new-enhancements)). The size of this effect here is unknown.
