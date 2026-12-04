# Model benchmarks, second run (M63)

Issue #128. M51's sweep of PyTorch's model suites, run again on the same
L40S with the same lists, runners, pins and scripts, on main bfb8e9f instead of
269e49d. Since the first run, the blockers it found have been fixed (#131,
#132, #133, #142, #143). 16-bit inference has also been fixed (#134: M60, M61,
M62). The tables are in
[benchmarks/models/results.md](../../benchmarks/models/results.md); this note
compares the two runs.

## Every model runs

Every model that runs on CUDA now runs fully on vk with the CPU fallback off,
in every mode and precision: 78 models at float32, 75 at bfloat16, 20 under
autocast and 20 in training. At 269e49d, some models did not:

| models | 269e49d | now |
|---|---|---|
| BlenderbotForCausalLM, vit_base_patch14_dinov2 (inference); inception_v3, vit_base_patch16_siglip_256 (training) | device memory allocation failed | run (#133) |
| ghostnet_100, mobilenetv3_large_100 | `mm.out` refused (more than 65,535 workgroups along N) | run (#131) |
| vision_maskrcnn | `torchvision::nms`, `roi_align` on the CPU | runs (#143, M57) |
| pytorch_unet | accuracy failure (im2col columns past 4 GiB) | passes (#142) |

Accuracy passes for every model compared, except maml at bfloat16. That
failure is the runner's 1e-4 tolerance applied to two different bfloat16
roundings: vk's error against float64 is 0.33 and CUDA's 0.35.

## Speed

vk's time over CUDA's, as geometric means, over the models that ran fully on
vk in both runs. CUDA's own times changed by less than 1%.

| | models | 269e49d | bfb8e9f | vk time, new / old |
|---|--:|--:|--:|--:|
| inference, float32 | 70 | 3.62 | 3.19 | 0.89 |
| inference, bfloat16 | 70 | 6.73 | 3.13 | 0.47 |
| inference, AMP (float16 autocast) | 20 | 6.17 | 2.75 | 0.45 |
| training, float32 | 18 | 3.30 | 2.96 | 0.90 |

Over all the models of this run, the geometric means are 3.11 (float32, 75
models), 3.07 (bfloat16, 75), 2.75 (AMP, 20) and 2.95 (training, 20).

- **16 bits.** At 269e49d, vk's bfloat16 inference took 1.15 times its
  float32 time (geometric mean), and AMP 1.22 times. CUDA's take 0.61 and
  0.68 times. Now vk's bfloat16 takes 0.60 times its float32 time and AMP
  0.64 times, about CUDA's ratios. The largest gains are on the models whose
  time went to element-wise ops, norms and convolutions:
  - GPT2ForSequenceClassification, 123 to 19 ms;
  - OPTForCausalLM, 199 to 31 ms;
  - mobilenet_v2, 39 to 6.5 ms;
  - convnextv2_nano, 1180 to 360 ms.
- **float32.** The gains are in the transformers, from attention that no
  longer materialises the attention matrix (#132):
  - OPTForCausalLM, 167 to 59 ms;
  - GPT2ForSequenceClassification, 92 to 38 ms;
  - BartForCausalLM, 146 to 73 ms;
  - the ViTs, 0.58–0.65 of their earlier times.

  The convolutional models' float32 times are within 10% of the first run's.
- **Slowest relative to CUDA.** dlrm takes 475 ms on vk against 0.7 ms (bfloat16)
  and 1.0 ms (float32) on CUDA. It did the same at 269e49d and has not been
  investigated. After it come pytorch_stargan (11.4 at float32), tts_angular
  (10.8 at bfloat16) and the small convolutional models at batch 8–256
  (dcgan, Background_Matting, squeezenet1_1, resnet18: 4–7).
- **LLM generation** (left out of the geometric means): whisper-tiny takes
  25.6 ms against 30.6 before (CUDA 15.3). Qwen3-0.6B and Qwen3.5-0.8B are
  slower: 56 and 44 s against 48 and 42 s. CUDA's Qwen3.5-0.8B call takes 36 s.
  CUDA's Qwen3-0.6B call ends after 44 ms at an early end-of-sequence token, so
  it gives no comparison. A generation's length depends on its outputs, and the
  sweep does not record the number of tokens generated. These times are
  therefore not per token, and the slowdown has not been looked into.

## Running it

The run took about 3.5 hours:
- the CPU references, 24 minutes on a CPU node;
- the GPU sweep, 3 hours 5 minutes on the L40S node;
- demucs at bfloat16, left out of the sweep's script, run alone afterwards.

The commands are M51's (`sweep.py --phase reference`, then `--phase gpu`
with `--perf-with-fallback`, deleting each reference after its last use).
