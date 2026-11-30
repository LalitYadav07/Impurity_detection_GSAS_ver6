# D-direction normalization research prototype

These optional modules provide a testable comparison variant. They are not wired into the application, a released model, or a training job.

`hierarchical_pair_encoder_direction.network(..., d_direction=False)` preserves the original encoder's numerical path. Enabling the option keeps BEFORE/CURRENT on their original shared RMS and normalizes only the D spatial channel by `max(RMS_D, 1e-4 * shared_RMS)`. The three amplitude statistics retain the original pre-direction `log1p(RMS_channel / shared_RMS)` values. Invalid bins are removed before arithmetic; exact zero D stays zero. The relative floor continuously bounds amplification and is not a detectability or noise threshold.

`coarse_action_ranker_direction.network` preserves the original `concat` default. The new direction option requires an explicit `head_kind="bilinear"`. Both modes construct one encoder and preserve all 88 bilinear initial parameter values and RNG draws. Static scoring, catalogue coverage and the existing weak loss are unchanged. The new mode carries a distinct joint architecture and input identity. Its encoder state includes a version and full normalization-contract digest, checked on forward and load, including `strict=False`.

Cross-mode load protection applies to models produced by these optional factories. Historical raw encoder factories are unchanged and should not be treated as safe cross-mode loaders when callers explicitly disable strict loading.

The private encoder passed 39 synthetic tests on CPU with Torch 2.5.1/NumPy 2.3.0; the private joint factory passed 23. Canonical import adaptation retains the encoder normalization digest. CUDA is unqualified. The new normalization uses float64 intermediates, so it does not support MPS; the joint public forward remains CPU-only.

This research branch retains its existing F/A catalogue dependencies. They differ from the frozen real-data experiment: current F adds source-precision/metric/retained-catalogue support, and A adds retained-source validation. Passing synthetic tests does not transfer the old F/A real-data qualification. This canonical branch requires its own source/data/runtime admission before any real training or inference. No weights or experimental data are included.
