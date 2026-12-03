# Executed checks and measured results

## Interactive speed

The released 256×256 desktop graph ran through ONNX Runtime 1.23.2, CPU provider, four inference threads, on an AMD EPYC 9V74 Linux host. Each call generated one fresh image from a different seed. Loading the model from disk took **0.73 s**. The first image took **0.74 s**. Ten further images had a median latency of **0.34 s** and a range of **0.32–0.69 s**. The timer includes latent sampling, inference and conversion to a grayscale image. Saving a PNG, UI handling and package installation were outside that timer. The Windows launcher's three pinned packages have verified Windows x64/Python 3.13 wheels. The Windows GUI, Intel laptop latency, Colab GPU and CUDA training were not measured in this environment.

The class-specific diffusion runs used 512×512, guidance 4, DPM-Solver++ order 2 and a six-thread CPU with native bfloat16 support. We recorded small usability checks rather than a hardware ranking. Other host work and cache state can affect timings. Times exclude disk encoding and the initial multi-gigabyte downloads.

| Requested class | Seed | Fast, 12 steps | Balanced, 20 steps | Reference, 50 steps |
|---|---:|---:|---:|---:|
| NORMAL | 42 | 46.32 s | 68.76 s | 147.07 s |
| NORMAL | 43 | 45.68 s | — | — |
| PNEUMONIA | 42 | 35.81 s | 65.23 s | — |

The cached NORMAL pipeline loaded in 2.88 s and PNEUMONIA in 3.61 s. The notebook defaults to fast and reports its actual device timings. The first normal seed showed marker-like characters and unusually regular ribs at both 12 and 50 steps. The pneumonia-conditioned example contains broad smooth regions. More steps did not remove the marker. The samples are saved under examples/ with embedded provenance. An independent clinical reader has not adjudicated their anatomy or labels.

## Real-image pilot for the desktop model

We ran the released model for **64 consecutive seeds (601–664)** on the public pediatric cohort used by the upstream model. Its authors state that training used the published training split. The reference was the upstream image-level test split. Exact pixel filtering left 618 distinct eligible test files from 624. We used two random disjoint 64-file groups. They contained 22 and 25 NORMAL labels respectively. The generator is unconditional. Patient disjointness and equivalence of class or projection mixtures remain unverified. The protocol used a specified published checkpoint and a fixed set of seeds. Real/real estimates the finite-sample variation of this particular reference.

| Measure, 64 images per arm | Real A vs. real B | Real A vs. generated |
|---|---:|---:|
| Inception FID (torch-fidelity, 2048 features) | 77.71 | 99.13 |
| Inception KID (raw unbiased polynomial MMD) | −0.00032 | 0.02069 |
| Chest DenseNet feature Fréchet distance (1024 features) | 1.465 | 2.319 |
| Chest DenseNet polynomial MMD | 0.000019 | 0.000689 |

Both feature spaces showed a larger distance to the generated group with this sampling scheme. The cohort size gives unstable FID estimates. The negative real/real KID can occur with the unbiased estimator. These observations do not establish population equivalence, diagnose an individual sample, or support a numerical comparison with the legacy FID implementation.

We checked all 64 generated images against 5,216 training images. None exactly matched training pixels, and none repeated another generated image. One exceeded the 99th percentile of eligible real-test-to-training nearest-neighbor similarity on 32×32 thumbnails. The flagged pair shares a similar chest silhouette, with visibly different internal shading and textures at full resolution. Its seed, neighbor member and similarity are in results/desktop_pilot/metrics.json. This small check cannot exclude memorization, especially under transformations. The hash-selected reference membership and output hashes are in selection.json.

Data source, original authors, model authors and terms are recorded in models/desktop/NOTICE.md. To reproduce this experiment, run evaluation.desktop_pilot as described in README.md.

## Implementation and migration

- Verified all 49 supplied historical files against the extraction manifest. Preserved V1/V2, the original V3 trainers, API, frontend, result tables, notebooks and configuration.
- Executed one epoch of each original CVAE, cGAN and denoiser trainer on a 128 px analytic fixture. Generated 12 paired CVAE raw/restored outputs per branch and 12 cGAN samples. Confirmed every paired raw hash and seed, and ran the corrected Inception evaluator on both branches.
- Loaded original-format checkpoints in a simulated original full ZIP and produced both preview folders. Verified that unknown historical training membership blocks a matched-cohort evaluation.
- Ran five integrity tests, including the noncommuting FID covariance regression, patient/study conflict checks, grayscale geometry, DICOM processing and selective ZIP extraction.
- Reran the complete flow smoke workflow on artificial patterns, with real pretrained Inception and TorchXRayVision feature extractors, privacy checks, and three downstream classifier arms. Earlier CPU restart testing found every EMA and model tensor identical between interrupted/resumed and uninterrupted three-update runs with fixed thread settings. Also exercised the 96 px CPU profile and a 256 px CPU forward/backward pass.
- Rebuilt a fixed batch-one ONNX graph from the upstream EMA weights with both upstream artifact hashes verified. For seed 42, the delivered graph and original fused PyTorch network differed by at most 0.000029 in raw normalized intensity, or one 8-bit level after rounding. The release graph has SHA-256 04cbede63f33170cbcd6f772ee0e2be86c2456fd23ac7600e3d7cbbe2bc4aa3c.
- Loaded both pinned, public 512 px checkpoints and generated the included PNGs. Exercised the external sample importer, classifier interface and thumbnail retrieval with a separate software fixture. Compiled the notebook code cells and loaded its independent implementation. Hosted Colab execution was not separately tested.

Patient-linked real training data from the user's original project were absent from its source-only extract. No real-patient downstream augmentation benefit has been demonstrated in this release. Use a verified cohort, multiple seeds, blinded reader review and the separate held-out data protocol before a research utility or parity claim.
