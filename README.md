# Synthetic chest X-ray generation · v4.1

**Fast Windows generator.** Extract the whole ZIP, open the folder and double-click **GENERATE_XRAY.cmd**. A window generates the first chest X-ray automatically. Click **Generate another** for a fresh sample or **Save PNG**. This one-pass 256×256 model is bundled, works offline after first-time installation, and generates unlabeled images. The first setup uses your existing Windows Python 3.13. Read [the desktop model notice and noncommercial terms](models/desktop/NOTICE.md). A public reference-split evaluation and measured CPU timings are in [VERIFICATION.md](VERIFICATION.md).

**Generate a 512 px image with a requested class.** Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select **Generate_XRay.ipynb**. Choose **Runtime → Change runtime type → T4 GPU** if available, then **Runtime → Run all**. The image appears below **Generate one image**. Click ▶ on that cell again for another. The default is a fresh seed, 12 steps, NORMAL, and a 512×512 grayscale PNG. Choose PNEUMONIA for the second checkpoint. Tick **download_now** in the last code cell to save a PNG.

The notebook needs an internet connection for the initial download of about 5.2 GB per class. It runs independently of the ZIP and requires no patient images or training. Repeats reuse the model and prompt in memory. The laptop's Intel Iris Xe uses shared system memory. The hosted GPU route leaves the inference workload off that laptop. The notebook records separate setup and image times. Read [verification and timing](VERIFICATION.md) before interpreting example images.

**Conditioned generation workflows.** The notebook uses existing chest-specific DreamBooth weights. Their VAE and latent denoiser produce new images at the trained 512 px resolution, where there is more room for ribs and lung texture than in the 128 px V3 path. Both upstream model cards describe bone artifacts. These samples have display-range intensities and a requested class. They lack a verified clinical diagnosis, acquisition metadata and an AP/PA control. The separately trainable flow model below learns a single grayscale channel and class/view conditioning from your own patient-partitioned cohort.

[Audit of the original source](legacy/AUDIT.md) · [Training and ablations](EXPERIMENTS.md) · [Executed checks](VERIFICATION.md)

## Generate locally or on a GPU server

In a Python 3.11/3.12 environment with a matched PyTorch/torchvision installation, install the generation dependencies. The same pipeline underlies the standalone notebook.

```sh
python -m pip install -r requirements-pretrained.txt
python -m inference.pretrained outputs --label NORMAL --preset fast --seed 42 --count 3
```

**Fast** uses 12 DPM-Solver++ steps, **balanced** uses 20 and **reference** uses 50 with classifier-free guidance 4. Every preset keeps the same 512 resolution. A process generating multiple images loads its class once. Files carry the seed, checkpoint revision, preset, device, timing and requested class in PNG metadata. PNGs are display images rendered to 8-bit grayscale. The public checkpoints and their terms are linked below. Keep network and device time separate when planning an interactive demo.

## Research project

| Location | Purpose |
|---|---|
| `legacy/` | Preserved 49-file source extract, provenance manifest, ZIP selector and code-level audit. |
| `data/` | Folder inventory, grayscale/DICOM preprocessing, patient splits, QC and duplicate screens. |
| `models/` | Conditional pixel-space rectified flow with a multiscale residual U-Net. |
| `training/`, `configs/` | CPU and CUDA profiles, step-indexed sampling, validation, EMA and restartable checkpoints. |
| `inference/` | Pretrained 512 px generator, original baseline adapters and seeded flow sampler. |
| `evaluation/` | Matched fidelity metrics, radiograph features, private neighbour retrieval and three-arm downstream study. |

## 1. Install and check the pipeline

The research training suite below pins Python 3.11/3.12-compatible dependencies. The standalone hosted notebook needs no local Python changes. Run commands from this folder. The Windows example targets the Intel Iris Xe laptop. The environment uses CPU PyTorch.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m tests.smoke --pretrained
```

In the following commands `python` means the environment's Python. On Windows substitute `.\.venv\Scripts\python.exe`. On Linux use the virtual environment's `bin/python`. For an NVIDIA machine install matching PyTorch/torchvision CUDA wheels in the environment first. Confirm `python -c "import torch; print(torch.cuda.is_available())"` prints `True`. The code uses a single device. The first pretrained evaluation downloads official Inception and TorchXRayVision weights. Air-gapped machines can pre-stage them and pass `--weights`. The base smoke test without `--pretrained` runs without network after dependency installation.

## 2. Prepare the real cohort

For the historical Kermany-style split/class folder structure, generate a draft CSV:

```sh
python -m data.inventory "path/to/chest_xray" inventory.csv
```

Populate `patient_id` from a verified de-identified mapping, and enter `study_id` if known. A file may represent one of several images of a patient. A filename or image counter alone is insufficient evidence of patient identity. Namespace IDs consistently across sites. If only the derived 128×128 tensors are available, recover native source files before evaluating any resolution upgrade. The cohort scope is frontal chest; confirm it from collection metadata. `UNKNOWN` means frontal projection subtype unavailable. It does not establish that a lateral image is eligible.

```csv
path,patient_id,study_id,label,view,split,site
train/NORMAL/example01.jpeg,P001,S001,NORMAL,AP,train,siteA
```

The line illustrates the schema. A research manifest needs both classes across all splits. You can also supply a custom CSV with PNG/JPEG or display-ready single-frame CR/DX DICOM paths. Use recorded AP/PA or a documented cohort-level view policy. Published official partitions should normally be supplied unchanged, with patient overlap checked. For a locked official test and a new validation subset from development patients, preserve `test` and leave the entire development pool's split blank. When *all* splits are blank, the seeded assignment targets approximately 70/15/15 while keeping patients intact. Small official validation cohorts can make class/view metrics infeasible. Do not reassign test patients to repair this.

```sh
python -m data.prepare inventory.csv "path/to/chest_xray" work/real96 --size 96
```

The resulting `manifest.csv` references standardized 16-bit PNGs; `audit.json` records hashes, split-level image/patient/label counts, class–view–site cells, warnings and cross-split near-pair candidates. `qc.csv` and the three partition contact sheets support display checks. Conversion preserves aspect ratio using the known pixel spacing, pads the field of view and avoids rotation/flip augmentation. It preserves the rendered 8-bit grayscale range. High-depth inputs use per-image percentile scaling; this may suppress absolute exposure differences. For a mixed source cohort, review intensity distributions by site and consider a separately validated fixed-window policy.

DICOM conversion excludes padding before percentile estimation, applies modality and the first available VOI transform, and handles monochrome polarity before restoring black padding. Complex presentation transforms, incompatible views, color overlays encoded as RGB, multi-frame inputs and unsupported modalities require source-specific handling. A compressed DICOM may also need its corresponding pydicom decoder plug-in. Embedded overlays and burned-in DICOM tags are flagged. Edge-brightness, padding and perceptual hashes are screening measures. Inspect for scanner marks and identifiers visually before using or sharing data. Original and prepared QC images, patient IDs and neighbour panels belong in the controlled research workspace.

## 3. Train and sample

**Laptop feasibility run.** Pause after 25 updates to measure local throughput. Resume with the identical JSON and manifest when ready.

```sh
python -m training.train configs/laptop96.json work/real96/manifest.csv work/run96 --device cpu --until 25
python -m training.train configs/laptop96.json work/real96/manifest.csv work/run96 --device cpu --resume
python -m inference.sample work/run96/best.pt work/small_preview --per-condition 4 --batch 1 --steps 8 --device cpu
```

**Quality experiment on a CUDA machine.** Regenerate inputs from native files at 256 px with the same inventory and split seed. The config requests an effective batch of 16. It selects BF16 when supported, otherwise FP16 with loss scaling. It uses gradient clipping, warm-up, fixed validation cases and EMA weights for sampling.

```sh
python -m data.prepare inventory.csv "path/to/chest_xray" work/real256 --size 256
python -m training.train configs/pilot256.json work/real256/manifest.csv work/run256 --device cuda --until 100
python -m training.train configs/pilot256.json work/real256/manifest.csv work/run256 --device cuda --resume
python -m inference.sample work/run256/best.pt work/syn_eval --per-condition 500 --steps 32 --seed 700 --batch 2 --device cuda
python -m inference.sample work/run256/best.pt work/syn_aug --per-condition 500 --steps 32 --seed 1700 --batch 2 --device cuda
```

`best.pt` is selected on validation velocity MSE; inspect sample fidelity on the validation cohort before freezing a checkpoint. `latest.pt` contains optimizer, scaler, model and EMA for continuation. Changes to the data fingerprint or training config require a new run directory. Run metadata, precision and seed are in `run.json`; per-step JSON logs are in `log/`. Model states are loaded with `weights_only=True`. The sampler emits independent images from noise and accepts optional `--label PNEUMONIA --view AP` only when that combination occurred in training. Output metadata records the checkpoint, seed, solver and clipping. A requested class is a generation condition, not expert confirmation of a finding.

## 4. Measure fidelity, memorization and downstream utility

```sh
python -m evaluation.fidelity work/real256/manifest.csv work/syn_eval/manifest.csv work/fid_val --encoder inception --split val
python -m evaluation.fidelity work/real256/manifest.csv work/syn_eval/manifest.csv work/xrv_val --encoder xrv --split val
python -m evaluation.privacy work/real256/manifest.csv work/syn_eval/manifest.csv work/privacy_xrv --encoder xrv
python -m evaluation.privacy work/real256/manifest.csv work/syn_eval/manifest.csv work/privacy_pixel --encoder thumbnail
python -m evaluation.utility work/real256/manifest.csv work/syn_aug/manifest.csv work/probe_val --split val --steps 500 --mix 0.5 --seeds 41 42 43
```

Class/view matching for fidelity uses images sampled without replacement and two disjoint groups of held-out patients. Inception and XRV write separate reports, PCA plots and random review grids. The privacy screen compares **every** generated image to the training gallery and calibrates a review threshold using validation-to-train similarities. Use the privacy command on the augmentation pool too. Review possible copies regardless of the mean distances. The downstream probe holds requested class/view distribution, classifier initialization, batch size and optimization budget fixed across real-only, real+synthetic, and synthetic-only arms. Its threshold is 0.5. AUC intervals resample patients and remain conditional on the trained model and seed. Synthetic-only refers to the probe's training images; the generator learned from real training data.

After selecting all settings on validation, repeat the two fidelity commands and the utility command **once** with `--split test` and fresh output directories. Include the real-patient count, task, source, view and sample sizes alongside every result. Do not compare paper FID values directly until the original feature implementation, input resolution, cohort and count have been reproduced.


## Reproduce the original-model comparison

Prepare one frontal-view cohort at 128 px using the same patient manifest across all models. Each legacy run calls the archived trainer. The flow can use configs/compare128.json for a resolution-matched experiment.

```sh
python -m data.prepare inventory.csv path/to/chest_xray work/real128 --size 128
python -m training.baseline cvae work/real128/manifest.csv work/cvae
python -m training.baseline denoiser work/real128/manifest.csv work/den
python -m training.baseline cgan work/real128/manifest.csv work/gan
python -m inference.baseline cvae work/cvae/checkpoints/cvae_xray.pt work/paired --denoiser work/den/checkpoints/denoiser_xray.pt --per-class 500
python -m inference.baseline cgan work/gan/checkpoints/cgan_xray.pt work/gan_samples --per-class 500
```

Run evaluation.fidelity with work/paired/raw/manifest.csv and work/paired/denoised/manifest.csv against the same real128 reference, split and seed. Both arms reference the raw sample's exact pixel hash. To display **existing original checkpoints**, double-click PREVIEW_ORIGINAL.cmd and select the original full ZIP. This optional historical preview produces 128 px images and uses separate output folders.

## Evaluate the public 512 px generator

Produce both classes into one folder with inference.pretrained. Use one preset per comparison. Prepare a real cohort at 512 px or less. Supply its source and what is known about overlap with the upstream training data. Prefer an independent institution. The original Kermany collection and its mirrors carry a material overlap risk. The import records that distinction and pools frontal projection subtypes because these checkpoints do not condition on view. All metric reports retain the population statement.

```sh
python -m inference.pretrained work/external_images --label NORMAL --preset fast --count 100 --seed 700
python -m inference.pretrained work/external_images --label PNEUMONIA --preset fast --count 100 --seed 700
python -m evaluation.import_pretrained work/external_images work/real512/manifest.csv work/external_fast --preset fast --population "Describe actual site, reference population and overlap assessment here"
python -m evaluation.fidelity work/real512/manifest.csv work/external_fast/manifest.csv work/external_fid --split val
python -m evaluation.fidelity work/real512/manifest.csv work/external_fast/manifest.csv work/external_xrv --split val --encoder xrv
python -m evaluation.utility work/real512/manifest.csv work/external_fast/manifest.csv work/external_utility --split val
```

The importer follows the real preprocessing/display size. A similarity search against an external site's gallery measures matches to that gallery only. A memorization claim about the public checkpoint needs its actual training gallery. For your own trained models the privacy script uses the fingerprinted generator-training cohort. Choose the preset on validation, freeze it, then evaluate once on independent test patients.

Public model cards and sampling recipe: [normal model](https://huggingface.co/chimbiwide/cxr-normal-dreambooth), [pneumonia model](https://huggingface.co/chimbiwide/cxr-pneumonia-dreambooth), [author's experiment](https://huggingface.co/blog/chimbiwide/synthetic-xray).


## Reproduce the desktop pilot

The unconditional desktop mode learns the mixture of appearances in its training data. Its label-free samples can be evaluated against real images pooled across the two diagnoses. Assigning pneumonia labels to them would invalidate the supervised classifier experiment. Use a conditioned generator for that study.

The pilot samples 64 preset seeds and compares two independent sets of image files from the published test partition. It filters duplicate training/test pixels, checks every generated image against all training thumbnails, and reports both Inception FID/KID and chest-radiograph feature distances. It leaves patient independence unverified for this source. No raw public radiographs are distributed in this release.

After installing the training and desktop requirements, use the training and test ZIPs from the pinned public dataset revision. For the desktop CLI, only desktop-requirements.txt and the bundled model are needed.

```sh
python -m inference.desktop --output my_synthetic.png --seed 42
python -m evaluation.desktop_pilot train.zip test.zip work/desktop_pilot --count 64 --seed 601
```

[Data and original image attribution](https://huggingface.co/datasets/Purino/chest-xray-pneumonia-256-fullframe-gray/tree/558d8fad0b36f170a8f706370cc8dba5a7161e3d) · [Model implementation and terms](models/desktop/NOTICE.md)
