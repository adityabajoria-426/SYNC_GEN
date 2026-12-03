from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

SEED = 42
IMAGE_SIZE = 32
BATCH_SIZE = 32
LATENT_DIM = 48
EPOCHS = 15
SUBSET_SIZE = 2500
LEARNING_RATE = 1e-3
NUM_WORKERS = 0
CNN_EPOCHS = 3
SYNTHETIC_AUGMENT_SIZE = 1000
TEST_EVAL_SIZE = 2000

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_PATH = RESULTS_DIR / "metrics.csv"
CNN_COMPARISON_PATH = RESULTS_DIR / "cnn_comparison.csv"
VAE_CHECKPOINT_PATH = CHECKPOINT_DIR / "vae.pt"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# --- V2 CVAE settings (bigger run, meant for Colab GPU) ---
CVAE_SUBSET_SIZE = 5000     # full CIFAR-10 training set
CVAE_EPOCHS = 20
CVAE_LATENT_DIM = 128
CVAE_BATCH_SIZE = 64
CVAE_LEARNING_RATE = 1e-3
CVAE_NUM_CLASSES = 10
CVAE_EMBED_DIM = 32

CVAE_CHECKPOINT_PATH = CHECKPOINT_DIR / "cvae.pt"
CVAE_METRICS_PATH = RESULTS_DIR / "cvae_metrics.csv"
CVAE_SAMPLES_BY_CLASS_PATH = FIGURES_DIR / "cvae_samples_by_class.png"
CVAE_RECONSTRUCTIONS_PATH = FIGURES_DIR / "cvae_reconstructions.png"

CIFAR_CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# --- V3 X-ray pneumonia settings (Kaggle chest-xray-pneumonia dataset) ---
# Dataset: Kermany/Mooney "Chest X-Ray Images (Pneumonia)" from Kaggle.
# Place the extracted dataset at: data/raw/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg
# README_XRAY.md has the step-by-step download instructions.
XRAY_IMAGE_SIZE = 128
XRAY_CHANNELS = 1
XRAY_NUM_CLASSES = 2
XRAY_CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

# A per-class cap keeps the dataset balanced (the Kaggle set is ~3x biased to PNEUMONIA).
XRAY_PER_CLASS_CAP = 1500
XRAY_TRAIN_RATIO = 0.70
XRAY_VAL_RATIO = 0.15
XRAY_TEST_RATIO = 0.15

XRAY_RAW_DIR = DATA_DIR / "raw" / "chest_xray" / "chest_xray"
XRAY_SPLITS_DIR = DATA_DIR / "splits" / "xray"

# CVAE on X-rays
XRAY_CVAE_EPOCHS = 25
XRAY_CVAE_LATENT_DIM = 128
XRAY_CVAE_BATCH_SIZE = 32
XRAY_CVAE_LEARNING_RATE = 1e-3
XRAY_CVAE_EMBED_DIM = 16
XRAY_CVAE_CHECKPOINT_PATH = CHECKPOINT_DIR / "cvae_xray.pt"
XRAY_CVAE_METRICS_PATH = RESULTS_DIR / "xray_cvae_metrics.csv"
XRAY_CVAE_SAMPLES_PATH = FIGURES_DIR / "xray_cvae_samples_by_class.png"
XRAY_CVAE_RECONSTRUCTIONS_PATH = FIGURES_DIR / "xray_cvae_reconstructions.png"

# Denoiser (U-Net)
XRAY_DENOISER_EPOCHS = 20
XRAY_DENOISER_BATCH_SIZE = 16
XRAY_DENOISER_LEARNING_RATE = 1e-3
XRAY_DENOISER_BASE_CHANNELS = 32
# Noise injected during training (and used to evaluate PSNR/SSIM).
XRAY_DENOISER_GAUSSIAN_STD = 0.08    # std-dev on the [0, 1] pixel scale
XRAY_DENOISER_POISSON_SCALE = 30.0   # higher = less Poisson shot noise
XRAY_DENOISER_CHECKPOINT_PATH = CHECKPOINT_DIR / "denoiser_xray.pt"
XRAY_DENOISER_METRICS_PATH = RESULTS_DIR / "xray_denoiser_metrics.csv"
XRAY_DENOISER_FIGURE_PATH = FIGURES_DIR / "xray_denoiser_before_after.png"
XRAY_DENOISED_CVAE_FIGURE_PATH = FIGURES_DIR / "xray_cvae_denoised_samples.png"

# CNN downstream comparison (real-only vs real+synthetic vs real+denoised-synthetic)
XRAY_CNN_EPOCHS = 5
XRAY_CNN_SYNTHETIC_AUGMENT_SIZE = 1000
XRAY_CNN_COMPARISON_PATH = RESULTS_DIR / "xray_cnn_comparison.csv"

# Set to an integer (e.g. 500) to subsample the real training set per class before the
# CNN comparison runs. Lets you test the regime where real data is scarce and synthetic
# augmentation has a chance to help. Leave as None to use the full real training split.
XRAY_CNN_REAL_CAP: int | None = None

# FID evaluation on X-ray CVAE samples
XRAY_FID_NUM_SAMPLES = 1000  # per group (real and generated)
XRAY_FID_BATCH_SIZE = 32
XRAY_FID_METRICS_PATH = RESULTS_DIR / "xray_fid.csv"

# Conditional DCGAN on X-rays — sharper synthetic samples than the CVAE.
XRAY_CGAN_EPOCHS = 30
XRAY_CGAN_BATCH_SIZE = 32
XRAY_CGAN_LR_G = 2e-4
XRAY_CGAN_LR_D = 2e-4
XRAY_CGAN_BETA1 = 0.5          # standard DCGAN Adam beta1
XRAY_CGAN_NOISE_DIM = 100
XRAY_CGAN_EMBED_DIM = 16
XRAY_CGAN_LABEL_SMOOTH = 0.9   # soft real-label trick
XRAY_CGAN_CHECKPOINT_PATH = CHECKPOINT_DIR / "cgan_xray.pt"
XRAY_CGAN_METRICS_PATH = RESULTS_DIR / "xray_cgan_metrics.csv"
XRAY_CGAN_SAMPLES_PATH = FIGURES_DIR / "xray_cgan_samples_by_class.png"
