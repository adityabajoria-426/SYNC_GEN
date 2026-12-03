import {
  Activity,
  BarChart3,
  Box,
  BrainCircuit,
  FileSearch,
  ImagePlus,
  Rows3,
} from "lucide-react";

export const pipelineSteps = [
  {
    title: "Prepare CIFAR-10",
    command: "python scripts/prepare_data.py",
    status: "Done",
    detail: "Seeded 2,500-image subset with 70/15/15 train/val/test split.",
    icon: Rows3,
  },
  {
    title: "Train Small VAE",
    command: "python scripts/train_vae.py",
    status: "Done",
    detail: "15 epochs on CPU. Reconstruction loss fell 180.11 to 64.21, KL rose 2.55 to 18.20.",
    icon: BrainCircuit,
  },
  {
    title: "Generate Evidence",
    command: "python scripts/generate_samples.py",
    status: "Done",
    detail: "64 latent-space samples and 16 side-by-side reconstructions saved as PNGs.",
    icon: ImagePlus,
  },
  {
    title: "Evaluate",
    command: "python scripts/evaluate.py",
    status: "Done",
    detail: "Validation reconstruction MSE 0.0209 per pixel channel across 375 images.",
    icon: FileSearch,
  },
  {
    title: "CNN Comparison",
    command: "python scripts/train_cnn_compare.py",
    status: "Done",
    detail: "Real only 18.85% vs Real + VAE 20.50% accuracy on the 2,000-image test set.",
    icon: BarChart3,
  },
];

export const kpis = [
  {
    label: "Final reconstruction loss",
    value: "64.21",
    sub: "Down from 180.11 (-64%)",
  },
  {
    label: "Validation MSE per pixel",
    value: "0.0209",
    sub: "Averaged over 375 images",
  },
  {
    label: "CNN accuracy · real only",
    value: "18.85%",
    sub: "Trained on 1,750 images",
  },
  {
    label: "CNN accuracy · real + VAE",
    value: "20.50%",
    sub: "+1.65 pp with augmentation",
    win: true,
  },
];

export const configItems: [string, string][] = [
  ["Dataset", "CIFAR-10 subset"],
  ["Subset size", "2,500 images"],
  ["Image size", "32 x 32"],
  ["Latent dim", "48"],
  ["Batch size", "32"],
  ["Epochs", "15"],
  ["Seed", "42"],
];

export const deferredItems = [
  "GAN",
  "Diffusion",
  "FID",
  "Privacy analysis",
  "Robustness suite",
  "VLM semantic layer",
];

export const resultSlots = [
  {
    label: "Generated samples",
    path: "results/figures/generated_samples.png",
    icon: Box,
  },
  {
    label: "Reconstructions",
    path: "results/figures/reconstructions.png",
    icon: Activity,
  },
  {
    label: "Training metrics",
    path: "results/metrics.csv",
    icon: BarChart3,
  },
  {
    label: "CNN comparison",
    path: "results/cnn_comparison.csv",
    icon: BarChart3,
  },
];

// Per-epoch VAE losses from results/metrics.csv
export const trainingCurve = [
  { epoch: 1,  recon: 180.11, kl: 2.55  },
  { epoch: 2,  recon: 122.24, kl: 10.41 },
  { epoch: 3,  recon: 103.18, kl: 13.05 },
  { epoch: 4,  recon: 93.91,  kl: 14.23 },
  { epoch: 5,  recon: 88.38,  kl: 14.60 },
  { epoch: 6,  recon: 83.73,  kl: 14.97 },
  { epoch: 7,  recon: 80.75,  kl: 15.18 },
  { epoch: 8,  recon: 78.56,  kl: 15.40 },
  { epoch: 9,  recon: 76.35,  kl: 15.60 },
  { epoch: 10, recon: 74.27,  kl: 16.19 },
  { epoch: 11, recon: 69.94,  kl: 17.12 },
  { epoch: 12, recon: 67.65,  kl: 17.55 },
  { epoch: 13, recon: 66.11,  kl: 17.65 },
  { epoch: 14, recon: 65.01,  kl: 17.89 },
  { epoch: 15, recon: 64.21,  kl: 18.20 },
];

export const cnnRuns = [
  {
    name: "Real only",
    trainSize: 1750,
    accuracy: 18.85,
    precision: 0.132,
    recall: 0.190,
    f1: 0.125,
  },
  {
    name: "Real + VAE reconstructions",
    trainSize: 2750,
    accuracy: 20.50,
    precision: 0.207,
    recall: 0.196,
    f1: 0.140,
    winner: true,
  },
];
