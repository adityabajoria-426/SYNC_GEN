"""Single-device conditional rectified-flow training with deterministic indexed minibatches."""

import argparse
import copy
import json
import os
import platform
from pathlib import Path

import torch
from filelock import FileLock
from torch.utils.data import DataLoader, Subset

from common import VERSION, digest_file, json_out, manifest
from models.flow import FlowUNet, velocity_loss
from training.dataset import Scans, choose_device, vocabulary


def precision(config, device):
    name = config["precision"]
    if name == "auto":
        name = (
            ("bf16" if torch.cuda.is_bf16_supported() else "fp16")
            if device.type == "cuda"
            else "fp32"
        )
    if name not in {"fp32", "bf16", "fp16"} or (
        name == "fp16" and device.type != "cuda"
    ):
        raise ValueError(f"Unsupported precision/device {name}/{device}")
    return name, {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[
        name
    ]


class Batches:
    def __init__(self, n, cfg, start, end):
        self.n, self.cfg, self.start, self.end = n, cfg, start, end

    def __iter__(self):
        c = self.cfg
        for step in range(self.start + 1, self.end + 1):
            rng = torch.Generator().manual_seed(c["seed"] + step)
            for _ in range(c["accumulate"]):
                yield torch.randint(self.n, (c["batch"],), generator=rng).tolist()


@torch.inference_mode()
def validation(model, loader, device, seed):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    total, n = 0.0, 0
    for batch in loader:
        moved = [x.to(device) for x in batch]
        total += velocity_loss(model, moved, rng).item() * len(batch[0])
        n += len(batch[0])
    return total / n


def atomic_checkpoint(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train(config, cohort, run, device_name="auto", resume=False, until=None):
    c = json.loads(Path(config).read_text())
    for key in (
        "steps",
        "batch",
        "accumulate",
        "save_every",
        "log_every",
        "val_images",
    ):
        if c[key] < 1:
            raise ValueError(f"{key} must be positive")
    if not (0 <= c["ema"] < 1 and 0 <= c["condition_dropout"] < 1):
        raise ValueError("Invalid EMA or condition dropout")
    device = choose_device(device_name)
    name, dtype = precision(c, device)
    torch.manual_seed(c["seed"])
    tr = manifest(cohort, "real", "train")
    va = manifest(cohort, "real", "val")
    labels, views = vocabulary(tr, "label"), vocabulary(tr, "view")
    if any(r["view"] not in views for r in va):
        raise ValueError("Validation contains a view absent from training")
    observed = sorted(set((r["label"], r["view"]) for r in tr))
    train_set = Scans(tr, labels, views, c["size"])
    val_set = Scans(va, labels, views, c["size"])
    ids = torch.randperm(
        len(va), generator=torch.Generator().manual_seed(c["seed"] + 919)
    )[: c["val_images"]].tolist()
    vloader = DataLoader(Subset(val_set, ids), batch_size=c["batch"])
    model = FlowUNet(c["base"], len(labels), len(views)).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=name == "fp16")
    start, best = 0, float("inf")
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    signature = digest_file(cohort)
    meta = dict(
        version=VERSION,
        config=c,
        manifest_sha256=signature,
        labels=labels,
        views=views,
        observed=observed,
        torch_version=str(torch.__version__),
        device=str(device),
        precision=name,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        python=platform.python_version(),
    )
    with FileLock(str(run / "train.lock"), timeout=0):
        if resume:
            saved = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
            if saved["manifest_sha256"] != signature or saved["config"] != c:
                raise ValueError("Refusing to resume with different data/config")
            if (saved["precision"], saved["device"], saved["torch_version"]) != (
                name,
                str(device),
                meta["torch_version"],
            ):
                raise ValueError(
                    "Resume with matching device, precision and PyTorch build"
                )
            model.load_state_dict(saved["model"])
            ema.load_state_dict(saved["ema"])
            opt.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            start, best = saved["step"], saved["best"]
        elif any(f.name != "train.lock" for f in run.iterdir()):
            raise FileExistsError(
                "Run directory is occupied. Use --resume or a new path."
            )
        json_out(run / "run.json", meta)
        stop = min(c["steps"], until if until is not None else c["steps"])
        steps = Batches(len(tr), c, start, stop)
        batches = iter(
            DataLoader(
                train_set,
                batch_sampler=steps,
                num_workers=c["workers"],
                pin_memory=device.type == "cuda",
            )
        )
        for step in range(start + 1, stop + 1):
            rng = torch.Generator(device=device).manual_seed(
                c["seed"] + 10_000_000 + step
            )
            for pg in opt.param_groups:
                pg["lr"] = c["lr"] * min(1.0, step / max(1, c["warmup"]))
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for _ in range(c["accumulate"]):
                batch = [x.to(device, non_blocking=True) for x in next(batches)]
                with torch.autocast(device.type, dtype=dtype, enabled=name != "fp32"):
                    loss = (
                        velocity_loss(model, batch, rng, c["condition_dropout"])
                        / c["accumulate"]
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                scaler.scale(loss).backward()
                total += loss.detach().item()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=name != "fp16"
            )
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped = scaler.get_scale() < before
            if not skipped:
                decay = min(c["ema"], (1 + step) / (10 + step))
                with torch.no_grad():
                    for shadow, raw in zip(ema.parameters(), model.parameters()):
                        shadow.lerp_(raw, 1 - decay)
            record = dict(
                step=step,
                loss=total,
                lr=opt.param_groups[0]["lr"],
                gradient_norm=float(norm) if torch.isfinite(norm) else None,
                amp_skipped=skipped,
            )
            checkpoint = step % c["save_every"] == 0 or step == stop
            if checkpoint:
                score = validation(ema, vloader, device, c["seed"] + 12345)
                if not torch.isfinite(torch.tensor(score)):
                    raise FloatingPointError("Nonfinite validation loss")
                record["val_velocity_mse"] = score
                improved = score < best
                best = min(best, score)
                deploy = dict(**meta, step=step, ema=ema.state_dict())
                if improved:
                    atomic_checkpoint(run / "best.pt", deploy)
                atomic_checkpoint(
                    run / "latest.pt",
                    dict(
                        **deploy,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(),
                        best=best,
                    ),
                )
            if checkpoint or step % c["log_every"] == 0:
                # Per-step files make retries idempotent after interruption.
                (run / "log").mkdir(exist_ok=True)
                json_out(run / "log" / f"{step:08d}.json", record)
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("cohort")
    p.add_argument("run")
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--until",
        type=int,
        help="Pause after this step, preserving the full configuration",
    )
    a = p.parse_args()
    train(a.config, a.cohort, a.run, a.device, a.resume, a.until)
