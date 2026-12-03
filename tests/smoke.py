"""Exercise the public entry points on artificial patterns. --pretrained also checks both real feature extractors."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch
from common import pixels
from data.prepare import prepare
from evaluation.features import cohorts
from evaluation.fidelity import evaluate
from evaluation.privacy import audit
from evaluation.utility import compare
from inference.sample import sample
from tests.fixture import make
from training.train import train


def run(pretrained=False):
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        source, real, fake = work / "source", work / "real", work / "fake"
        make(source)
        prepare(source / "input.csv", source, real, 32, 42)
        cohort = real / "manifest.csv"
        config = Path(__file__).resolve().parents[1] / "configs" / "smoke.json"
        train(config, cohort, work / "partial", "cpu", until=1)
        train(config, cohort, work / "partial", "cpu", resume=True)
        train(config, cohort, work / "full", "cpu")
        a = torch.load(work / "partial" / "latest.pt", weights_only=True)
        b = torch.load(work / "full" / "latest.pt", weights_only=True)
        for group in ("model", "ema"):
            for key, value in a[group].items():
                torch.testing.assert_close(value, b[group][key], rtol=0, atol=0)
        sample(
            work / "partial" / "best.pt",
            fake,
            per_condition=5,
            steps=2,
            batch=2,
            device_name="cpu",
        )
        synth = fake / "manifest.csv"
        reals, samples = cohorts(cohort, synth, "test")
        assert len(samples) == 10 and pixels(samples[0]).dtype == np.uint16
        compare(
            cohort,
            synth,
            work / "utility",
            steps=2,
            batch=4,
            seeds=(41, 42, 43),
            bootstrap=20,
            device_name="cpu",
        )
        audit(cohort, synth, work / "nearest", "thumbnail", "cpu")
        if pretrained:
            for name in ("inception", "xrv"):
                result = evaluate(
                    cohort, synth, work / name, encoder=name, device_name="cpu"
                )
                assert result["n_per_arm"] == 4
                assert result["dimensions"] == {"inception": 2048, "xrv": 1024}[name]
            audit(cohort, synth, work / "domain_neighbors", "xrv", "cpu")
        print("Pipeline smoke check passed on artificial patterns.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrained", action="store_true")
    run(p.parse_args().pretrained)
