"""Milestone M3: heatmaps (Grad-CAM, Score-CAM) and the randomization sanity check.

    python -m lowbit_lens.explain gradcam     # all clean test images, FP32 + every simulated setting
    python -m lowbit_lens.explain sanity      # weight-randomization check, FP32 models, 200 images
    python -m lowbit_lens.explain scorecam    # 200 images: FP32, simulated W8A8 and real INT8
    (add --models / --seeds to run a part; --force to redo)

What the methods do (plain version):
  Grad-CAM  The last conv block sees the image as a 7x7 grid with hundreds of
            feature detectors per square. Grad-CAM weights each detector by how
            much the chosen class's score would rise if it fired more (the
            gradient), adds them up and keeps the positive part: a 7x7 map of
            which patches pushed the decision. Needs gradients, so it runs on
            FP32 and simulated models, not on real INT8 ones.
  Score-CAM Same question without gradients: each detector's activity is used as
            a stencil over the image, and the class score of the stenciled image
            says how much that detector's region supports the class. Needs one
            model run per detector (512-1280 per image), so it is slow, but it
            works on real INT8 models.
  Sanity    Adebayo et al. (2018): scramble the trained weights layer by layer,
            from the top down, and check that the heatmaps change. A method whose
            maps stay the same is not explaining the model.

Both CAMs come from the pytorch-grad-cam library (D23), with three small adapters:
  - real INT8 activations are converted back to floats before the library reads them;
  - maps are kept at the 7x7 grid resolution (the library would otherwise
    resize them to 224x224); like the library, each map is scaled to [0, 1];
  - real INT8 models get a device marker, because the library finds the device
    from the model's first weight and INT8 models keep weights in packed form.

Maps are written to runs/explain/ (not committed). Every map is for the model's
own predicted class; for images whose prediction differs from the FP32 model's,
a second map for the FP32 class is stored too (D20).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")  # the library prints a progress bar per image

import numpy as np
import torch
from pytorch_grad_cam import GradCAM, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.stats import spearmanr
from torch import nn

from .audit import load_excluded_test_indices
from .config import DEFAULT_CONFIG, Config, load_config
from .data import Split, iterate_batches, load_split
from .fakequant import build_fake_quant, fq_dir, settings
from .models import load_checkpoint
from .quantize import calibration_indices, int8_dir, load_int8
from .train import run_dir

CPU = torch.device("cpu")

# Last convolutional block of each model: the usual Grad-CAM layer (7x7 at 224 px).
TARGET_LAYERS = {"resnet18": "layer4", "mobilenet_v2": "features.18", "googlenet": "inception5b"}

# Sanity check: groups of layers, top (output side) first, randomized cumulatively.
RANDOMIZATION_STEPS = {
    "resnet18": [["fc"], ["layer4"], ["layer3"], ["layer2"], ["layer1"], ["conv1", "bn1"]],
    "mobilenet_v2": [["classifier"]] + [[f"features.{i}"] for i in range(18, -1, -1)],
    "googlenet": [["fc"], ["inception5b"], ["inception5a"], ["inception4e"], ["inception4d"],
                  ["inception4c"], ["inception4b"], ["inception4a"], ["inception3b"],
                  ["inception3a"], ["conv3"], ["conv2"], ["conv1"]],
}


# --- adapters around pytorch-grad-cam -------------------------------------------------

class _KeepGrid:
    """Return maps at the target layer's own resolution (7x7) instead of resizing."""

    def get_target_width_height(self, input_tensor):
        return None


class GridGradCAM(_KeepGrid, GradCAM):
    pass


class GridScoreCAM(_KeepGrid, ScoreCAM):
    pass


def dequantize_if_needed(t: torch.Tensor) -> torch.Tensor:
    """Real INT8 layers output quantized tensors; the library needs plain floats."""
    return t.dequantize() if t.is_quantized else t


class WithDevice(nn.Module):
    """Wraps a real INT8 model so the library can find its device (the CPU)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.device_marker = nn.Parameter(torch.empty(0), requires_grad=False)

    def forward(self, x):
        return self.model(x)


# --- shared helpers -----------------------------------------------------------------

def explain_dir(cfg: Config) -> Path:
    return cfg.paths.runs_dir / "explain"


def clean_test_indices(cfg: Config, n_test: int) -> np.ndarray:
    keep = np.ones(n_test, dtype=bool)
    keep[load_excluded_test_indices(cfg)] = False
    return np.flatnonzero(keep)


def subset_indices(cfg: Config, labels: np.ndarray) -> np.ndarray:
    """Fixed subset of clean test images: the same number per class, fixed seed (D19)."""
    ec = cfg.explain
    clean = clean_test_indices(cfg, len(labels))
    rng = np.random.default_rng(ec.subset_seed)
    picks = [rng.choice(clean[labels[clean] == c], ec.subset_per_class, replace=False)
             for c in range(cfg.data.num_classes)]
    return np.sort(np.concatenate(picks))


def take(split: Split, idx: np.ndarray) -> Split:
    t = torch.from_numpy(idx)
    return Split(split.images[t], split.labels[t])


@torch.no_grad()
def predict(model: nn.Module, split: Split, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    return torch.cat([model(x).float().cpu() for x, _ in iterate_batches(split, batch_size, device)]).numpy()


def run_cam(cam, split: Split, classes: np.ndarray, batch_size: int,
            device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Heatmaps (N, 7, 7) for the given class of each image, plus the class scores of
    the forward pass the library used to make them."""
    maps, logits, start = [], [], 0
    for x, _ in iterate_batches(split, batch_size, device):
        targets = [ClassifierOutputTarget(int(c)) for c in classes[start:start + len(x)]]
        maps.append(cam(input_tensor=x, targets=targets))
        logits.append(cam.outputs.detach().float().cpu().numpy())
        start += len(x)
    return np.concatenate(maps).astype(np.float32), np.concatenate(logits)


def explain_model(cam, split: Split, own_pred: np.ndarray, ref_pred: np.ndarray, batch_size: int,
                  device: torch.device, *, full_ref_pass: bool, strict: bool) -> dict:
    """Maps for the model's own (stored) prediction, plus FP32's class where they differ.

    own_pred comes from the predictions stored in M0/M1/M2. The forward pass the
    library runs must reproduce them; with strict=True any difference stops the run
    (low-bit simulated models are sensitive to batch composition on the GPU, D24).
    full_ref_pass=True recomputes the FP32-class maps over the whole split, so every
    forward pass sees exactly the same batches.
    """
    maps, logits = run_cam(cam, split, own_pred, batch_size, device)
    mismatch = int((logits.argmax(1) != own_pred).sum())
    if strict and mismatch:
        raise RuntimeError(f"{mismatch} predictions differ from the stored ones; batches or model differ")
    changed = np.flatnonzero(own_pred != ref_pred)
    if not len(changed):
        maps_ref = np.zeros((0,) + maps.shape[1:], np.float32)
    elif full_ref_pass:
        maps_ref = run_cam(cam, split, ref_pred, batch_size, device)[0][changed]
    else:
        maps_ref = run_cam(cam, take(split, changed), ref_pred[changed], batch_size, device)[0]
    return {"logits": logits, "pred": own_pred, "maps": maps, "changed": changed,
            "maps_fp32_class": maps_ref, "prediction_mismatches": mismatch,
            "empty_maps": int((maps.reshape(len(maps), -1).max(1) == 0).sum())}


def save(path: Path, image_idx: np.ndarray, res: dict, meta: dict) -> None:
    """Write the .json, then the .npz under a temporary name, then rename it.

    A run skips settings whose .npz exists, so the .npz must only appear once
    everything is fully written (an interrupted run then just redoes that setting).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(
        {**meta, "empty_maps": res["empty_maps"], "changed": int(len(res["changed"])),
         "prediction_mismatches": res["prediction_mismatches"]}, indent=2))
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, image_idx=image_idx, pred=res["pred"], maps=res["maps"],
                        changed=res["changed"], maps_fp32_class=res["maps_fp32_class"],
                        logits=res["logits"])
    os.replace(tmp, path)


def gradcam_path_for(cfg: Config, name: str, seed: int, label: str) -> Path:
    return explain_dir(cfg) / "gradcam" / f"{name}_seed{seed}" / f"{label}.npz"


def stored_logits(cfg: Config, name: str, seed: int, label: str) -> np.ndarray:
    """Test-set class scores saved by earlier milestones, in test-set order."""
    if label == "FP32":
        return np.load(run_dir(cfg, name, seed) / "test_logits.npy")
    if label == "INT8":
        return np.load(int8_dir(cfg, name, seed) / "test_logits.npy")
    w, a = (int(v) for v in label[1:].split("A"))
    return np.load(fq_dir(cfg, name, seed, w, a) / "test_logits.npy")


def load_data(cfg: Config) -> tuple[Split, Split, np.ndarray]:
    d, qc = cfg.data, cfg.quant
    train = load_split(d.dataset, "train", d.size, cfg.paths.data_dir)
    idx = calibration_indices(len(train), qc.calib_images, qc.calib_seed)
    calib = Split(train.images[idx].clone(), train.labels[idx].clone())
    del train
    test = load_split(d.dataset, "test", d.size, cfg.paths.data_dir)
    return calib, test, test.labels.numpy()


# --- stages ---------------------------------------------------------------------------

def gradcam_stage(cfg: Config, models: list[str], seeds: list[int], force: bool) -> None:
    """Grad-CAM on every test image, in the same order and batches as M0-M2.

    The 6 duplicated test images are kept here and left out in the analysis, so the
    batches match the stored predictions exactly.
    """
    calib, test, labels = load_data(cfg)
    idx = np.arange(len(labels))
    excluded = load_excluded_test_indices(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = cfg.fakequant.batch_size
    for seed in seeds:
        for name in models:
            out = explain_dir(cfg) / "gradcam" / f"{name}_seed{seed}"
            fp32, _ = load_checkpoint(run_dir(cfg, name, seed) / "best.pt", map_location=CPU)
            ref_pred = stored_logits(cfg, name, seed, "FP32").argmax(1)
            for label in ["FP32"] + [f"W{w}A{a}" for _, w, a in settings(cfg)]:
                path = out / f"{label}.npz"
                if path.exists() and not force:
                    continue
                t0 = time.perf_counter()
                if label == "FP32":
                    model = fp32.to(device).eval()
                else:
                    w, a = (int(v) for v in label[1:].split("A"))
                    model = build_fake_quant(fp32, name, calib, w, a, cfg.quant.batch_size,
                                             cfg.fakequant.edge_bits).to(device).eval()
                cam = GridGradCAM(model, [model.get_submodule(TARGET_LAYERS[name])])
                own = stored_logits(cfg, name, seed, label).argmax(1)
                res = explain_model(cam, test, own, ref_pred, bs, device, full_ref_pass=True, strict=True)
                save(path, idx, res, {"method": "gradcam", "model": name, "seed": seed, "setting": label,
                                      "target_layer": TARGET_LAYERS[name], "images": int(len(idx)),
                                      "excluded_duplicates": list(map(int, excluded))})
                cam.activations_and_grads.release()
                print(f"Grad-CAM {name} seed {seed} {label}: {len(idx)} maps, {res['empty_maps']} empty, "
                      f"{len(res['changed'])} changed vs FP32 ({time.perf_counter() - t0:.0f}s)", flush=True)
            fp32.to(CPU)


def scorecam_stage(cfg: Config, models: list[str], seeds: list[int], force: bool, which: list[str]) -> None:
    calib, test, labels = load_data(cfg)
    idx = subset_indices(cfg, labels)
    split = take(test, idx)
    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in seeds:
        for name in models:
            out = explain_dir(cfg) / "scorecam" / f"{name}_seed{seed}"
            fp32, _ = load_checkpoint(run_dir(cfg, name, seed) / "best.pt", map_location=CPU)
            ref_pred = stored_logits(cfg, name, seed, "FP32").argmax(1)[idx]
            for label in which:
                path = out / f"{label}.npz"
                if path.exists() and not force:
                    continue
                t0 = time.perf_counter()
                if label == "FP32":
                    model, device, wrapped = fp32.to(gpu).eval(), gpu, None
                elif label == "W8A8":
                    model = build_fake_quant(fp32, name, calib, 8, 8, cfg.quant.batch_size,
                                             cfg.fakequant.edge_bits).to(gpu).eval()
                    device, wrapped = gpu, None
                else:  # real INT8 on the CPU; batches of 64 make multi-threading worthwhile (D22)
                    torch.set_num_threads(cfg.explain.int8_threads)
                    inner = load_int8(int8_dir(cfg, name, seed) / "model_int8.pt", cfg.quant.backend)
                    model, device, wrapped = WithDevice(inner).eval(), CPU, inner
                layer = (wrapped or model).get_submodule(TARGET_LAYERS[name])
                cam = GridScoreCAM(model, [layer], reshape_transform=dequantize_if_needed)
                cam.batch_size = cfg.explain.scorecam_batch_size
                own = stored_logits(cfg, name, seed, label).argmax(1)[idx]
                # The subset runs in its own batches; with 8-bit activations that does not
                # change predictions, and any difference is counted and saved.
                # One image per call: Score-CAM builds one masked copy of the image per
                # channel (512-1280), so 64 images at once would need ~20 GB.
                res = explain_model(cam, split, own, ref_pred, 1, device,
                                    full_ref_pass=False, strict=False)
                save(path, idx, res, {"method": "scorecam", "model": name, "seed": seed, "setting": label,
                                      "target_layer": TARGET_LAYERS[name], "images": int(len(idx)),
                                      "minutes": (time.perf_counter() - t0) / 60})
                cam.activations_and_grads.release()
                print(f"Score-CAM {name} seed {seed} {label}: {len(idx)} maps, {res['empty_maps']} empty, "
                      f"{len(res['changed'])} changed vs FP32, {res['prediction_mismatches']} prediction "
                      f"mismatches ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
            fp32.to(CPU)


def randomize(module: nn.Module, generator_seed: int) -> None:
    """Re-initialise every layer inside `module` with PyTorch's default initialisation."""
    torch.manual_seed(generator_seed)
    for m in module.modules():  # includes `module` itself
        if hasattr(m, "reset_parameters"):  # Conv, Linear, BatchNorm (also resets its statistics)
            m.reset_parameters()


def spearman_per_image(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rank correlation of each pair of maps; NaN when either map is constant."""
    out = np.full(len(a), np.nan)
    for i, (x, y) in enumerate(zip(a.reshape(len(a), -1), b.reshape(len(b), -1))):
        if x.std() > 0 and y.std() > 0:
            out[i] = spearmanr(x, y).statistic
    return out


def sanity_stage(cfg: Config, models: list[str], seeds: list[int], force: bool) -> None:
    import copy

    d = cfg.data
    test = load_split(d.dataset, "test", d.size, cfg.paths.data_dir)
    labels = test.labels.numpy()
    idx = subset_indices(cfg, labels)
    split = take(test, idx)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = cfg.explain.batch_size
    for seed in seeds:
        for name in models:
            path = explain_dir(cfg) / "sanity" / f"{name}_seed{seed}.json"
            if path.exists() and not force:
                continue
            fp32, _ = load_checkpoint(run_dir(cfg, name, seed) / "best.pt", map_location=CPU)
            model = copy.deepcopy(fp32).to(device).eval()
            # Explain the class the *trained* model predicts, at every step.
            target = predict(model, split, bs, device).argmax(1)

            def maps_now():
                cam = GridGradCAM(model, [model.get_submodule(TARGET_LAYERS[name])])
                m = run_cam(cam, split, target, bs, device)[0]
                cam.activations_and_grads.release()
                return m

            original = maps_now()
            steps = []
            for k, group in enumerate(RANDOMIZATION_STEPS[name]):
                for layer in group:
                    randomize(model.get_submodule(layer), cfg.explain.sanity_seed * 1000 + k)
                maps = maps_now()
                rho = spearman_per_image(original, maps)
                steps.append({"randomized_down_to": group[-1], "median_spearman": float(np.nanmedian(rho)),
                              "mean_spearman": float(np.nanmean(rho)),
                              "undefined": int(np.isnan(rho).sum()), "images": int(len(rho))})
                print(f"sanity {name} seed {seed}: randomized down to {group[-1]:13s} "
                      f"median Spearman vs original {steps[-1]['median_spearman']:+.3f}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"model": name, "seed": seed, "method": "gradcam",
                                        "target_layer": TARGET_LAYERS[name], "steps": steps}, indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=["gradcam", "scorecam", "sanity"])
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--models", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--settings", nargs="+", default=["FP32", "W8A8", "INT8"],
                   help="Score-CAM only: which of FP32, W8A8 (simulated) and INT8 (real) to run")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    models, seeds = args.models or list(cfg.train.models), args.seeds or list(cfg.seeds)
    if args.stage == "gradcam":
        gradcam_stage(cfg, models, seeds, args.force)
    elif args.stage == "scorecam":
        scorecam_stage(cfg, models, seeds, args.force, args.settings)
    else:
        sanity_stage(cfg, models, seeds, args.force)


if __name__ == "__main__":
    main()
