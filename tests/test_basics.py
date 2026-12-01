"""Fast checks that run on CPU without downloading data or weights."""

import numpy as np
import pytest
import torch

from lowbit_lens.config import load_config
from lowbit_lens.data import Split, iterate_batches, random_dihedral
from lowbit_lens.models import MODEL_NAMES, build_model


def test_config_loads():
    cfg = load_config()
    assert cfg.data.num_classes == 8
    assert set(cfg.train.models) <= set(MODEL_NAMES)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_output_shape(name):
    model = build_model(name, num_classes=8, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 8)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_state_dict_roundtrip(name):
    a = build_model(name, num_classes=8, pretrained=False)
    b = build_model(name, num_classes=8, pretrained=False)
    b.load_state_dict(a.state_dict())  # strict: architectures must match exactly


def test_dihedral_only_permutes_pixels():
    x = torch.rand(16, 3, 8, 8)
    y = random_dihedral(x, torch.Generator().manual_seed(0))
    for a, b in zip(x, y):
        assert torch.equal(a.flatten().sort().values, b.flatten().sort().values)


def test_batches_are_reproducible():
    split = Split(torch.randint(0, 256, (10, 3, 4, 4), dtype=torch.uint8), torch.arange(10))

    def run():
        g = torch.Generator().manual_seed(1)
        return [y for _, y in iterate_batches(split, 4, torch.device("cpu"), shuffle=True, generator=g)]

    assert all(torch.equal(a, b) for a, b in zip(run(), run()))


def test_duplicate_audit_finds_cross_split_copies():
    from lowbit_lens.audit import excluded_test_indices, find_duplicate_groups

    a, b, c = (torch.full((3, 2, 2), v, dtype=torch.uint8) for v in (1, 2, 3))
    splits = {
        "train": Split(torch.stack([a, b, b]), torch.tensor([0, 1, 1])),
        "val": Split(torch.stack([c]), torch.tensor([2])),
        "test": Split(torch.stack([c, a, torch.zeros_like(a)]), torch.tensor([2, 5, 0])),
    }
    groups = find_duplicate_groups(splits)
    assert len(groups) == 3  # a: train/test, b: within train, c: val/test
    assert excluded_test_indices(groups) == [0, 1]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_int8_quantization_runs_and_repeats(name):
    from lowbit_lens.quantize import int8_skeleton, quantize_int8

    torch.manual_seed(0)
    model = build_model(name, num_classes=8, pretrained=False).eval()
    calib = Split(torch.randint(0, 256, (8, 3, 64, 64), dtype=torch.uint8), torch.zeros(8, dtype=torch.long))
    x = torch.randn(2, 3, 64, 64)
    a = quantize_int8(model, calib, "onednn", 4)
    b = quantize_int8(model, calib, "onednn", 4)
    with torch.no_grad():
        assert a(x).shape == (2, 8)
        assert torch.equal(a(x), b(x))  # calibration + conversion are deterministic
    skeleton = int8_skeleton(name, 8, "onednn")
    skeleton.load_state_dict(a.state_dict())  # saved INT8 weights load into the skeleton
    with torch.no_grad():
        assert torch.equal(skeleton(x), a(x))


def test_levels_aware_observer_uses_real_number_of_levels():
    from lowbit_lens.fakequant import LevelsAwareHistogramObserver

    assert LevelsAwareHistogramObserver(quant_min=0, quant_max=15).dst_nbins == 16
    assert LevelsAwareHistogramObserver().dst_nbins == 256  # 8 bits: same as PyTorch's default


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_fake_quant_grid_and_gradients(name):
    from lowbit_lens.fakequant import EDGE_LAYERS, build_fake_quant

    torch.manual_seed(0)
    model = build_model(name, num_classes=8, pretrained=False).eval()
    calib = Split(torch.randint(0, 256, (8, 3, 64, 64), dtype=torch.uint8), torch.zeros(8, dtype=torch.long))
    fq = build_fake_quant(model, name, calib, weight_bits=4, act_bits=4, batch_size=4)
    for layer in EDGE_LAYERS[name]:
        fq.get_submodule(layer)  # edge layers exist under these names
    # a 4-bit layer's weights sit on at most 16 levels per output channel
    convs = [m for n, m in fq.named_modules() if hasattr(m, "weight_fake_quant") and n not in EDGE_LAYERS[name]]
    w = convs[len(convs) // 2]
    wq = w.weight_fake_quant(w.weight).detach()
    assert max(len(torch.unique(wq[c])) for c in range(wq.shape[0])) <= 16
    # Gradients reach the input (needed for Grad-CAM). The input must look like the
    # calibration images, since values clipped at the grid's edge pass no gradient.
    # A randomly initialised MobileNetV2 has a vanishing gradient even in FP32
    # (~1e-8), which rounding then removes, so it is skipped here; the trained
    # MobileNetV2 checkpoints do have gradients at 8, 4 and 2 bits.
    if name != "mobilenet_v2":
        x, _ = next(iterate_batches(calib, 1, torch.device("cpu")))
        x.requires_grad_(True)
        fq(x)[0].max().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0


def test_grid_gradcam_matches_library_output():
    """Our 7x7 adapter is the library's own map before its resize step."""
    import cv2
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    from lowbit_lens.explain import GridGradCAM

    torch.manual_seed(0)
    model = build_model("resnet18", num_classes=8, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    targets = [ClassifierOutputTarget(1), ClassifierOutputTarget(3)]
    ours = GridGradCAM(model, [model.layer4])(input_tensor=x, targets=targets)
    lib = GradCAM(model, [model.layer4])(input_tensor=x, targets=targets)
    assert ours.shape == (2, 7, 7) and lib.shape == (2, 224, 224)
    for o, l in zip(ours, lib):
        resized = cv2.resize(o, (224, 224))
        resized = (resized - resized.min()) / (resized.max() - resized.min() + 1e-7)
        assert np.allclose(resized, l, atol=1e-4)


def test_dequantize_adapter_and_device_wrapper():
    from lowbit_lens.explain import WithDevice, dequantize_if_needed

    q = torch.quantize_per_tensor(torch.tensor([0.5, 1.0]), 0.5, 0, torch.quint8)
    assert torch.equal(dequantize_if_needed(q), torch.tensor([0.5, 1.0]))
    plain = torch.tensor([1.0])
    assert dequantize_if_needed(plain) is plain
    wrapped = WithDevice(torch.nn.Identity())
    assert next(wrapped.parameters()).device.type == "cpu"


def test_subset_is_balanced_and_clean():
    from lowbit_lens.config import load_config
    from lowbit_lens.explain import subset_indices
    import lowbit_lens.explain as ex

    cfg = load_config()
    labels = np.repeat(np.arange(8), 40)
    ex_orig = ex.load_excluded_test_indices
    ex.load_excluded_test_indices = lambda cfg: [0, 1, 2]  # pretend the first 3 are duplicates
    try:
        idx = subset_indices(cfg, labels)
    finally:
        ex.load_excluded_test_indices = ex_orig
    assert len(idx) == 8 * cfg.explain.subset_per_class
    assert np.all(np.bincount(labels[idx]) == cfg.explain.subset_per_class)
    assert not set(idx) & {0, 1, 2}


def test_sanity_helpers():
    from lowbit_lens.explain import RANDOMIZATION_STEPS, randomize, spearman_per_image

    a = np.random.default_rng(0).random((3, 7, 7)).astype(np.float32)
    b = a.copy()
    b[1] = 0.0  # a constant map: rank correlation undefined
    rho = spearman_per_image(a, b)
    assert np.isclose(rho[0], 1.0) and np.isnan(rho[1]) and np.isclose(rho[2], 1.0)

    model = build_model("resnet18", num_classes=8, pretrained=False)
    before = model.fc.weight.clone()
    randomize(model.fc, 0)
    assert not torch.equal(before, model.fc.weight)
    for name, steps in RANDOMIZATION_STEPS.items():  # every step names a real layer
        m = build_model(name, num_classes=8, pretrained=False)
        for group in steps:
            for layer in group:
                m.get_submodule(layer)


def test_run_cam_returns_maps_and_scores():
    from lowbit_lens.explain import GridGradCAM, run_cam

    torch.manual_seed(0)
    model = build_model("resnet18", num_classes=8, pretrained=False).eval()
    split = Split(torch.randint(0, 256, (5, 3, 64, 64), dtype=torch.uint8), torch.zeros(5, dtype=torch.long))
    maps, logits = run_cam(GridGradCAM(model, [model.layer4]), split, np.zeros(5, dtype=int), 2, torch.device("cpu"))
    assert maps.shape == (5, 2, 2) and logits.shape == (5, 8)  # 64 px input -> 2x2 grid


def test_similarity_measures_on_toy_maps():
    from lowbit_lens.config import load_config
    from lowbit_lens.metrics import measure, spearman, top_k_iou

    cfg = load_config()
    a = np.arange(49, dtype=np.float32).reshape(1, 7, 7) / 48
    rev = a[:, ::-1, ::-1].copy()  # same values, opposite order
    const = np.zeros_like(a)
    m = measure(np.concatenate([a, a, a]), np.concatenate([a, rev, const]), cfg)
    assert np.allclose(m["spearman"][:2], [1.0, -1.0])
    assert np.isclose(m["top_overlap"][0], 1.0) and np.isclose(m["top_overlap"][1], 0.0)
    assert np.isclose(m["ssim"][0], 1.0) and m["ssim"][1] < 0.5
    assert all(np.isnan(m[k][2]) for k in m)  # constant map: left out
    # top overlap: 5 of 10 shared squares -> 5 / 15
    b = a.copy().reshape(1, -1)
    b[0, 39:44] = -1  # push 5 of the top-10 squares to the bottom
    assert np.isclose(top_k_iou(a, b.reshape(1, 7, 7), 10)[0], 5 / 15)
    assert np.isclose(spearman(a, a * 3 + 1)[0], 1.0)  # rank-based: scale does not matter


def test_faithfulness_masks_and_orders():
    from lowbit_lens.faithfulness import auc, cell_orders, square_mask

    maps = np.zeros((2, 7, 7), dtype=np.float32)
    maps[0, 0, 0], maps[0, 6, 6] = 1.0, 0.5  # square 0 first, then square 48
    by_map, rand = cell_orders(maps, np.array([5, 9]), seed=0)
    assert by_map[0, 0] == 0 and by_map[0, 1] == 48
    again = cell_orders(maps, np.array([5, 9]), seed=0)[1]
    assert np.array_equal(rand, again)  # random order is fixed per image
    assert sorted(rand[0]) == list(range(49))
    m = square_mask(by_map[:1], 1, 224, torch.device("cpu"))
    assert m.shape == (1, 1, 224, 224) and m[0, 0, :32, :32].all() and m.sum() == 32 * 32
    assert np.isclose(auc(np.ones((1, 11))), 1.0) and np.isclose(auc(np.zeros((1, 11))), 0.0)
