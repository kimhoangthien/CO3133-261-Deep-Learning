"""Review checks for the A3 fusion heads (A3-ANTOINE-01 and A3-ANTOINE-02)."""
import copy
import pytest
import torch
from torch import nn
from src.core.config import load_config
from src.models.a3.concat_fusion import ConcatFusion
from src.models.a3.gated_fusion import GatedFusion

FUSIONS = [ConcatFusion, GatedFusion]


def train(model, image, text, labels, steps=300):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(image, text), labels)
        loss.backward()
        optimizer.step()
    return (model(image, text).argmax(1) == labels).float().mean().item()


def gate_values(model, image, text):
    captured = []
    handle = model.gate.register_forward_hook(lambda *args: captured.append(args[2].sigmoid()))
    with torch.no_grad():
        model(image, text)
    handle.remove()
    return captured[0]


def test_fusion_configs_differ_only_by_fusion_mode():
    # The concat/gated comparison is only controlled if nothing else changes.
    concat, gated = (load_config(f"configs/a3/{name}_fusion.yaml") for name in ("concat", "gated"))
    assert (concat["model"].pop("name"), gated["model"].pop("name")) == ("concat", "gated")
    assert concat.pop("experiment_name") != gated.pop("experiment_name")
    assert concat == gated


@pytest.mark.parametrize("cls", FUSIONS)
def test_both_modalities_receive_gradients(cls):
    torch.manual_seed(0)
    image, text = torch.randn(4, 6, requires_grad=True), torch.randn(4, 5, requires_grad=True)
    nn.functional.cross_entropy(cls(6, 5, 8, 7)(image, text), torch.tensor([0, 1, 2, 3])).backward()
    assert image.grad.abs().sum(1).min() > 0
    assert text.grad.abs().sum(1).min() > 0


@pytest.mark.parametrize("cls", FUSIONS)
def test_single_sample_matches_batched_output(cls):
    torch.manual_seed(0)
    model, image, text = cls(6, 5, 8, 7), torch.randn(4, 6), torch.randn(4, 5)
    single = torch.cat([model(image[i:i + 1], text[i:i + 1]) for i in range(4)])
    assert torch.allclose(single, model(image, text), atol=1e-6)


@pytest.mark.parametrize("cls", FUSIONS)
def test_large_embeddings_stay_finite(cls):
    torch.manual_seed(0)
    model = cls(6, 5, 8, 7)
    loss = nn.functional.cross_entropy(model(1e4 * torch.randn(4, 6), 1e4 * torch.randn(4, 5)),
                                       torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("cls", FUSIONS)
def test_fusion_learns_a_label_neither_modality_contains(cls):
    # XOR: each modality alone is at chance, so success proves both are combined.
    torch.manual_seed(0)
    bits = torch.randint(0, 2, (256, 2))
    signs = 2.0 * bits - 1
    image = signs[:, :1] + 0.1 * torch.randn(256, 6)
    text = signs[:, 1:] + 0.1 * torch.randn(256, 5)
    assert train(cls(6, 5, 16, 2), image, text, bits[:, 0] ^ bits[:, 1]) > 0.95


def test_gate_prefers_the_reliable_modality():
    torch.manual_seed(0)
    labels = torch.randint(0, 4, (512,))
    image_is_reliable = torch.rand(512) < 0.5
    signal, noise = 3 * torch.eye(4)[labels], 3 * torch.eye(4)[torch.randint(0, 4, (512,))]
    flag = image_is_reliable.float().unsqueeze(1)
    # One extra channel tells the model whether this modality can be trusted.
    image = torch.cat([flag * signal + (1 - flag) * noise, flag], 1)
    text = torch.cat([(1 - flag) * signal + flag * noise, 1 - flag], 1)
    model = GatedFusion(5, 5, 16, 4)
    assert train(model, image, text, labels) > 0.95
    gate = gate_values(model, image, text).mean(1)
    assert ((gate >= 0) & (gate <= 1)).all()
    assert gate[image_is_reliable].mean() > gate[~image_is_reliable].mean() + 0.1
