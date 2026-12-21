import pytest

import fraud_detection


def test_package_imports() -> None:
    assert fraud_detection.__version__ == "0.1.0"


def test_device_selection_falls_back_cleanly() -> None:
    torch = pytest.importorskip("torch")
    from fraud_detection.common.device import get_device, seed_everything

    seed_everything(42)
    device = get_device()
    assert device.type in {"cuda", "cpu"}
    x = torch.ones(3, device=device)
    assert float(x.sum().item()) == 3.0
