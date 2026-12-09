"""The mobile preflight's counts, held to a network whose answer is known.

BeatNet's arithmetic is written out in core/src/ml/beatnet.hpp and pinned by
test_export_beatnet.py: 402,325 parameters and, per frame, a 10-tap
convolution into 2 x 263, a 262 -> 150 linear, two LSTM(150) layers and a
150 -> 3 output -- 405,010 multiply-accumulates. A module of the same shapes,
exported to ONNX, must come back with exactly those numbers, or the counter is
wrong in a way no real model would reveal.

Skipped without torch, onnx and onnxruntime, none of which the core or the
research harness needs.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

PREFLIGHT_PY = pathlib.Path(__file__).resolve().parents[2] / "models" / "mobile_preflight.py"

spec = importlib.util.spec_from_file_location("mobile_preflight", PREFLIGHT_PY)
mobile_preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mobile_preflight)

FRAMES = 50


class BeatNetShaped(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv1d(1, 2, 10)
        self.pool = torch.nn.MaxPool1d(2)
        self.linear0 = torch.nn.Linear(262, 150)
        self.lstm = torch.nn.LSTM(150, 150, num_layers=2)
        self.out = torch.nn.Linear(150, 3)

    def forward(self, x):  # (frames, 272)
        h = self.pool(self.conv(x.unsqueeze(1))).flatten(1)
        h, _ = self.lstm(self.linear0(h).unsqueeze(1))
        return torch.softmax(self.out(h.squeeze(1)), dim=-1)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    path = tmp_path_factory.mktemp("preflight") / "beatnet_shaped.onnx"
    torch.onnx.export(BeatNetShaped().eval(), torch.zeros(FRAMES, 272),
                      str(path), input_names=["features"],
                      dynamic_axes={"features": {0: "frames"}},
                      opset_version=17, dynamo=False)
    return mobile_preflight.preflight(path, [FRAMES, 272])


def test_parameters_match_the_published_beatnet(report):
    assert report["parameters"] == 402325


def test_macs_per_frame_match_the_core_arithmetic(report):
    assert report["macs"] == 405010 * FRAMES
    assert report["macs_uncounted_ops"] == []


def test_every_execution_provider_is_reported(report):
    providers = report["execution_providers"]
    assert set(providers) == {"nnapi", "coreml_neuralnetwork",
                              "coreml_mlprogram"}
    for info in providers.values():
        assert 0 <= info["supported_nodes"] <= info["nodes"]
        assert info["suitability"] in {"YES", "MAYBE", "NO"}


def test_the_input_shape_is_fixed_before_counting(report):
    assert report["inputs"] == [{"name": "features", "shape": [FRAMES, 272], "given": True}]
    assert report["dynamic_values"] == 0
    assert report["macs_unshaped_nodes"] == []


# A streaming step: a chunk of new frames on a symbolic axis beside a state
# whose shape is already fixed, as in the Beat This! Live step. The weight
# product and the attention-like product of two activations are both counted.
CHUNK, HISTORY, WIDTH, OUT = 4, 6, 8, 3


class StepShaped(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(WIDTH, OUT, bias=False)

    def forward(self, x, state):  # x (1, frames, WIDTH), state (1, HISTORY, WIDTH)
        both = torch.cat([state, x], dim=1)
        scores = x @ both.transpose(1, 2)
        return self.proj(both), scores, both[:, -HISTORY:]


@pytest.fixture(scope="module")
def step_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("preflight") / "step_shaped.onnx"
    torch.onnx.export(StepShaped().eval(),
                      (torch.zeros(1, CHUNK, WIDTH), torch.zeros(1, HISTORY, WIDTH)),
                      str(path), input_names=["x", "state"],
                      dynamic_axes={"x": {1: "frames"}}, opset_version=17, dynamo=False)
    return path


def test_a_step_names_its_symbolic_input_and_keeps_the_fixed_one(step_path):
    report = mobile_preflight.preflight(step_path, {"x": [1, CHUNK, WIDTH]})
    assert report["inputs"] == [
        {"name": "x", "shape": [1, CHUNK, WIDTH], "given": True},
        {"name": "state", "shape": [1, HISTORY, WIDTH], "given": False},
    ]
    rows = CHUNK + HISTORY
    assert report["macs"] == rows * WIDTH * OUT + CHUNK * rows * WIDTH
    assert report["macs_unshaped_nodes"] == []
    assert report["dynamic_values"] == 0


def test_a_step_refuses_a_bare_shape_or_an_input_left_symbolic(step_path):
    with pytest.raises(ValueError, match="name the one to fix"):
        mobile_preflight.preflight(step_path, [1, CHUNK, WIDTH])
    with pytest.raises(ValueError, match="still symbolic"):
        mobile_preflight.preflight(step_path, {"state": [1, HISTORY, WIDTH]})
    with pytest.raises(ValueError, match="no graph input named"):
        mobile_preflight.preflight(step_path, {"spect": [1, CHUNK, WIDTH]})
