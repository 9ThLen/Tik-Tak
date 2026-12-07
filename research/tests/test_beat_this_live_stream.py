"""The Beat This! Live streaming step's bookkeeping, on random weights.

Identity with the published model is a registered run against the upstream
code (research/eval/PREREGISTERED_beat_this_live_stream_parity.md) and needs
the checkpoint and the upstream tree. What can be held here without either is
the part that is easy to break and silent when broken: the mask and the caches.
A stream fed one frame at a time and the same stream fed in larger chunks
compute the same function only if every cached key sits where the mask thinks
it does, eviction drops the right frame, and the zero start state is never
attended to. With a window of 8 the 40-frame stream evicts many times.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

MODELS = pathlib.Path(__file__).resolve().parents[2] / "models"
sys.path.insert(0, str(MODELS))

from beat_this_live_stream import (  # noqa: E402
    HEAD_DIM, BeatThisLiveStep, _consumed_keys, shape_of, stream,
)

WINDOW = 8
FRAMES = 40


def _hyper(window: int = WINDOW) -> dict:
    return {"spect_dim": 128, "stem_dim": 32, "transformer_dim": 64, "n_layers": 2,
            "head_dim": HEAD_DIM, "ff_mult": 4, "sum_head": True, "partial_transformers": True,
            "causal_transformer": True, "causal_convolution": True,
            "sw_attention_window_size": window, "label_shift": -1}


def _random_state(hyper: dict, seed: int = 0) -> dict:
    """A state dict with the published layout's keys and shapes, random values."""
    g = torch.Generator().manual_seed(seed)
    shape = shape_of(hyper)
    freqs = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
    state = {}

    def rand(*size, scale=0.2):
        return torch.randn(*size, generator=g) * scale

    def batch_norm(prefix, n):
        state.update({f"{prefix}.weight": 1 + rand(n, scale=0.1), f"{prefix}.bias": rand(n, scale=0.1),
                      f"{prefix}.running_mean": rand(n, scale=0.1),
                      f"{prefix}.running_var": 1 + rand(n, scale=0.1).abs(),
                      f"{prefix}.num_batches_tracked": torch.tensor(1)})

    def attention(prefix, c):
        state.update({f"{prefix}.norm.gamma": 1 + rand(c, scale=0.1),
                      f"{prefix}.to_qkv.weight": rand(3 * c, c),
                      f"{prefix}.to_gates.weight": rand(c // HEAD_DIM, c),
                      f"{prefix}.to_gates.bias": rand(c // HEAD_DIM),
                      f"{prefix}.to_out.0.weight": rand(c, c),
                      f"{prefix}.rotary_embed.freqs": freqs.clone()})

    def feed_forward(prefix, c, mult=4):
        state.update({f"{prefix}.net.0.gamma": 1 + rand(c, scale=0.1),
                      f"{prefix}.net.1.weight": rand(mult * c, c), f"{prefix}.net.1.bias": rand(mult * c),
                      f"{prefix}.net.4.weight": rand(c, mult * c), f"{prefix}.net.4.bias": rand(c)})

    batch_norm("frontend.stem.bn1d", shape.spect_dim)
    state["frontend.stem.conv2d.conv.weight"] = rand(shape.stem_dim, 1, 4, 3)
    batch_norm("frontend.stem.bn2d", shape.stem_dim)
    for i, (c, _) in enumerate(shape.blocks):
        p = f"frontend.blocks.{i}"
        attention(f"{p}.partial.attnF", c)
        feed_forward(f"{p}.partial.ffF", c)
        attention(f"{p}.partial.attnT", c)
        feed_forward(f"{p}.partial.ffT", c)
        state[f"{p}.conv2d.conv.weight"] = rand(2 * c, c, 2, 3)
        batch_norm(f"{p}.norm", 2 * c)
    channels, freqs_out = shape.blocks[-1][0] * 2, shape.blocks[-1][1] // 2
    state["frontend.linear.weight"] = rand(shape.transformer_dim, channels * freqs_out, scale=0.05)
    state["frontend.linear.bias"] = rand(shape.transformer_dim)
    for i in range(shape.n_layers):
        attention(f"transformer_blocks.layers.{i}.0", shape.transformer_dim)
        feed_forward(f"transformer_blocks.layers.{i}.1", shape.transformer_dim)
    state["transformer_blocks.norm.gamma"] = 1 + rand(shape.transformer_dim, scale=0.1)
    state["task_heads.beat_downbeat_lin.weight"] = rand(2, shape.transformer_dim)
    state["task_heads.beat_downbeat_lin.bias"] = rand(2)
    assert set(state) == _consumed_keys(shape)
    return state


@pytest.fixture(scope="module")
def step():
    hyper = _hyper()
    return BeatThisLiveStep(hyper, _random_state(hyper)).eval()


@pytest.fixture(scope="module")
def spectrogram():
    return torch.randn(FRAMES, 128, generator=torch.Generator().manual_seed(1)).abs()


@pytest.mark.parametrize("chunk", [2, 5, WINDOW])
def test_chunking_does_not_change_the_logits(step, spectrogram, chunk):
    one_beat, one_down = stream(step, spectrogram, 1)
    beat, down = stream(step, spectrogram, chunk)
    assert beat.shape == one_beat.shape == (FRAMES,)
    torch.testing.assert_close(beat, one_beat, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(down, one_down, atol=1e-5, rtol=1e-5)


def test_the_logits_depend_on_the_past_and_not_on_the_future(step, spectrogram):
    beat, _ = stream(step, spectrogram, 1)
    changed = spectrogram.clone()
    changed[30:] += 1.0
    later, _ = stream(step, changed, 1)
    torch.testing.assert_close(later[:30], beat[:30])          # nothing leaks backwards
    assert not torch.allclose(later[30:], beat[30:])           # and the change is seen


def test_a_frame_beyond_the_receptive_field_has_no_influence(spectrogram):
    # A window of 2 keeps the receptive field short enough to step past in 40
    # frames: 5 time-attention layers of 2, plus 2 per causal convolution (4).
    hyper = _hyper(window=2)
    small = BeatThisLiveStep(hyper, _random_state(hyper)).eval()
    reach = 5 * 2 + 4 * 2
    beat, _ = stream(small, spectrogram, 1)
    changed = spectrogram.clone()
    changed[3] += 5.0
    later, _ = stream(small, changed, 1)
    torch.testing.assert_close(later[3 + reach + 1:], beat[3 + reach + 1:])
    assert not torch.allclose(later[3:3 + reach + 1], beat[3:3 + reach + 1])


def test_an_unused_checkpoint_parameter_is_refused(tmp_path):
    hyper = _hyper()
    state = _random_state(hyper)
    state["frontend.unexpected.weight"] = torch.zeros(1)
    path = tmp_path / "live.ckpt"
    torch.save({"hyper_parameters": hyper,
                "state_dict": {f"model.{k}": v for k, v in state.items()}}, path)
    with pytest.raises(ValueError, match="does not use"):
        BeatThisLiveStep.from_checkpoint(path)


def test_a_non_causal_checkpoint_is_refused():
    hyper = dict(_hyper(), causal_transformer=False)
    with pytest.raises(ValueError, match="causal"):
        shape_of(hyper)
