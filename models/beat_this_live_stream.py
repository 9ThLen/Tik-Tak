"""Beat This! Live as a stateful step: k new spectrogram frames in, k frames of logits out.

The published model (github.com/CPJKU/beat_this_live) is causal end to end —
causal time convolutions, causal sliding-window attention over time — so the
logits it gives for frame t from a whole-file pass depend only on frames <= t.
That makes the whole-file pass the exact reference for a stream, and it is what
the upstream code offers. What it does not offer is a usable stream: its
`emulated_streaming_predict` reruns the 512-frame buffer every frame (281 ms
per 20 ms frame on one laptop core) and does not reproduce the whole-file
logits (beat correlation 0.32), partly because it rotates the frequency
attention by the frame index.

This module is that stream. It carries, between calls:

* the last two input frames of each causal time convolution (stem and the
  three frontend blocks — kernel 3 in time, so two frames of history), and
* the last `W` rotated keys and values of every time-directed attention
  (three partial transformers in the frontend, six transformer layers),

and computes only the new frames. Keys are cached already rotated at their
absolute frame position and queries are rotated at theirs, exactly as the
whole-file pass does, so the rotary angles are the same float32 numbers. The
attention mask is a function of the absolute position of the first new frame
alone (frames arrive contiguously from 0), so no validity state is needed.

Only torch is needed: the architecture is rebuilt here from the checkpoint's
state dict, not imported, because the upstream package installs under the
same name as the offline beat-this the research environment already has.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

HEAD_DIM = 32          # head_dim of every published Beat This! checkpoint
CONV_HISTORY = 2       # kernel 3 in time -> two past frames
BN_EPS = 1e-5          # torch BatchNorm default, what the checkpoint trained with


def load_checkpoint(path: pathlib.Path) -> tuple[dict, dict]:
    """(hyperparameters, state dict without the Lightning "model." prefix).

    weights_only=True: the published checkpoints pickle a PosixPath in their
    training metadata, which is the one non-tensor global allowed through.
    """
    with torch.serialization.safe_globals([(pathlib.PurePosixPath, "pathlib.PosixPath")]):
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    prefix = "model."
    state = {k[len(prefix):]: v for k, v in loaded["state_dict"].items() if k.startswith(prefix)}
    return loaded["hyper_parameters"], state


@dataclass(frozen=True)
class Shape:
    """Static dimensions of one checkpoint, derived from its hyperparameters."""

    spect_dim: int
    stem_dim: int
    transformer_dim: int
    n_layers: int
    window: int                      # sliding-window attention width W
    label_shift: int                 # frames the logits run ahead of their input

    @property
    def blocks(self) -> list[tuple[int, int]]:
        """(channels, frequency bins) entering each of the three frontend blocks."""
        out, channels, freqs = [], self.stem_dim, self.spect_dim // 4
        for _ in range(3):
            out.append((channels, freqs))
            channels, freqs = channels * 2, freqs // 2
        return out

    def state_shapes(self) -> list[tuple[str, tuple[int, ...]]]:
        """Names and shapes of the carried state, in call order."""
        W, d = self.window, HEAD_DIM
        shapes = [("stem_conv", (1, 1, self.spect_dim, CONV_HISTORY))]
        for i, (c, f) in enumerate(self.blocks):
            shapes += [(f"block{i}_k", (f, c // d, W, d)), (f"block{i}_v", (f, c // d, W, d)),
                       (f"block{i}_conv", (1, c, f, CONV_HISTORY))]
        heads = self.transformer_dim // d
        for i in range(self.n_layers):
            shapes += [(f"layer{i}_k", (1, heads, W, d)), (f"layer{i}_v", (1, heads, W, d))]
        return shapes


def shape_of(hyper: dict) -> Shape:
    if not (hyper.get("causal_transformer") and hyper.get("causal_convolution")):
        raise ValueError("not a causal Beat This! Live checkpoint")
    if hyper.get("head_dim", HEAD_DIM) != HEAD_DIM:
        raise ValueError(f"head_dim {hyper['head_dim']} is not {HEAD_DIM}")
    if not (hyper.get("sum_head", True) and hyper.get("partial_transformers", True)):
        raise ValueError("only the published sum-head, partial-transformer layout is supported")
    return Shape(spect_dim=hyper["spect_dim"], stem_dim=hyper["stem_dim"],
                 transformer_dim=hyper["transformer_dim"], n_layers=hyper["n_layers"],
                 window=int(hyper["sw_attention_window_size"]),
                 label_shift=-int(hyper.get("label_shift", 0)))


def _rms_norm(x: Tensor, gamma: Tensor) -> Tensor:
    # The upstream RMSNorm: unit L2 norm along the last axis, times sqrt(size).
    return F.normalize(x, dim=-1) * (x.shape[-1] ** 0.5) * gamma


def _rotate(x: Tensor, angles: Tensor) -> Tensor:
    """rotary_embedding_torch on interleaved pairs: (x0, x1) -> (x0 c - x1 s, x1 c + x0 s).

    `angles` is (n, d/2), one angle per pair; x is (..., n, d).
    """
    cos = angles.cos().repeat_interleave(2, dim=-1)
    sin = angles.sin().repeat_interleave(2, dim=-1)
    pairs = x.unflatten(-1, (-1, 2))
    rotated_half = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return x * cos + rotated_half * sin


class _Attention(nn.Module):
    """One upstream roformer.Attention, unrolled: norm, qkv, rotary, attend, gate, out."""

    def __init__(self, state: dict, prefix: str, freqs: Tensor) -> None:
        super().__init__()
        self.register_buffer("gamma", state[f"{prefix}.norm.gamma"])
        self.register_buffer("qkv", state[f"{prefix}.to_qkv.weight"])
        self.register_buffer("gate_w", state[f"{prefix}.to_gates.weight"])
        self.register_buffer("gate_b", state[f"{prefix}.to_gates.bias"])
        self.register_buffer("out", state[f"{prefix}.to_out.0.weight"])
        self.register_buffer("freqs", freqs)
        self.heads = self.gate_w.shape[0]

    def project(self, x: Tensor, positions: Tensor):
        """x (b, n, c) -> normed x, rotated q and k, and v, each (b, h, n, d)."""
        x = _rms_norm(x, self.gamma)
        b, n, _ = x.shape
        q, k, v = F.linear(x, self.qkv).view(b, n, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        angles = positions.to(self.freqs.dtype)[:, None] * self.freqs[None, :]
        return x, _rotate(q, angles), _rotate(k, angles), v

    def finish(self, x_normed: Tensor, attended: Tensor) -> Tensor:
        gates = F.linear(x_normed, self.gate_w, self.gate_b).sigmoid()     # (b, n, h)
        attended = attended * gates.transpose(1, 2).unsqueeze(-1)         # (b, h, n, d)
        b, h, n, d = attended.shape
        return F.linear(attended.transpose(1, 2).reshape(b, n, h * d), self.out)


def _attend(q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None) -> Tensor:
    scores = (q @ k.transpose(-1, -2)) * (HEAD_DIM ** -0.5)
    if bias is not None:
        scores = scores + bias
    return scores.softmax(dim=-1) @ v


class _FeedForward(nn.Module):
    def __init__(self, state: dict, prefix: str) -> None:
        super().__init__()
        self.register_buffer("gamma", state[f"{prefix}.net.0.gamma"])
        self.register_buffer("w1", state[f"{prefix}.net.1.weight"])
        self.register_buffer("b1", state[f"{prefix}.net.1.bias"])
        self.register_buffer("w2", state[f"{prefix}.net.4.weight"])
        self.register_buffer("b2", state[f"{prefix}.net.4.bias"])

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(F.gelu(F.linear(_rms_norm(x, self.gamma), self.w1, self.b1)), self.w2, self.b2)


class _BatchNorm(nn.Module):
    def __init__(self, state: dict, prefix: str) -> None:
        super().__init__()
        for name in ("weight", "bias", "running_mean", "running_var"):
            self.register_buffer(name, state[f"{prefix}.{name}"])

    def forward(self, x: Tensor) -> Tensor:
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                            False, 0.0, BN_EPS)


class BeatThisLiveStep(nn.Module):
    """forward(spect, position, *state) -> (beat, downbeat, *new_state).

    spect     (1, k, spect_dim) log-mel frames, k >= 1 and k <= window
    position  (1,) int64, the absolute index of spect[:, 0] in the stream
    state     tensors in `Shape.state_shapes()` order; zeros at position 0
    beat, downbeat  (1, k) logits; frame t of these predicts the beat at
              frame t + label_shift (the checkpoint was trained to run ahead)
    """

    def __init__(self, hyper: dict, state: dict) -> None:
        super().__init__()
        self.shape = shape_of(hyper)
        s = state
        self.stem_bn1d = _BatchNorm(s, "frontend.stem.bn1d")
        self.register_buffer("stem_conv", s["frontend.stem.conv2d.conv.weight"])
        self.stem_bn2d = _BatchNorm(s, "frontend.stem.bn2d")

        self.attnF, self.ffF, self.attnT, self.ffT = (nn.ModuleList() for _ in range(4))
        self.block_bn = nn.ModuleList()
        for i in range(3):
            p = f"frontend.blocks.{i}"
            self.attnF.append(_Attention(s, f"{p}.partial.attnF", s[f"{p}.partial.attnF.rotary_embed.freqs"]))
            self.ffF.append(_FeedForward(s, f"{p}.partial.ffF"))
            self.attnT.append(_Attention(s, f"{p}.partial.attnT", s[f"{p}.partial.attnT.rotary_embed.freqs"]))
            self.ffT.append(_FeedForward(s, f"{p}.partial.ffT"))
            self.register_buffer(f"block{i}_conv_w", s[f"{p}.conv2d.conv.weight"])
            self.block_bn.append(_BatchNorm(s, f"{p}.norm"))
        self.register_buffer("frontend_w", s["frontend.linear.weight"])
        self.register_buffer("frontend_b", s["frontend.linear.bias"])

        self.layer_attn, self.layer_ff = nn.ModuleList(), nn.ModuleList()
        for i in range(self.shape.n_layers):
            p = f"transformer_blocks.layers.{i}"
            self.layer_attn.append(_Attention(s, f"{p}.0", s[f"{p}.0.rotary_embed.freqs"]))
            self.layer_ff.append(_FeedForward(s, f"{p}.1"))
        self.register_buffer("final_gamma", s["transformer_blocks.norm.gamma"])
        self.register_buffer("head_w", s["task_heads.beat_downbeat_lin.weight"])
        self.register_buffer("head_b", s["task_heads.beat_downbeat_lin.bias"])

    @classmethod
    def from_checkpoint(cls, path: pathlib.Path) -> "BeatThisLiveStep":
        hyper, state = load_checkpoint(path)
        used = cls(hyper, state)
        unused = set(state) - _consumed_keys(used.shape)
        if unused:
            raise ValueError(f"checkpoint has parameters this step does not use: {sorted(unused)[:5]}")
        return used.eval()

    def initial_state(self) -> list[Tensor]:
        return [torch.zeros(shape) for _, shape in self.shape.state_shapes()]

    def _time_bias(self, k: int, position: Tensor) -> Tensor:
        """Additive mask (k, W + k): cached keys then new keys.

        Query i sits at position P + i and may see keys at P + i - W .. P + i.
        Cache slot j holds the key from position P - W + j: visible when j >= i,
        and real (not the zero start state) when j >= W - P. New key j' is
        visible when j' <= i.
        """
        W = self.shape.window
        i = torch.arange(k)[:, None]
        cached = torch.arange(W)[None, :]
        new = torch.arange(k)[None, :]
        allowed = torch.cat(((cached >= i) & (cached >= W - position), new <= i), dim=1)
        return torch.zeros(allowed.shape).masked_fill(~allowed, float("-inf"))

    def _causal_conv(self, x: Tensor, history: Tensor, weight: Tensor, stride: int):
        joined = torch.cat((history, x), dim=-1)
        return F.conv2d(joined, weight, stride=(stride, 1)), joined[..., -CONV_HISTORY:]

    def forward(self, spect: Tensor, position: Tensor, *state: Tensor):
        state = list(state)
        new_state: list[Tensor] = []
        k = spect.shape[1]
        positions = position + torch.arange(k)
        bias = self._time_bias(k, position)
        W = self.shape.window

        # stem: per-frequency batch norm, causal (4, 3) conv with frequency stride 4
        x = self.stem_bn1d(spect.transpose(1, 2)).unsqueeze(1)          # (1, 1, F, k)
        x, history = self._causal_conv(x, state.pop(0), self.stem_conv, 4)
        new_state.append(history)
        x = F.gelu(self.stem_bn2d(x))                                     # (1, C, F, k)

        for i in range(3):
            _, c, f, _ = x.shape
            # attention across frequency, within each frame: no history, positions 0..F-1
            seq = x[0].permute(2, 1, 0)                                   # (k, F, C)
            normed, q, kk, v = self.attnF[i].project(seq, torch.arange(f))
            seq = seq + self.attnF[i].finish(normed, _attend(q, kk, v, None))
            seq = seq + self.ffF[i](seq)
            # attention across time, within each frequency bin: cached keys and values
            seq = seq.permute(1, 0, 2)                                    # (F, k, C)
            normed, q, kk, v = self.attnT[i].project(seq, positions)
            keys = torch.cat((state.pop(0), kk), dim=2)
            values = torch.cat((state.pop(0), v), dim=2)
            seq = seq + self.attnT[i].finish(normed, _attend(q, keys, values, bias))
            seq = seq + self.ffT[i](seq)
            new_state += [keys[:, :, -W:], values[:, :, -W:]]
            x = seq.permute(2, 0, 1).unsqueeze(0)                         # (1, C, F, k)
            x, history = self._causal_conv(x, state.pop(0), getattr(self, f"block{i}_conv_w"), 2)
            new_state.append(history)
            x = F.gelu(self.block_bn[i](x))

        # "b c f t -> b t (c f)", then the projection to the transformer width
        x = x.permute(0, 3, 1, 2).flatten(2)
        x = F.linear(x, self.frontend_w, self.frontend_b)                # (1, k, D)

        for attn, ff in zip(self.layer_attn, self.layer_ff):
            normed, q, kk, v = attn.project(x, positions)
            keys = torch.cat((state.pop(0), kk), dim=2)
            values = torch.cat((state.pop(0), v), dim=2)
            x = x + attn.finish(normed, _attend(q, keys, values, bias))
            x = x + ff(x)
            new_state += [keys[:, :, -W:], values[:, :, -W:]]

        logits = F.linear(_rms_norm(x, self.final_gamma), self.head_w, self.head_b)
        downbeat = logits[..., 1]
        beat = logits[..., 0] + downbeat                                  # the upstream SumHead
        return (beat, downbeat, *new_state)


def _consumed_keys(shape: Shape) -> set[str]:
    keys = set()
    bn = ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")
    keys |= {f"frontend.stem.bn1d.{n}" for n in bn} | {f"frontend.stem.bn2d.{n}" for n in bn}
    keys.add("frontend.stem.conv2d.conv.weight")

    def attention(p):
        return {f"{p}.{n}" for n in ("norm.gamma", "to_qkv.weight", "to_gates.weight",
                                     "to_gates.bias", "to_out.0.weight", "rotary_embed.freqs")}

    def ff(p):
        return {f"{p}.net.{n}" for n in ("0.gamma", "1.weight", "1.bias", "4.weight", "4.bias")}

    for i in range(3):
        p = f"frontend.blocks.{i}"
        keys |= attention(f"{p}.partial.attnF") | attention(f"{p}.partial.attnT")
        keys |= ff(f"{p}.partial.ffF") | ff(f"{p}.partial.ffT")
        keys |= {f"{p}.conv2d.conv.weight"} | {f"{p}.norm.{n}" for n in bn}
    keys |= {"frontend.linear.weight", "frontend.linear.bias"}
    for i in range(shape.n_layers):
        p = f"transformer_blocks.layers.{i}"
        keys |= attention(f"{p}.0") | ff(f"{p}.1")
    keys |= {"transformer_blocks.norm.gamma", "task_heads.beat_downbeat_lin.weight",
             "task_heads.beat_downbeat_lin.bias"}
    return keys


@torch.inference_mode()
def stream(step: nn.Module, spect: Tensor, chunk: int = 1) -> tuple[Tensor, Tensor]:
    """Run a whole (T, spect_dim) spectrogram through the step `chunk` frames at a time."""
    state = step.initial_state()
    beats, downbeats = [], []
    for start in range(0, spect.shape[0], chunk):
        piece = spect[start:start + chunk][None]
        beat, downbeat, *state = step(piece, torch.tensor([start]), *state)
        beats.append(beat[0])
        downbeats.append(downbeat[0])
    return torch.cat(beats), torch.cat(downbeats)


def receptive_field_frames(shape: Shape) -> int:
    """How far back a logit can see: W per time-attention layer plus two per causal conv."""
    return (3 + shape.n_layers) * shape.window + 4 * CONV_HISTORY

