from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import torch
from torch import Tensor

FP32_BYTES = 4
SCALE_BYTES = 4
ZERO_POINT_BYTES = 4
SHAPE_METADATA_BYTES = 8


@dataclass
class Payload:
    shape: torch.Size
    numel: int
    nbytes: int
    data: Dict[str, Tensor] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)


def index_width(numel: int) -> int:
    if numel <= 2**16:
        return 2
    if numel <= 2**32:
        return 4
    return 8


class Compressor(ABC):
    name = "compressor"
    label = "Compressor"

    @abstractmethod
    def encode(self, tensor: Tensor) -> Payload:
        raise NotImplementedError

    @abstractmethod
    def decode(self, payload: Payload) -> Tensor:
        raise NotImplementedError

    def theoretical_ratio(self, numel: int) -> float:
        return 1.0

    def roundtrip(self, tensor: Tensor) -> Tuple[Tensor, int]:
        payload = self.encode(tensor)
        return self.decode(payload), payload.nbytes


class IdentityCompressor(Compressor):
    name = "identity"
    label = "No compression (FP32)"

    def encode(self, tensor: Tensor) -> Payload:
        return Payload(
            shape=tensor.shape,
            numel=tensor.numel(),
            nbytes=tensor.numel() * FP32_BYTES,
            data={"values": tensor.detach().clone()},
        )

    def decode(self, payload: Payload) -> Tensor:
        return payload.data["values"]


class UniformQuantizer(Compressor):
    name = "quantize"

    def __init__(self, bits: int = 8, stochastic: bool = False) -> None:
        if not 1 <= bits <= 16:
            raise ValueError(f"bits must be in [1, 16], got {bits}")
        self.bits = bits
        self.stochastic = stochastic
        self.qmax = 2**bits - 1
        rounding = "stochastic" if stochastic else "nearest"
        self.label = f"Uniform quantization {bits}-bit ({rounding})"

    def encode(self, tensor: Tensor) -> Payload:
        flat = tensor.detach().flatten()
        lo = flat.min()
        hi = flat.max()
        span = hi - lo
        wide = span > 0

        safe_span = torch.where(wide, span, torch.ones_like(span))
        scale = safe_span / self.qmax
        zero_point = torch.clamp(torch.round(-lo / scale), 0, self.qmax)

        scaled = flat / scale + zero_point
        if self.stochastic:
            levels = torch.floor(scaled + torch.rand_like(scaled))
        else:
            levels = torch.round(scaled)
        levels = torch.clamp(levels, 0, self.qmax)

        scale = torch.where(wide, scale, lo)
        zero_point = torch.where(wide, zero_point, torch.zeros_like(zero_point))
        levels = torch.where(wide, levels, torch.ones_like(levels))

        container = torch.uint8 if self.bits <= 8 else torch.int32
        payload_bytes = (
            math.ceil(flat.numel() * self.bits / 8) + SCALE_BYTES + ZERO_POINT_BYTES
        )
        return Payload(
            shape=tensor.shape,
            numel=flat.numel(),
            nbytes=payload_bytes,
            data={"levels": levels.to(container)},
            meta={"scale": scale, "zero_point": zero_point},
        )

    def decode(self, payload: Payload) -> Tensor:
        levels = payload.data["levels"].float()
        scale = payload.meta["scale"]
        zero_point = payload.meta["zero_point"]
        return ((levels - zero_point) * scale).reshape(payload.shape)

    def theoretical_ratio(self, numel: int) -> float:
        compressed = math.ceil(numel * self.bits / 8) + SCALE_BYTES + ZERO_POINT_BYTES
        return numel * FP32_BYTES / compressed


class TopKCompressor(Compressor):
    name = "topk"

    def __init__(self, ratio: float = 0.1) -> None:
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"ratio must be in (0, 1], got {ratio}")
        self.ratio = ratio
        self.label = f"Top-K sparsification (k={ratio:.1%})"

    def _select(self, flat: Tensor, k: int) -> Tensor:
        return flat.abs().topk(k, sorted=False).indices

    def encode(self, tensor: Tensor) -> Payload:
        flat = tensor.detach().flatten()
        numel = flat.numel()
        k = max(1, round(numel * self.ratio))
        indices = self._select(flat, k)
        values = flat[indices]
        payload_bytes = (
            k * FP32_BYTES + k * index_width(numel) + SHAPE_METADATA_BYTES
        )
        return Payload(
            shape=tensor.shape,
            numel=numel,
            nbytes=payload_bytes,
            data={"values": values.clone(), "indices": indices.clone()},
            meta={"k": float(k)},
        )

    def decode(self, payload: Payload) -> Tensor:
        values = payload.data["values"]
        indices = payload.data["indices"]
        dense = torch.zeros(
            payload.numel, dtype=values.dtype, device=values.device
        )
        dense[indices] = values
        return dense.reshape(payload.shape)

    def theoretical_ratio(self, numel: int) -> float:
        k = max(1, round(numel * self.ratio))
        compressed = k * FP32_BYTES + k * index_width(numel) + SHAPE_METADATA_BYTES
        return numel * FP32_BYTES / compressed


class RandomKCompressor(TopKCompressor):
    name = "randomk"

    def __init__(self, ratio: float = 0.1) -> None:
        super().__init__(ratio)
        self.label = f"Random-K sparsification (k={ratio:.1%})"

    def _select(self, flat: Tensor, k: int) -> Tensor:
        return torch.randperm(flat.numel(), device=flat.device)[:k]


class SignCompressor(Compressor):
    name = "sign"
    label = "Scaled sign (1-bit)"

    def encode(self, tensor: Tensor) -> Payload:
        flat = tensor.detach().flatten()
        payload_bytes = math.ceil(flat.numel() / 8) + SCALE_BYTES
        return Payload(
            shape=tensor.shape,
            numel=flat.numel(),
            nbytes=payload_bytes,
            data={"signs": flat >= 0},
            meta={"scale": flat.abs().mean()},
        )

    def decode(self, payload: Payload) -> Tensor:
        bits = payload.data["signs"]
        scale = payload.meta["scale"]
        signs = torch.where(bits, scale, -scale)
        return signs.reshape(payload.shape).float()

    def theoretical_ratio(self, numel: int) -> float:
        compressed = math.ceil(numel / 8) + SCALE_BYTES
        return numel * FP32_BYTES / compressed


class WorkerCompressor:
    def __init__(self, compressor: Compressor, error_feedback: bool = True) -> None:
        self.compressor = compressor
        self.error_feedback = error_feedback
        self.memory: Dict[int, Tensor] = {}

    def process(self, index: int, tensor: Tensor) -> Tuple[Tensor, int]:
        if self.error_feedback:
            residual = self.memory.get(index)
            corrected = tensor if residual is None else tensor + residual
        else:
            corrected = tensor

        payload = self.compressor.encode(corrected)
        decoded = self.compressor.decode(payload)

        if self.error_feedback:
            self.memory[index] = corrected - decoded

        return decoded, payload.nbytes

    def reset(self) -> None:
        self.memory.clear()


def build_compressor(spec: str) -> Compressor:
    parts = [p.strip() for p in spec.lower().split(":") if p.strip()]
    if not parts:
        raise ValueError("empty compressor spec")

    kind = parts[0]
    if kind in ("identity", "none", "fp32"):
        return IdentityCompressor()
    if kind in ("quantize", "quant"):
        bits = int(parts[1]) if len(parts) > 1 else 8
        stochastic = len(parts) > 2 and parts[2] in ("stochastic", "sr")
        return UniformQuantizer(bits=bits, stochastic=stochastic)
    if kind == "topk":
        ratio = float(parts[1]) if len(parts) > 1 else 0.1
        return TopKCompressor(ratio=ratio)
    if kind in ("randomk", "randk"):
        ratio = float(parts[1]) if len(parts) > 1 else 0.1
        return RandomKCompressor(ratio=ratio)
    if kind in ("sign", "signsgd"):
        return SignCompressor()

    raise ValueError(f"unknown compressor spec: {spec!r}")
