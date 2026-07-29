from __future__ import annotations

from dataclasses import dataclass

BITS_PER_BYTE = 8
BYTES_PER_MB = 1024 * 1024


@dataclass
class CommunicationLedger:
    uplink_bytes: int = 0
    downlink_bytes: int = 0
    uncompressed_uplink_bytes: int = 0

    def record_uplink(self, nbytes: int, reference_nbytes: int) -> None:
        self.uplink_bytes += nbytes
        self.uncompressed_uplink_bytes += reference_nbytes

    def record_downlink(self, nbytes: int) -> None:
        self.downlink_bytes += nbytes

    @property
    def uplink_mb(self) -> float:
        return self.uplink_bytes / BYTES_PER_MB

    @property
    def downlink_mb(self) -> float:
        return self.downlink_bytes / BYTES_PER_MB

    @property
    def uncompressed_uplink_mb(self) -> float:
        return self.uncompressed_uplink_bytes / BYTES_PER_MB

    @property
    def total_mb(self) -> float:
        return (self.uplink_bytes + self.downlink_bytes) / BYTES_PER_MB

    @property
    def compression_ratio(self) -> float:
        if self.uplink_bytes == 0:
            return 1.0
        return self.uncompressed_uplink_bytes / self.uplink_bytes

    def merge(self, other: "CommunicationLedger") -> None:
        self.uplink_bytes += other.uplink_bytes
        self.downlink_bytes += other.downlink_bytes
        self.uncompressed_uplink_bytes += other.uncompressed_uplink_bytes


def transfer_seconds(nbytes: float, bandwidth_mbps: float) -> float:
    if bandwidth_mbps <= 0:
        raise ValueError("bandwidth_mbps must be positive")
    return (nbytes * BITS_PER_BYTE) / (bandwidth_mbps * 1e6)


def projected_wall_clock(
    compute_seconds: float,
    uplink_bytes: float,
    downlink_bytes: float,
    bandwidth_mbps: float,
) -> float:
    return (
        compute_seconds
        + transfer_seconds(uplink_bytes, bandwidth_mbps)
        + transfer_seconds(downlink_bytes, bandwidth_mbps)
    )
