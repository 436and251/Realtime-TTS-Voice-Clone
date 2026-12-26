from dataclasses import dataclass


@dataclass
class SegmentConfig:
    target_min: float = 4.0
    target_max: float = 8.0
    hard_min: float = 3.0
    hard_max: float = 12.0
    silence_break: float = 0.7
    pad_before: float = 0.15
    pad_after: float = 0.20
