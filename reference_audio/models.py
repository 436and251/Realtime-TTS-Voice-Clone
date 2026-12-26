from dataclasses import dataclass

@dataclass
class WordStamp:
    start: float
    end: float
    text: str
    probability: float = 1.0

@dataclass
class ClipSpec:
    start: float
    end: float
    text: str
    confidence: float

    @property
    def duration(self) -> float:
        return self.end - self.start

@dataclass(frozen=True)
class AcquiredSource:
    path: str
    label: str
    source_id: str
    original: str
