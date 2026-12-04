from dataclasses import dataclass, field


@dataclass
class Request:
    id: str
    prompt: tuple[int, ...]
    max_new: int
    arrival: float = 0.0  # seconds on the replay clock
    output: list[int] = field(default_factory=list, init=False)
    times: list[float] = field(default_factory=list, init=False)
    pages: list[int] = field(default_factory=list, init=False)
    cached: int = field(default=0, init=False)
    admitted: float | None = field(default=None, init=False)
    status: str = field(default="new", init=False)
    error: str | None = field(default=None, init=False)

