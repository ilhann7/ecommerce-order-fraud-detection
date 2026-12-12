from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import yaml


def _to_date(v) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v))


@dataclass
class SimConfig:
    seed: int
    periods: dict[str, tuple[date, date]]
    scenario_windows: dict[str, list[tuple[date, date]]]
    daily_rates: dict[str, float]
    hn_share: float

    def period_of(self, ts) -> str | None:
        d = pd.Timestamp(ts).date()
        for name, (start, end) in self.periods.items():
            if start <= d <= end:
                return name
        return None

    @property
    def start(self) -> date:
        return min(s for s, _ in self.periods.values())

    @property
    def end(self) -> date:
        return max(e for _, e in self.periods.values())


def load_config(path: Path) -> SimConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SimConfig(
        seed=int(raw["seed"]),
        periods={k: (_to_date(a), _to_date(b)) for k, (a, b) in raw["periods"].items()},
        scenario_windows={k: [(_to_date(a), _to_date(b)) for a, b in v] for k, v in raw["scenario_windows"].items()},
        daily_rates={k: float(v) for k, v in raw["daily_rates"].items()},
        hn_share=float(raw["hn_share"]),
    )
