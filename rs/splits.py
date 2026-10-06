"""Member / non-member day splits for the privacy attack.

The membership-inference test asks whether an attacker can tell days the model
trained on from days it never saw. That question only means something if the
two groups are genuinely separable in the first place:

* **Internally non-overlapping.** Training windows overlap by design — it is a
  legitimate way to get more samples out of limited history. But if the windows
  inside the member set overlap each other, a "day" is no longer a unit that
  was either in or out, and the attack's own labels stop being clean.

* **Separated by a buffer.** Adjacent days share most of their context. A
  member day sitting next to a non-member day leaks into it, and the attack
  then measures calendar proximity rather than memorisation.

Both sets come out of here as blocks of consecutive session days, with a gap
between every block.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Optional

import numpy as np


@dataclass
class Split:
    """The outcome of one split, with enough detail to defend it."""
    member_blocks: list
    nonmember_blocks: list
    dropped_days: list
    window_days: int
    gap_days: int

    @property
    def member_days(self) -> list:
        return [d for block in self.member_blocks for d in block]

    @property
    def nonmember_days(self) -> list:
        return [d for block in self.nonmember_blocks for d in block]

    def summary(self) -> dict:
        return {
            "member_blocks": len(self.member_blocks),
            "member_days": len(self.member_days),
            "nonmember_blocks": len(self.nonmember_blocks),
            "nonmember_days": len(self.nonmember_days),
            "dropped_days": len(self.dropped_days),
            "window_days": self.window_days,
            "gap_days": self.gap_days,
        }

    def check(self) -> None:
        """Raise if the two sets ever touch. Cheap insurance before training."""
        member = set(self.member_days)
        nonmember = set(self.nonmember_days)
        overlap = member & nonmember
        if overlap:
            raise ValueError(f"member and non-member sets share {len(overlap)} days")


def split_days(days: Iterable[date], window_days: int = 5, gap_days: int = 2,
               member_fraction: float = 0.6, seed: Optional[int] = 7) -> Split:
    """Chop a session calendar into blocks and assign them to the two sets.

    Blocks are `window_days` long with `gap_days` discarded between them, so no
    training window can straddle the boundary. Assignment is random rather than
    chronological — split by date and the attack could separate the groups on a
    volatility regime instead of on memorisation.
    """
    days = sorted(set(days))
    if window_days < 1:
        raise ValueError("window_days must be at least 1")
    if gap_days < 0:
        raise ValueError("gap_days cannot be negative")
    if not 0.0 < member_fraction < 1.0:
        raise ValueError("member_fraction must be strictly between 0 and 1")

    blocks: list = []
    dropped: list = []
    i = 0
    while i + window_days <= len(days):
        blocks.append(days[i:i + window_days])
        dropped.extend(days[i + window_days:i + window_days + gap_days])
        i += window_days + gap_days
    dropped.extend(days[i:])

    if len(blocks) < 2:
        raise ValueError(
            f"only {len(blocks)} block(s) available from {len(days)} days — "
            "shorten window_days or gap_days"
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    n_member = max(1, min(len(blocks) - 1, int(round(len(blocks) * member_fraction))))
    member_idx = sorted(order[:n_member].tolist())
    nonmember_idx = sorted(order[n_member:].tolist())

    split = Split(
        member_blocks=[blocks[i] for i in member_idx],
        nonmember_blocks=[blocks[i] for i in nonmember_idx],
        dropped_days=sorted(dropped),
        window_days=window_days,
        gap_days=gap_days,
    )
    split.check()
    return split
