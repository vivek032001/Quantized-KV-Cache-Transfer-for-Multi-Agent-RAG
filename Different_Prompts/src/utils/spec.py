"""Pure-python spec parsing helpers (no torch import — locally testable)."""
from typing import List, Optional, Union


def parse_layer_spec(spec: Union[str, List[int], None], n_layers: int) -> Optional[List[int]]:
    """Parse a layer-selection spec into a sorted list of layer indices.

    Accepts:
      None or "all"        -> None (meaning: every layer)
      "0-7"                -> [0, 1, ..., 7]   (inclusive range)
      "0-7,15,20-23"       -> combined ranges and singletons
      [0, 5, 6]            -> validated pass-through

    Raises ValueError on malformed specs or out-of-range indices so a typo in
    a sweep script fails at launch, not after a night of GPU time.
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        s = spec.strip().lower()
        if s in {"", "all"}:
            return None
        layers = set()
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo > hi:
                    raise ValueError(f"bad layer range {part!r}: start > end")
                layers.update(range(lo, hi + 1))
            else:
                layers.add(int(part))
    else:
        layers = set(int(x) for x in spec)

    if not layers:
        return None
    bad = [i for i in layers if i < 0 or i >= n_layers]
    if bad:
        raise ValueError(f"layer indices {sorted(bad)} out of range for model with {n_layers} layers")
    return sorted(layers)


def layer_spec_tag(spec: Union[str, None]) -> str:
    """Filename-safe tag for a layer spec ('' when all layers)."""
    if spec is None:
        return ""
    s = str(spec).strip().lower()
    if s in {"", "all"}:
        return ""
    return "_L" + s.replace(",", "+").replace(" ", "")
