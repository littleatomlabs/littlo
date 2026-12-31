"""raw.py — E22-A raw 3-shot arm for the new bases (phi4): oi.e21.raw_3shot UNCHANGED with the base list widened.
prereg/E22-fatura2-swap-replication.yaml arms <x>-raw-3shot ("E21 raw-3shot arm unchanged").

Why a wrapper: raw_3shot reads its base choices (E21_BASES) and the model/revision table (oi.datalayer.infer_d.BASES)
at call time, so adding the two E22 bases for this process only runs the identical protocol (E19 3-shot prompt, shots
from the train export, dev only, greedy, E19 limits) without editing E21 or datalayer code.
Usage (host, ~/oi/code): python -m oi.e22.raw <run_tag> <phi4> <usd_per_h> [--limit N]
"""

from __future__ import annotations

from oi.e22.bases import BASES

RAW_BASES = ("phi4",)


def widen() -> None:
    """Add the E22 base to raw_3shot's choices and infer_d's table (this process only)."""
    import oi.datalayer.infer_d as D
    import oi.e21.raw_3shot as R

    for k in RAW_BASES:
        D.BASES.setdefault(k, (BASES[k].model, BASES[k].revision))
    R.E21_BASES = tuple(dict.fromkeys((*R.E21_BASES, *RAW_BASES)))


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU + vLLM
    import sys

    args = list(argv if argv is not None else sys.argv[1:])
    if len(args) < 2 or args[1] not in RAW_BASES:
        raise SystemExit(f"oi.e22.raw runs the new bases only: {RAW_BASES}")
    widen()
    import oi.e21.raw_3shot as R

    R.main(args)


if __name__ == "__main__":  # pragma: no cover
    main()
