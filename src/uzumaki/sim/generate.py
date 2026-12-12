"""Generate and repair a missing skill on a simulated robot (default: the SO-101).

    python -m uzumaki.sim.generate [--embodiment NAME] [--task PACK] [--out DIR] [--rounds N]
        [--video] [--provider NAME] [--model ID] [--record FILE | --replay FILE]

This is ``python -m uzumaki.skillgen`` with ``--embodiment so101`` as the default, kept for the
commands and scripts that already use it. Every embodiment works the same way: ``--embodiment
panda``, ``aloha``, ``tidybot``, ``spot``, ``g1``, ``go1`` or ``go1_walk``, or any robot a plugin
registers. See ``uzumaki.skillgen`` and docs/guides/customize/generate-skills.md.
"""

from __future__ import annotations

import sys

from uzumaki.skillgen import (
    DEVELOPMENT_CASES,
    case_rows,
    load_registry,
    write_generation,
)
from uzumaki.skillgen import (
    main as _main,
)

__all__ = ["DEVELOPMENT_CASES", "case_rows", "load_registry", "main", "write_generation"]


def main(argv: list[str]) -> int:
    return _main(argv, default_embodiment="so101")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
