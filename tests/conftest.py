import json
from pathlib import Path

import pytest

from damu.phantom import make_phantom


@pytest.fixture(scope="session")
def phantoms(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("phantoms")
    out = {}
    for case in ("lung", "liver"):
        make_phantom(root / case, case)
        out[case] = root / case
    return out


@pytest.fixture(scope="session")
def truth(phantoms):
    return {c: json.loads((p / "ground_truth" / "truth.json").read_text()) for c, p in phantoms.items()}
