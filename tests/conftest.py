import pytest

from clarify_nav.config import GroundingParams, PolicyParams
from clarify_nav.grounding import Grounder
from clarify_nav.semantic_map import load_map


@pytest.fixture(scope="session")
def smap():
    return load_map("data/places.yaml")


@pytest.fixture(scope="session")
def grounder(smap):
    return Grounder(smap, GroundingParams())


@pytest.fixture
def params():
    return PolicyParams(T=0.1, tau=0.8, tau_floor=0.5, delta=0.05, eps=0.1, max_turns=2)
