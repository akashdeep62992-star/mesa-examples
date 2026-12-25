"""Regression test for chasing a virus across the edge of the torus."""

import numpy as np
import pytest
from virus_antibody.agents import AntibodyAgent, VirusAgent
from virus_antibody.model import VirusAntibodyModel


@pytest.mark.parametrize(
    ("antibody_position", "virus_position", "expected_position"),
    [
        ((99, 50), (3, 50), (0.5, 50)),
        ((50, 1), (50, 97), (50, 99.5)),
        ((50, 50), (54, 50), (51.5, 50)),
    ],
    ids=["across right edge", "across bottom edge", "no edge in between"],
)
def test_antibody_takes_the_short_way_to_its_target(
    antibody_position, virus_position, expected_position
):
    model = VirusAntibodyModel(
        rng=42,
        initial_antibody=1,
        initial_viruses=1,
        antibody_duplication_rate=0,
        virus_duplication_rate=0,
    )
    antibody = model.agents_by_type[AntibodyAgent][0]
    virus = model.agents_by_type[VirusAgent][0]
    antibody.position = antibody_position
    virus.position = virus_position

    antibody.step()

    assert antibody.target() is virus
    np.testing.assert_allclose(antibody.position, expected_position)
