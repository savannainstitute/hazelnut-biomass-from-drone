"""Tests of what the conda environment gives the pipeline."""

import pyproj
import pytest


@pytest.fixture
def proj_network_off():
    """Turn PROJ's network access off for one test, then restore it."""
    was_enabled = pyproj.network.is_network_enabled()
    pyproj.network.set_network_enabled(active=False)
    yield
    pyproj.network.set_network_enabled(active=was_enabled)


# PROJ 9.9.1's grid operations at (-88.5, 40.0), measured with the network on.
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("EPSG:4267", (371952.613, 4428838.205)),
        ("EPSG:4269", (371957.793, 4428834.477)),
    ],
)
@pytest.mark.usefixtures("proj_network_off")
def test_reprojection_to_utm_uses_the_installed_grids_with_the_network_off(
    source, expected
):
    transformer = pyproj.Transformer.from_crs(
        source, "EPSG:32616", always_xy=True
    )
    # The measured run printed millimeters, so 1 mm covers its rounding.
    assert transformer.transform(-88.5, 40.0) == pytest.approx(
        expected, abs=0.001
    )
