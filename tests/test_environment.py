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


@pytest.mark.usefixtures("proj_network_off")
def test_nad27_to_utm_uses_the_installed_grid_with_the_network_off():
    transformer = pyproj.Transformer.from_crs(
        "EPSG:4267", "EPSG:32616", always_xy=True
    )
    # PROJ 9.9.1 through the NAD27 to NAD83 grid, measured with the network on.
    expected = (371952.613, 4428838.205)
    assert transformer.transform(-88.5, 40.0) == pytest.approx(
        expected, abs=0.001
    )
