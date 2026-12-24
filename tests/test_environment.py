"""Tests of what the conda environment gives the pipeline."""

import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

ROOT = Path(__file__).parents[1]
SAMPLE_LAS = ROOT / "lidar_preprocessing/sample_data/inputs/sample_orchard.las"

# Source: conda and the scripts in the environment's etc/conda/activate.d.
ACTIVATION_VARIABLES = {
    "CONDA_PREFIX",
    "GDAL_DATA",
    "GDAL_DRIVER_PATH",
    "PDAL_DRIVER_PATH",
    "PROJ_DATA",
    "PROJ_NETWORK",
}

# The old-style ESRI form of NAD83 / Illinois East, the case of issue 14.
OLD_STYLE_PRJ = """\
Projection    STATEPLANE
Datum         NAD83
Zunits        NO
Units         METERS
Fipszone      1201
Xshift        0.0
Yshift        0.0
Parameters
"""


def run_unactivated(code, *arguments, **variables):
    """Run code in a child started without activation; return its result.

    The child has none of the activation variables but those given.
    """
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ACTIVATION_VARIABLES
    }
    return subprocess.run(
        [sys.executable, "-c", code, *map(str, arguments)],
        cwd=ROOT,
        env=env | variables,
        capture_output=True,
        text=True,
    )


CROP_BOUNDS = """
import sys
from lidar_preprocessing.preprocessing import get_crop_polygon_wkt
from shapely import wkt
print(*wkt.loads(get_crop_polygon_wkt(sys.argv[1], sys.argv[2])).bounds)
"""

LOAD_CHM_BOUNDS = """
import sys
from canopy_segmentation.segmentation import load_chm
print(*load_chm(sys.argv[2], sys.argv[1])[3].total_bounds)
"""


@pytest.mark.parametrize(
    ("code", "grid"),
    [(CROP_BOUNDS, "las"), (LOAD_CHM_BOUNDS, "chm")],
    ids=["get_crop_polygon_wkt", "load_chm"],
)
def test_direct_start_reprojects_an_extent_with_an_old_style_prj(
    code, grid, tmp_path
):
    # EPSG:26971 is NAD83 / Illinois East; its false easting is 300000 m.
    extent = gpd.GeoDataFrame(
        geometry=[box(300000, 400000, 300100, 400100)], crs="EPSG:26971"
    )
    extent_path = tmp_path / "extent.shp"
    extent.to_file(extent_path)
    extent_path.with_suffix(".prj").write_text(OLD_STYLE_PRJ, newline="\n")
    grid_path = SAMPLE_LAS
    if grid == "chm":
        grid_path = tmp_path / "chm.tif"
        with rasterio.open(
            grid_path,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype="float32",
            crs="EPSG:32616",
            transform=from_origin(500000, 4000000, 1, 1),
        ) as dst:
            dst.write(np.zeros((1, 2, 2), dtype="float32"))

    child = run_unactivated(code, extent_path, grid_path)

    assert child.returncode == 0, child.stderr
    # 1 mm, the tolerance of the grid test below.
    assert [float(value) for value in child.stdout.split()] == pytest.approx(
        extent.to_crs("EPSG:32616").total_bounds.tolist(), abs=0.001
    )


LIST_DRIVERS = """
import importlib
import json
import sys
importlib.import_module(sys.argv[1])
import pyogrio
import rasterio
with rasterio.Env() as env:
    print(json.dumps([*env.drivers(), *pyogrio.list_drivers()]))
"""


@pytest.mark.parametrize(
    "stage",
    [
        "lidar_preprocessing.preprocessing",
        "canopy_segmentation.segmentation",
        "biomass_estimation.biomass",
    ],
)
def test_direct_start_of_a_stage_has_gdal_data_and_plugin_drivers(stage):
    child = run_unactivated(LIST_DRIVERS, stage)

    assert child.returncode == 0, child.stderr
    # The plugins in the environment's gdalplugins folder.
    assert {"HDF5", "TileDB", "Arrow", "Parquet"} <= set(
        json.loads(child.stdout)
    )
    assert "GDAL_DATA" not in child.stderr


PRINT_VARIABLES = """
import json
from os import environ
import main
print(json.dumps([environ.get("GDAL_DRIVER_PATH"), "GDAL_DATA" in environ]))
"""


def test_only_an_unset_variable_is_set(tmp_path):
    child = run_unactivated(PRINT_VARIABLES, GDAL_DRIVER_PATH=str(tmp_path))

    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == [str(tmp_path), True]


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
