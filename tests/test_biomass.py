"""Tests of the functions that turn canopy volume into biomass and carbon.

Each expected value is a number worked by hand from the constants of
biomass_estimation.biomass, with the arithmetic beside it. It is never read
from the module, so a change to a constant or a formula fails a test.

Run from the repository root with: python -m pytest tests
"""

import geopandas as gpd
import pytest
from shapely.geometry import box

from biomass_estimation import biomass

# e to the power (0.841 times ln 10, 1.936474063) is 6.93425806, times 4.021
SFM_BIOMASS_AT_10_M3 = 27.88265166


def test_lidar_biomass_of_two_cubic_meters_is_twice_the_coefficient():
    # 4.674 kg per m³ times 2 m³
    assert biomass.estimate_biomass_lidar(2.0) == pytest.approx(9.348)


def test_sfm_biomass_of_ten_cubic_meters_follows_the_power_law():
    assert biomass.estimate_biomass_sfm(10.0) == pytest.approx(
        SFM_BIOMASS_AT_10_M3
    )


def test_carbon_is_half_of_the_dry_part_of_wet_biomass():
    # 10 kg wet times 0.548 is 5.48 kg dry, times 0.5 is 2.74 kg of carbon
    assert biomass.estimate_carbon(10.0) == pytest.approx(2.74)


@pytest.mark.parametrize(
    ("method", "volume_m3", "expected"),
    [
        (
            "lidar",
            2.0,
            {
                "agb_kg": 9.348,  # 4.674 times 2
                "agb_kg_lo": 7.543836,  # 9.348 times 0.807, 1 less 0.193
                "agb_kg_up": 11.152164,  # 9.348 times 1.193
                "c_kg": 2.561352,  # 9.348 times 0.274, 0.548 times 0.5
                "c_kg_lo": 2.067011064,  # 7.543836 times 0.274
                "c_kg_up": 3.055692936,  # 11.152164 times 0.274
            },
        ),
        (
            "sfm",
            10.0,
            {
                "agb_kg": SFM_BIOMASS_AT_10_M3,
                "agb_kg_lo": 21.58117238,  # 27.88265166 times 0.774
                "agb_kg_up": 34.18413093,  # 27.88265166 times 1.226
                "c_kg": 7.639846555,  # 27.88265166 times 0.274
                "c_kg_lo": 5.913241233,  # 21.58117238 times 0.274
                "c_kg_up": 9.366451876,  # 34.18413093 times 0.274
            },
        ),
    ],
)
def test_biomass_and_carbon_columns_follow_the_method_and_its_error(
    method, volume_m3, expected
):
    bushes = gpd.GeoDataFrame(
        {"volume_m3": [volume_m3]}, geometry=[box(0, 0, 1, 1)]
    )

    result = biomass.add_biomass_and_carbon(bushes, method=method)

    added = result.drop(columns=["volume_m3", "geometry"])
    assert added.iloc[0].to_dict() == pytest.approx(expected)
