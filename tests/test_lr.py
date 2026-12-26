"""Tests of how supplemental/lr.py reports a CSV it cannot load.

The CSV contents are invented.

Run from the repository root with: python -m pytest tests
"""

import pytest

from supplemental import lr


class PathWithABug(str):
    """A path that raises RuntimeError when pandas reads its extension."""

    def lower(self):
        """Raise in place of returning the path in lower case."""
        raise RuntimeError("not a load error")


def assert_reported_as_a_load_error(path, reason, capsys):
    """Check that main prints one load error holding reason and returns 2."""
    assert lr.main(["--csv", str(path)]) == 2
    printed = capsys.readouterr().out
    assert printed.startswith("Error loading data: ")
    assert printed.count("Error loading data: ") == 1
    assert reason in printed


def test_a_path_that_does_not_exist_is_reported_with_exit_code_2(
    tmp_path, capsys
):
    path = tmp_path / "missing.csv"

    assert_reported_as_a_load_error(path, "CSV file not found", capsys)


def test_a_folder_given_as_the_csv_is_reported_with_exit_code_2(
    tmp_path, capsys
):
    assert_reported_as_a_load_error(tmp_path, tmp_path.name, capsys)


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"", "No columns to parse"),
        (b"biomass_kg,volume_m3\n1,2\n1,2,3\n", "Expected 2 fields"),
        (b"biomass_kg,volume_m3,note\n1,2,\xe9\n", "codec can't decode"),
    ],
    ids=["empty", "a row too long", "not UTF-8"],
)
def test_a_csv_pandas_cannot_read_is_reported_with_exit_code_2(
    content, reason, tmp_path, capsys
):
    path = tmp_path / "data.csv"
    path.write_bytes(content)

    assert_reported_as_a_load_error(path, reason, capsys)


def test_a_zip_that_is_no_archive_is_reported_with_exit_code_2(
    tmp_path, capsys
):
    path = tmp_path / "data.zip"
    path.write_bytes(b"biomass_kg,volume_m3\n1,2\n")

    assert_reported_as_a_load_error(path, "not a zip file", capsys)


def test_an_error_that_is_no_load_error_leaves_main(tmp_path):
    path = tmp_path / "data.csv"
    path.write_bytes(b"biomass_kg,volume_m3\n1,2\n2,4\n3,7\n")

    with pytest.raises(RuntimeError, match="not a load error"):
        lr.main(["--csv", PathWithABug(path)])
