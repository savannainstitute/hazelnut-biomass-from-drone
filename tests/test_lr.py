"""Tests of how supplemental/lr.py reports a CSV it cannot load.

The CSV contents are invented. pandas picks a reader by the path's extension,
so an archive that cannot be read is a load error like any other.

Run from the repository root with: python -m pytest tests
"""

import bz2
import gzip
import io
import lzma
import tarfile
import zipfile

import pytest

from supplemental import lr

CSV = b"biomass_kg,volume_m3\n1,2\n2,4\n3,7\n"


class PathWithABug(str):
    """A path that raises RuntimeError when pandas reads its extension."""

    def lower(self):
        """Raise in place of returning the path in lower case."""
        raise RuntimeError("not a load error")


def zip_of(*names):
    """Return a zip archive that holds the CSV under each name."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as target:
        for name in names:
            target.writestr(name, CSV)
    return archive.getvalue()


def zip_with_bytes(*changes):
    """Return a zip of one CSV with some of its bytes changed.

    Each change is the signature that opens a header, the byte's offset from
    the start of that header, and the byte's new value.
    """
    archive = bytearray(zip_of("a.csv"))
    for signature, offset, value in changes:
        archive[archive.index(signature) + offset] = value
    return bytes(archive)


def tar_of(*names, folder=False):
    """Return a tar with the CSV, or a folder, under each name."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as target:
        for name in names:
            member = tarfile.TarInfo(name)
            if folder:
                member.type = tarfile.DIRTYPE
            else:
                member.size = len(CSV)
            target.addfile(member, io.BytesIO(CSV))
    return archive.getvalue()


def first_half(content):
    """Return the first half of the content, as of a file cut short."""
    return content[: len(content) // 2]


# The zip format's signatures of a file's own header and its directory entry.
FILE_HEADER = b"PK\x03\x04"
DIRECTORY_ENTRY = b"PK\x01\x02"

UNREADABLE_ARCHIVES = {
    "zip of two files": ("zip", zip_of("a.csv", "b.csv"), "Multiple files"),
    "zip of no file": ("zip", zip_of(), "Zero files"),
    # Byte 6 of a directory entry is the version needed; 99 is version 9.9.
    "zip of a later version": (
        "zip",
        zip_with_bytes((DIRECTORY_ENTRY, 6, 99)),
        "zip file version 9.9",
    ),
    # The method is byte 8 of a header and 10 of an entry; zipfile reads no 97.
    "zip of an unknown method": (
        "zip",
        zip_with_bytes((FILE_HEADER, 8, 97), (DIRECTORY_ENTRY, 10, 97)),
        "compression method is not supported",
    ),
    # The data follows a 30-byte header and the 5-byte name.
    "zip with damaged data": (
        "zip",
        zip_with_bytes((FILE_HEADER, 35, 0xFF)),
        "while decompressing data",
    ),
    "gz cut short": ("csv.gz", first_half(gzip.compress(CSV)), "ended before"),
    "bz2 cut short": (
        "csv.bz2",
        first_half(bz2.compress(CSV)),
        "ended before",
    ),
    "xz cut short": ("csv.xz", first_half(lzma.compress(CSV)), "ended before"),
    "xz that is no xz": ("csv.xz", CSV, "format not supported"),
    "empty gz tar": ("csv.tar.gz", b"", "could not be opened"),
    "tar that is no tar": ("csv.tar", CSV, "could not be opened"),
    # A member's header is 512 bytes, so its data is cut after 8.
    "tar cut short": ("csv.tar", tar_of("a.csv")[:520], "unexpected end"),
    "tar of two files": (
        "csv.tar",
        tar_of("a.csv", "b.csv"),
        "Multiple files",
    ),
    "tar of no file": ("csv.tar", tar_of(), "Zero files"),
    # pandas asserts here, so the line gives no reason.
    "tar of a folder": ("csv.tar", tar_of("a", folder=True), ""),
    "zst without zstandard installed": ("csv.zst", CSV, "zstandard"),
}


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


@pytest.mark.parametrize(
    ("extension", "content", "reason"),
    UNREADABLE_ARCHIVES.values(),
    ids=UNREADABLE_ARCHIVES.keys(),
)
def test_an_archive_pandas_cannot_read_is_reported_with_exit_code_2(
    extension, content, reason, tmp_path, capsys
):
    path = tmp_path / f"data.{extension}"
    path.write_bytes(content)

    assert_reported_as_a_load_error(path, reason, capsys)


def test_an_error_that_is_no_load_error_leaves_main(tmp_path):
    path = tmp_path / "data.csv"
    path.write_bytes(CSV)

    with pytest.raises(RuntimeError, match="not a load error"):
        lr.main(["--csv", PathWithABug(path)])
