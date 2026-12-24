"""LiDAR preprocessing, and what GDAL needs from the conda environment."""

import os
import sys


def library_folder():
    """
    Return the folder of the running env that holds conda's libraries.

    Returns:
        str: The env's Library folder on Windows, else the env's own folder.
    """
    if os.name == 'nt':
        return os.path.join(sys.prefix, 'Library')
    return sys.prefix


def set_gdal_variables():
    """
    Set the GDAL variables conda's activation sets, where they are unset.

    A variable whose folder the environment lacks stays unset. GDAL reads
    them when rasterio or pyogrio is first imported.
    """
    # Source: gdal-activate in the environment's etc/conda/activate.d.
    for name, parts in (
        ('GDAL_DATA', ('share', 'gdal')),
        ('GDAL_DRIVER_PATH', ('lib', 'gdalplugins')),
    ):
        folder = os.path.join(library_folder(), *parts)
        if os.path.isdir(folder):
            os.environ.setdefault(name, folder)


set_gdal_variables()
