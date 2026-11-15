"""Align short reads on the GPU, with the same output as bwa mem."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cubwa")
except PackageNotFoundError:
    __version__ = "0.0.0"
