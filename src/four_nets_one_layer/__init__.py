"""Executable contracts for the frozen four-network/one-behavior-layer method.

This package is implementation infrastructure, not an experimental result.  It
contains no scientific numerical defaults.  The tiny numbers used by its test
suite are labelled TEST_ONLY_NONSCIENTIFIC in the tests.
"""

from .common import ScientificConfigurationError

__all__ = ["ScientificConfigurationError"]
