"""Consistent progress display for interactive and redirected runs."""
import sys
from tqdm import tqdm


def progress(iterable, mode="auto", **kwargs):
    enabled = mode == "on" or (mode == "auto" and sys.stderr.isatty())
    return tqdm(iterable, disable=not enabled, **kwargs)
