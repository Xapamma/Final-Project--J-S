"""Derive consistent report labels from transaction CSV filenames."""

from pathlib import Path
import re


def label_from_path(path):
    stem = Path(path).stem
    label = re.sub(r"(?i)(?:[_ -]transactions)?[_ -]labeled$", "", stem)
    label = re.sub(r"(?i)[_ -]transactions$", "", label)
    return (label or stem).replace("_", " ").title()


def labeled_paths(paths):
    pairs = [(label_from_path(path), path) for path in paths if path]
    if len({label.casefold() for label, _ in pairs}) != len(pairs):
        raise ValueError("Input filenames produce the same person label; rename one input CSV.")
    return pairs
