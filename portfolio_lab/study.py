"""Shared plotting, data and display helpers for the portfolio notebooks."""

from hashlib import sha256
from pathlib import Path
import os
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

BLUE, TEAL, AMBER, MUTED = "#235782", "#13837a", "#ce783c", "#58718b"


def configure_charts():
    plt.rcParams.update({
        "figure.dpi": 145, "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.labelcolor": "#243746", "axes.edgecolor": "#d0dce5",
        "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .22,
        "axes.prop_cycle": plt.cycler(color=[BLUE, TEAL, AMBER, MUTED]),
        "figure.constrained_layout.use": True, "savefig.facecolor": "white",
    })


def figure(title, columns=1, height=3.65):
    """Return a figure and axes sized for the GitHub notebook preview."""
    fig, axes = plt.subplots(1, columns, figsize=(9.2, height))
    fig.suptitle(title, x=.02, ha="left", color="#163d54", fontsize=13, fontweight="bold")
    return fig, axes


def table(records, rows=12):
    """Display tables without dumping entire datasets."""
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    with pd.option_context("display.max_columns", 12, "display.precision", 4):
        display(frame.head(rows))


def summary(metrics):
    """Expose numeric results to Jupyter and to the report builder."""
    display({"text/plain": "\n".join(f"{k}  {v}" for k, v in metrics.items()),
             "application/json": {"portfolio_metrics": metrics}}, raw=True)


def public_file(root, filename, url, checksum):
    """Cache a public input and verify the byte-for-byte checksum."""
    directory = Path(os.environ.get("PORTFOLIO_DATA_DIR", root / ".portfolio-data"))
    path = directory / filename
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=35) as response:
            payload = response.read(30 * 1024**2 + 1)
        if len(payload) > 30 * 1024**2 or sha256(payload).hexdigest() != checksum:
            raise ValueError(f"The public archive changed: {filename}")
        with NamedTemporaryFile(dir=directory, delete=False) as output:
            output.write(payload)
            temporary_path = Path(output.name)
        temporary_path.replace(path)
    if sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return path


def open_dataset(root, filename, url, checksum):
    return ZipFile(public_file(root, filename, url, checksum))


def bootstrap_mean(values, seed=41, samples=1000):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("A non-empty vector is required")
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(samples)]
    return tuple(float(x) for x in np.quantile(means, [.025, .975]))
