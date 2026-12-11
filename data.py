"""Fetch pinned numeric datasets and construct the v1 splits."""
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

import numpy as np


SOURCES = {
    "fraud": ("creditcard.csv", "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
              "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"),
    "phishing": ("phishing.zip", "https://archive.ics.uci.edu/static/public/327/phishing+websites.zip",
                 "514f582cb44cba17251baf1d59f64cddff16efa2b644d091ce8d2a1e8d492940"),
    "spam": ("spam.zip", "https://archive.ics.uci.edu/static/public/94/spambase.zip",
             "813ac1df8effac70463c09c9c4b11e8803eefcab54771af66150852bcdcd1636"),
}


def load(task, cache):
    name, url, digest = SOURCES[task]
    path = Path(cache) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Downloaded source hash mismatch")
        path.write_bytes(raw)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Source hash mismatch")
    if task == "fraud":
        table = np.loadtxt(path, delimiter=",", skiprows=1, quotechar='"')
        time = table[:, 0]
        if np.any(np.diff(time) < 0) or time.min() != 0:
            raise ValueError("Expected increasing elapsed time starting at zero")
        x, y = table[:, 1:-1], table[:, -1].astype(int)
        names = [f"V{i}" for i in range(1, 29)] + ["Amount"]
        _, first = np.unique(x, axis=0, return_index=True)
        ids = np.sort(first)
        x, y, time = x[ids], y[ids], time[ids]
        split = np.searchsorted([table[-1, 0]*0.6, table[-1, 0]*0.8], time, side="right")
        groups = (time // 900).astype(int)
        neg = np.flatnonzero((split == 0) & (y == 0))
        rng = np.random.default_rng(417)
        keep = rng.choice(neg, min(20000, len(neg)), replace=False)
        split[np.setdiff1d(neg, keep)] = -1
    else:
        with zipfile.ZipFile(path) as archive:
            if task == "phishing":
                arff = archive.read("Training Dataset.arff").decode("ascii")
                names = [s.split()[1] for s in arff.splitlines() if s.lower().startswith("@attribute")][:-1]
                table = np.loadtxt(io.StringIO(arff.split("@data")[1]), delimiter=",")
            else:
                defs = archive.read("spambase.names").decode("ascii").splitlines()
                names = [s.split(":")[0] for s in defs if s.startswith(("word_freq_", "char_freq_", "capital_run_length_"))]
                table = np.loadtxt(io.BytesIO(archive.read("spambase.data")), delimiter=",")
        x = table[:, :-1]
        y = (table[:, -1] == (-1 if task == "phishing" else 1)).astype(int)
        ids = np.arange(len(y))
        canonical = np.where(x == 0, 0., x).astype("<f8")
        hashes = [hashlib.sha256(row.tobytes()).digest() for row in canonical]
        groups = np.unique(hashes, return_inverse=True)[1]
        bucket = [int.from_bytes(h[:8], "big") % 100 for h in hashes]
        split = np.searchsorted([60, 80], bucket, side="right")
    if x.shape[1] != len(names) or not np.isfinite(x).all():
        raise ValueError("Invalid input schema")
    return x, y, names, ids, groups, split
