"""Rebuild held-out labels and group assignments from the official data, then rescore every receipt."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data import SOURCES, load
from metrics import interval, metrics


def verify(task, cache, results):
    _, labels, _, ids, groups, splits = load(task, cache)
    test = splits == 2
    receipt = results / (task + ".csv.gz")
    record = json.loads((results / (task + ".json")).read_bytes())
    if hashlib.sha256(receipt.read_bytes()).hexdigest() != record["prediction_sha256"]:
        raise ValueError("Prediction receipt hash mismatch")
    rows = np.genfromtxt(receipt, names=True, delimiter=",")
    for field, expected in [("id",ids[test]), ("y",labels[test]), ("group",groups[test])]:
        np.testing.assert_array_equal(rows[field], expected)
    if record["source_sha256"] != SOURCES[task][2]:
        raise ValueError("Source fingerprint mismatch")
    arms = ("primitive", "logistic", "forest", "extra_trees", "hist_gb")
    for arm in arms:
        if not np.isfinite(rows[arm]).all():
            raise ValueError("Non-finite scores")
        expected = record["test"][arm]
        actual = metrics(labels[test], rows[arm], expected["threshold"])
        for name in actual:
            np.testing.assert_allclose(actual[name], expected[name], atol=1e-12, rtol=0)
    best = max(arms[1:], key=lambda k: record["test"][k]["ap"])
    if best != record["strongest_opponent"]:
        raise ValueError("Opponent selection mismatch")
    delta = record["test"]["primitive"]["ap"] - record["test"][best]["ap"]
    np.testing.assert_allclose(delta, record["delta_ap"], atol=1e-12, rtol=0)
    ci = interval(labels[test], rows["primitive"], rows[best], groups[test])
    np.testing.assert_allclose(ci, record["ci95"], atol=1e-12, rtol=0)
    print(f"{task}: {len(rows)} verified rows, delta AP {delta:+.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    for task in SOURCES:
        verify(task, args.cache, args.results)
