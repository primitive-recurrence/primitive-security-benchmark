"""Run the frozen comparison with a locally supplied Primitive detector module."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from baselines import families
from data import SOURCES, load
from metrics import interval, metrics, threshold


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def energy_panel(predictors, xt, predictions, meter):
    receipts = []
    for arm in list(predictors) + list(reversed(predictors)):
        call = predictors[arm]
        before = meter.read()
        start = perf_counter()
        repetitions = 0
        while perf_counter() - start < 1.0:
            scores = call(xt)
            repetitions += 1
        elapsed = perf_counter() - start
        after = meter.read()
        np.testing.assert_allclose(scores, predictions[arm], atol=1e-13, rtol=1e-13)
        cpu = (after["cpu_pwh"] - before["cpu_pwh"]) * 3.6e-9
        gpu = (after["gpu_mj"] - before["gpu_mj"]) / 1000
        if cpu <= 0 or gpu < 0:
            raise RuntimeError("Invalid cumulative meter delta")
        receipts.append(dict(arm=arm, before=before, after=after, cpu_j=cpu, gpu_j=gpu,
                        seconds=elapsed, rows=len(xt)*repetitions, batches=repetitions))
    return receipts


def panel(task, args, detector, meter):
    x, y, names, ids, groups, split = load(task, args.cache)
    xf, yf = x[split == 0], y[split == 0]
    xv, yv = x[split == 1], y[split == 1]
    validation = {}
    winners, predictors, cutoffs = {}, {}, {}
    choices = []
    for enabled in (False, True):
        for graph in detector.checkpoints(xf, yf, names, enabled):
            val = detector.score(graph, xv)
            choices.append((average_precision_score(yv, val), graph, val,
                            f"cat={enabled},nodesets={len(graph['trees'])}"))
    best_ap, graph, val, name = max(choices, key=lambda c: c[0])
    validation["primitive"] = {c[3]: float(c[0]) for c in choices}
    winners["primitive"], cutoffs["primitive"] = name, threshold(yv, val)
    graph_path = args.models / (task + ".json")
    save(graph_path, graph)
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    graph_hash = hashlib.sha256(graph_path.read_bytes()).hexdigest()
    predictors["primitive"] = lambda rows: detector.score(graph, rows)
    for family, configs in families():
        validation[family] = {}
        best = -1.
        for label, model in configs:
            model.fit(xf, yf)
            val = model.predict_proba(xv)[:, 1]
            ap = float(average_precision_score(yv, val))
            validation[family][label] = ap
            if ap > best:
                best = ap
                winners[family], cutoffs[family] = label, threshold(yv, val)
                predictors[family] = lambda rows, m=model: m.predict_proba(rows)[:, 1]
    print(task, "validation choices frozen", winners, flush=True)
    xt, yt, group = x[split == 2], y[split == 2], groups[split == 2]
    predictions = {arm: fn(xt) for arm, fn in predictors.items()}
    stats = {arm: metrics(yt, scores, cutoffs[arm]) for arm, scores in predictions.items()}
    opponent = max((k for k in stats if k != "primitive"), key=lambda k: stats[k]["ap"])
    receipt = args.out / (task + ".csv.gz")
    with gzip.open(receipt, "wt", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "y", "group", *predictions])
        writer.writerows(zip(ids[split == 2], yt, group, *predictions.values(), strict=True))
    result = dict(task=task, source_sha256=SOURCES[task][2], model_sha256=graph_hash,
                  predictor_sha256=hashlib.sha256(args.detector.read_bytes()).hexdigest(),
                  prediction_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
                  split_counts={k: dict(n=int((split == i).sum()), positives=int(y[split == i].sum()))
                                for i, k in enumerate(("fit","validation","test"))},
                  validation_ap=validation, selections=winners, test=stats, strongest_opponent=opponent,
                  delta_ap=stats["primitive"]["ap"] - stats[opponent]["ap"],
                  ci95=interval(yt, predictions["primitive"], predictions[opponent], group))
    if meter:
        result["energy"] = energy_panel({k: predictors[k] for k in ("primitive",opponent)}, xt, predictions, meter)
    save(args.out / (task + ".json"), result)
    print(task, "complete", result["delta_ap"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "detector", "models", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--meter", type=Path, help="Optional local cumulative counter provider exporting Meters")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    args.models.mkdir(parents=True, exist_ok=False)
    detector = module("primitive_radar", args.detector)
    meter = module("meter", args.meter).Meters() if args.meter else None
    with threadpool_limits(limits=2):
        for task in SOURCES:
            panel(task, args, detector, meter)


if __name__ == "__main__":
    main()
