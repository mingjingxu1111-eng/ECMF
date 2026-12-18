import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
from data import load, splits, features, TARGETS
from baselines import models, predict
from metrics import evaluate


def run(args):
    rows = []
    for rule in (["base", "strict", "lenient"] if args.mode == "sensitivity" else ["base"]):
        q, raw, y, s, h = load(rule=rule)
        for name, tr, va, te in splits(q, args.mode):
            print(rule, name, [(len(s[i]), int(s[i].sum())) for i in [tr, va, te]], flush=True)
            variants = ["clean"]
            if args.mode == "robust":
                variants += [
                    "no_real",
                    "no_money",
                    "no_lag",
                    "noise1",
                    "noise5",
                    "noise10",
                    "mar5",
                    "mar10",
                    "mar20",
                ]
            for v in variants:
                folder = Path(args.out) / args.mode / rule / name / v
                folder.mkdir(exist_ok=True, parents=True)
                x, ids = features(raw, tr, te, v, args.seed)
                result = {
                    "always": (np.ones(len(s[te])), None),
                    "majority": ((h[te].mean(1) >= 0.5).astype(float), None),
                    "persistence": (h[te, 0], raw[te, 0][:, [0, 9, 8]]),
                }
                if args.profile != "quick":
                    from temporal import fit

                    result["transformer"] = fit(
                        x, y, s, ids, tr, va, te, args.seed, args.epochs, folder, q
                    )
                for label, c, r in models(args.seed, args.profile == "full"):
                    if args.mode in ["robust", "sensitivity", "shift"] and label != "rf":
                        continue
                    result[label] = predict((c, r), x, y, s, tr, te)
                df = pd.DataFrame(y[te], index=q[te], columns=TARGETS)
                df["stress"] = s[te]
                for model, (p, r) in result.items():
                    df[model + "_score"] = p
                    if r is not None:
                        df[[model + "_" + t for t in TARGETS]] = r
                    for row in evaluate(s[te], p, y[te], r, args.bootstrap, args.seed):
                        rows.append(dict(rule=rule, split=name, variant=v, model=model, **row))
                df.to_csv(folder / "predictions.csv", index_label="target")
                pd.DataFrame(rows).to_csv(Path(args.out) / args.mode / "metrics.csv", index=False)
    print(pd.DataFrame(rows).query("metric=='f1'").to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--profile", choices=["quick", "neural", "full"], default="quick")
    a.add_argument(
        "--mode", choices=["main", "cv", "robust", "sensitivity", "shift"], default="main"
    )
    a.add_argument("--out", default="results")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--epochs", type=int, default=200)
    a.add_argument("--bootstrap", type=int, default=1000)
    with threadpool_limits(limits=1):
        run(a.parse_args())
