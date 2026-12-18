import re
from itertools import combinations
import numpy as np
from sklearn.linear_model import LogisticRegression


def check(claims, hits, state, nli):
    docs = {d["id"]: d["text"] for d in hits}
    valid = []
    entail = []
    used = set()
    errors = []
    veto = False
    for claim in claims:
        key = claim["id"]
        text = claim["text"]
        valid.append(key in docs)
        if key in docs:
            used.add(key)
            entail.append(nli(docs[key], text, "entail"))
        else:
            entail.append(0.0)
        numbers = re.findall(r"[+\-]?(?:\d+(?:\.\d+)?|\.\d+)", text.replace("−", "-"))
        fields = claim.get("fields", [])
        if len(numbers) != len(fields):
            veto = True
        for n, f in zip(numbers, fields):
            if f not in state:
                veto = True
                continue
            ref = state[f]
            err = abs(float(n) - ref) / max(0.05 * abs(ref), 0.25)
            veto |= bool(err > 1 + 1e-10 or not np.isfinite(err))
            errors.append(min(1.0, err))
    conflict = max(
        (nli(docs[i], docs[j], "contradict") for i, j in combinations(sorted(used), 2)),
        default=0.0,
    )
    cite = float(np.mean(valid)) if claims else 0.0
    ent = float(np.mean(entail)) if claims else 0.0
    num = 0.0 if veto else 1.0 - float(np.mean(errors)) if errors else 1.0
    return dict(
        cite=cite,
        num=num,
        entail=ent,
        conflict=conflict,
        veto=veto,
        score=0.25 * cite + 0.25 * num + 0.35 * ent - 0.15 * conflict,
    )


def decide(report, r, tau=0.75):
    if report["veto"] or report["cite"] < 1 or report["score"] < tau or r < 0.45:
        return "abstain"
    return "full" if r >= 0.70 else "descriptive"


def gate(features, labels):
    return LogisticRegression(max_iter=2000).fit(features, labels)
