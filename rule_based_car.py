"""
SA1 Artificial Intelligence (CPU5006-20) - Rule-based AI experiments
Dataset: Car Evaluation (Bohanec, 1988), UCI Machine Learning Repository

Two rule-based algorithms are compared:
  Algorithm A - layered expert system (hand-written IF-THEN rules, ordered firing)
  Algorithm B - PRISM-style sequential covering rule induction

Libraries: pandas, numpy, matplotlib only (all metrics are implemented by hand).

AI-tool disclosure: this code was developed with assistance from Claude
(Anthropic, 2026) as permitted by the assessment brief. Sections written with
AI assistance are marked [AI-assisted].
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
FEATURES = COLS[:-1]
CLASSES = ["unacc", "acc", "good", "vgood"]   # fixed order for all tables
SEED = 42
TEST_FRACTION = 0.30


# ---------------------------------------------------------------- data ---
def load_data(path="data/car.data"):
    """Step 1-2: import the dataset and map features into a DataFrame."""
    return pd.read_csv(path, names=COLS)


def stratified_split(df, test_fraction=TEST_FRACTION, seed=SEED):
    """70/30 split that keeps class proportions (important: good/vgood ~4%)."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for cls in CLASSES:
        idx = df.index[df["class"] == cls].to_numpy().copy()
        rng.shuffle(idx)
        test_idx.extend(idx[: int(round(len(idx) * test_fraction))])
    test = df.loc[sorted(test_idx)]
    train = df.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


# ------------------------------------------------- Algorithm A: expert ---
LEVEL = {"vhigh": 0, "high": 1, "med": 2, "low": 3}   # higher = cheaper


def price_score(row):
    """Intermediate 'PRICE' concept (mirrors the original DEX hierarchy):
    buying + maintenance, 0 (dearest) to 6 (cheapest)."""
    return LEVEL[row["buying"]] + LEVEL[row["maint"]]


def expert_predict_row(row):
    """Layered forward-chaining rule base. Rules fire in priority order and
    the first rule whose condition is true decides the class.
    Returns (class, rule_id)."""
    # Layer 1 - knockout rules (hard constraints)
    if row["persons"] == "2":
        return "unacc", "R1"
    if row["safety"] == "low":
        return "unacc", "R2"
    # Layer 2 - derived PRICE concept
    price = price_score(row)
    # Layer 3 - rare, high-value classes
    if price >= 4 and row["safety"] == "high" and row["lug_boot"] != "small":
        return "vgood", "R3"
    if price >= 5:
        return "good", "R4"
    # Layer 4 - general acceptability
    if price >= 2:
        return "acc", "R5"
    return "unacc", "R6"


def run_expert(df):
    out = df.apply(expert_predict_row, axis=1)
    return [o[0] for o in out], [o[1] for o in out]


# --------------------------------------------- Algorithm B: PRISM ---------
def prism_induce(train, features=None):
    """[AI-assisted] PRISM (Cendrowska, 1987) sequential covering.
    For each class: repeatedly grow a rule by adding the attribute=value
    condition with highest precision p/t (ties -> larger p), until the rule
    covers only that class; then remove the covered rows and repeat.
    Implemented with numpy boolean masks for speed."""
    features = features or FEATURES
    n = len(train)
    codes, uniques = {}, {}
    for f in features:
        codes[f], uniques[f] = pd.factorize(train[f])
    y = train["class"].to_numpy()
    rules = []
    for cls in CLASSES:
        is_c = (y == cls)
        remaining = np.ones(n, dtype=bool)
        while (is_c & remaining).any():
            sub, conds = remaining.copy(), {}
            while (sub & ~is_c).any() and len(conds) < len(features):
                best, best_key = None, (-1.0, -1)
                for f in features:
                    if f in conds:
                        continue
                    vals = codes[f][sub]
                    u, first = np.unique(vals, return_index=True)
                    for v in u[np.argsort(first)]:   # order of first appearance
                        sel = sub & (codes[f] == v)
                        t = int(sel.sum())
                        p = int((sel & is_c).sum())
                        key = (p / t, p)
                        if p > 0 and key > best_key:
                            best, best_key = (f, v), key
                f, v = best
                conds[f] = uniques[f][v]
                sub &= (codes[f] == v)
            covered = np.ones(n, dtype=bool)
            for f, val in conds.items():
                covered &= (train[f].to_numpy() == val)
            rules.append({"conds": conds, "cls": cls,
                          "precision": int((covered & is_c).sum()) / int(covered.sum()),
                          "coverage": int(covered.sum())})
            remaining &= ~covered
    # conflict resolution order: precision, then coverage
    rules.sort(key=lambda r: (-r["precision"], -r["coverage"]))
    return rules


def prism_predict(rules, test, default):
    """First firing rule (in precision/coverage order) decides the class;
    rows with no firing rule get the default (majority) class."""
    n = len(test)
    preds = np.full(n, None, dtype=object)
    fired_cls = {c: np.zeros(n, dtype=bool) for c in CLASSES}
    arrs = {f: test[f].to_numpy() for f in test.columns if f != "class"}
    for r in rules:
        m = np.ones(n, dtype=bool)
        for f, v in r["conds"].items():
            m &= (arrs[f] == v)
        preds[m & (preds == None)] = r["cls"]          # noqa: E711
        fired_cls[r["cls"]] |= m
    unclassified = int((preds == None).sum())          # noqa: E711
    preds[preds == None] = default                     # noqa: E711
    n_classes_fired = sum(fired_cls[c].astype(int) for c in CLASSES)
    conflicts = int((n_classes_fired > 1).sum())
    return list(preds), conflicts, unclassified


# ------------------------------------------------------------- metrics ---
def confusion(y_true, y_pred):
    idx = {c: i for i, c in enumerate(CLASSES)}
    m = np.zeros((4, 4), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[idx[t], idx[p]] += 1
    return m


def metrics(y_true, y_pred):
    m = confusion(y_true, y_pred)
    tp = np.diag(m).astype(float)
    prec = np.divide(tp, m.sum(axis=0), out=np.zeros(4), where=m.sum(axis=0) > 0)
    rec = np.divide(tp, m.sum(axis=1), out=np.zeros(4), where=m.sum(axis=1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(4), where=(prec + rec) > 0)
    present = m.sum(axis=1) > 0
    return {"accuracy": tp.sum() / m.sum(), "macro_f1": f1[present].mean(),
            "precision": prec, "recall": rec, "f1": f1, "cm": m}


# ----------------------------------------------------------- experiment ---
def run_experiment(df, seed):
    train, test = stratified_split(df, seed=seed)
    default = train["class"].mode()[0]
    knock = (test["persons"] == "2") | (test["safety"] == "low")

    a_pred, a_rules = run_expert(test)
    rules = prism_induce(train)
    b_pred, conflicts, unclass = prism_predict(rules, test, default)
    base_pred = [default] * len(test)

    y = test["class"].tolist()
    res = {
        "A": metrics(y, a_pred), "B": metrics(y, b_pred), "base": metrics(y, base_pred),
        "A_hard": metrics(test.loc[~knock, "class"].tolist(),
                          [p for p, k in zip(a_pred, knock) if not k]),
        "B_hard": metrics(test.loc[~knock, "class"].tolist(),
                          [p for p, k in zip(b_pred, knock) if not k]),
        "n_rules_B": len(rules), "conflicts": conflicts, "unclassified": unclass,
        "avg_len_B": float(np.mean([len(r["conds"]) for r in rules])),
        "train": train, "test": test, "rules": rules, "a_rules": a_rules,
        "n_hard": int((~knock).sum()),
    }
    return res


def plot_confusions(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, title in zip(axes, ["A", "B"],
                              ["Algorithm A: expert system", "Algorithm B: PRISM"]):
        m = res[key]["cm"]
        ax.imshow(m, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES)
        ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, m[i, j], ha="center", va="center",
                        color="white" if m[i, j] > m.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_f1(res, path):
    x = np.arange(4); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w / 2, res["A"]["f1"], w, label="A: expert system")
    ax.bar(x + w / 2, res["B"]["f1"], w, label="B: PRISM")
    ax.set_xticks(x); ax.set_xticklabels(CLASSES)
    ax.set_ylabel("F1-score"); ax.set_ylim(0, 1.05)
    ax.set_title("Per-class F1 on the test set (70/30 split, seed 42)")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    df = load_data()
    res = run_experiment(df, SEED)
    train, test = res["train"], res["test"]
    print(f"Train rows: {len(train)}  Test rows: {len(test)}  "
          f"(hard test rows after knockouts: {res['n_hard']})\n")

    rows = []
    for name, key in [("Majority baseline", "base"), ("A: expert system", "A"),
                      ("B: PRISM", "B")]:
        r = res[key]
        rows.append({"model": name, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                     **{f"f1_{c}": r["f1"][i] for i, c in enumerate(CLASSES)},
                     **{f"recall_{c}": r["recall"][i] for i, c in enumerate(CLASSES)}})
    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False)); table.to_csv("results/main_results.csv", index=False)

    print("\nHard (non-knockout) test rows:")
    hard = pd.DataFrame([
        {"model": "A: expert system", "accuracy": res["A_hard"]["accuracy"], "macro_f1": res["A_hard"]["macro_f1"]},
        {"model": "B: PRISM", "accuracy": res["B_hard"]["accuracy"], "macro_f1": res["B_hard"]["macro_f1"]}]).round(3)
    print(hard.to_string(index=False)); hard.to_csv("results/hard_rows_results.csv", index=False)

    print(f"\nPRISM: {res['n_rules_B']} rules, mean length {res['avg_len_B']:.2f} conditions, "
          f"{res['conflicts']} test conflicts, {res['unclassified']} unclassified (default used)")
    print("Expert system: 6 rules (R1-R6)")
    print("\nConfusion matrix A:\n", res["A"]["cm"], "\nConfusion matrix B:\n", res["B"]["cm"])

    # Expert rule firing counts on test set
    print("\nExpert rule firing counts (test):", pd.Series(res["a_rules"]).value_counts().sort_index().to_dict())

    # Save PRISM rules in readable form
    with open("results/prism_rules.txt", "w") as fh:
        for i, r in enumerate(res["rules"], 1):
            cond = " AND ".join(f"{f}={v}" for f, v in r["conds"].items())
            fh.write(f"{i:3d}. IF {cond} THEN {r['cls']}  "
                     f"(precision={r['precision']:.2f}, coverage={r['coverage']})\n")

    plot_confusions(res, "figures/confusion_matrices.png")
    plot_f1(res, "figures/per_class_f1.png")

    # Robustness: repeat over 30 different random splits
    recs = []
    for s in range(30):
        r = run_experiment(df, s)
        recs.append({"seed": s, "A_acc": r["A"]["accuracy"], "B_acc": r["B"]["accuracy"],
                     "A_macro_f1": r["A"]["macro_f1"], "B_macro_f1": r["B"]["macro_f1"],
                     "B_rules": r["n_rules_B"]})
    rob = pd.DataFrame(recs); rob.to_csv("results/robustness_30_splits.csv", index=False)
    print("\nRobustness over 30 splits (mean +/- sd):")
    for c in ["A_acc", "B_acc", "A_macro_f1", "B_macro_f1", "B_rules"]:
        print(f"  {c}: {rob[c].mean():.3f} +/- {rob[c].std():.3f}")


if __name__ == "__main__":
    main()
