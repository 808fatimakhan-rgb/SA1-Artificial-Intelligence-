"""
Extension 2: is PRISM's weakness one of representation?

Hypothesis: PRISM needs many rules because it can only test single
attribute=value pairs, whereas the expert system uses a derived PRICE concept
(buying + maintenance). We give PRISM that same derived attribute and compare:

  B0  PRISM on the 6 original attributes
  B1  PRISM on the 6 original attributes + price score
  B2  PRISM on price score replacing buying and maint (5 attributes)

Also included: an audit of Algorithm A's rules on the TRAINING rows only.

AI-tool disclosure: developed with assistance from Claude (Anthropic, 2026).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rule_based_car import (load_data, stratified_split, prism_induce,
                            prism_predict, metrics, run_expert, price_score,
                            FEATURES, CLASSES, SEED)

VARIANTS = {
    "B0: original attributes": FEATURES,
    "B1: original + price": FEATURES + ["price"],
    "B2: price replaces buying/maint": ["price", "doors", "persons", "lug_boot", "safety"],
}


def add_price(df):
    out = df.copy()
    out["price"] = out.apply(price_score, axis=1).astype(str)  # categorical level
    return out


def run(df, seed):
    train, test = stratified_split(df, seed=seed)
    train, test = add_price(train), add_price(test)
    default = train["class"].mode()[0]
    y = test["class"].tolist()
    res = {}
    for name, feats in VARIANTS.items():
        rules = prism_induce(train, features=feats)
        preds, conf, unc = prism_predict(rules, test, default)
        m = metrics(y, preds)
        res[name] = {"m": m, "rules": len(rules), "conflicts": conf,
                     "unclassified": unc,
                     "avg_len": float(np.mean([len(r["conds"]) for r in rules]))}
    a_pred, _ = run_expert(test)
    res["A: expert system"] = {"m": metrics(y, a_pred), "rules": 6,
                               "conflicts": 0, "unclassified": 0, "avg_len": np.nan}
    return res, train, test


def audit_expert(train, test):
    """Per-rule precision of Algorithm A on training rows, and train vs test
    performance. If the rules were fitted to the test rows we would expect a
    large drop; a small gap suggests they capture general structure."""
    pred, ids = run_expert(train)
    t = train.assign(pred=pred, rule=ids)
    rows = []
    for rid, g in t.groupby("rule"):
        rows.append({"rule": rid, "fired_train": len(g),
                     "precision_train": (g["pred"] == g["class"]).mean(),
                     "class_predicted": g["pred"].iloc[0]})
    per_rule = pd.DataFrame(rows)
    mtr = metrics(train["class"].tolist(), pred)
    pte, _ = run_expert(test)
    mte = metrics(test["class"].tolist(), pte)
    return per_rule, mtr, mte


def main():
    df = load_data()
    res, train, test = run(df, SEED)

    rows = []
    for name, r in res.items():
        m = r["m"]
        rows.append({"model": name, "rules": r["rules"], "avg_len": r["avg_len"],
                     "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "f1_acc": m["f1"][1], "f1_good": m["f1"][2], "f1_vgood": m["f1"][3],
                     "conflicts": r["conflicts"], "unclassified": r["unclassified"]})
    tab = pd.DataFrame(rows).round(3)
    print("Seed 42 results:\n", tab.to_string(index=False))
    tab.to_csv("results/derived_feature_seed42.csv", index=False)

    # 30-split robustness
    recs = []
    for s in range(30):
        r, _, _ = run(df, s)
        for name, v in r.items():
            recs.append({"seed": s, "model": name, "rules": v["rules"],
                         "accuracy": v["m"]["accuracy"], "macro_f1": v["m"]["macro_f1"]})
    rob = pd.DataFrame(recs)
    rob.to_csv("results/derived_feature_30_splits.csv", index=False)
    summ = rob.groupby("model").agg(rules=("rules", "mean"),
                                    acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                                    f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std")).round(3)
    print("\nOver 30 splits:\n", summ.to_string())
    summ.to_csv("results/derived_feature_summary_30_splits.csv")

    # Audit of Algorithm A on training rows
    per_rule, mtr, mte = audit_expert(train, test)
    print("\nAlgorithm A audit - per-rule precision on TRAINING rows:")
    print(per_rule.round(3).to_string(index=False))
    print(f"\nA on train: accuracy {mtr['accuracy']:.3f}, macro-F1 {mtr['macro_f1']:.3f}")
    print(f"A on test:  accuracy {mte['accuracy']:.3f}, macro-F1 {mte['macro_f1']:.3f}")
    per_rule.round(3).to_csv("results/expert_rule_audit_train.csv", index=False)

    # Figure: macro-F1 and rule count per model (30-split means)
    order = list(VARIANTS) + ["A: expert system"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    f1 = summ.loc[order, "f1"]; sd = summ.loc[order, "f1_sd"]
    ax.bar(range(len(order)), f1, yerr=sd, capsize=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["B0\noriginal", "B1\n+ price", "B2\nprice replaces\nbuying/maint", "A\nexpert"])
    for i, n in enumerate(summ.loc[order, "rules"]):
        ax.text(i, 0.02, f"{n:.0f} rules", ha="center", color="white", fontsize=9)
    ax.set_ylabel("Macro-F1 (mean of 30 splits)"); ax.set_ylim(0, 1)
    ax.set_title("Giving PRISM the derived price attribute")
    fig.tight_layout(); fig.savefig("figures/derived_feature_effect.png", dpi=200)


if __name__ == "__main__":
    main()
