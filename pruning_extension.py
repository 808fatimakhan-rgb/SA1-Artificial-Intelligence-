"""
Extension: does pruning reduce PRISM's overfitting?

Post-pruning by minimum training coverage: rules covering fewer than k training
rows are discarded. k is chosen on an inner validation split taken from the
TRAINING data only (the test set is never used to choose k).

AI-tool disclosure: developed with assistance from Claude (Anthropic, 2026).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rule_based_car import (load_data, stratified_split, prism_induce,
                            prism_predict, metrics, run_expert, SEED)

K_GRID = [1, 2, 3, 4, 5, 6, 8, 10]


def prune(rules, k):
    return [r for r in rules if r["coverage"] >= k]


def evaluate_pruned(rules, test, default):
    preds, conflicts, unclass = prism_predict(rules, test, default)
    m = metrics(test["class"].tolist(), preds)
    return m, conflicts, unclass


def choose_k(train, seed):
    """Pick k on an inner 75/25 split of the training data (macro-F1;
    ties go to the larger k, i.e. the simpler rule set)."""
    inner_train, val = stratified_split(train, test_fraction=0.25, seed=seed)
    default = inner_train["class"].mode()[0]
    rules = prism_induce(inner_train)
    scores = {k: evaluate_pruned(prune(rules, k), val, default)[0]["macro_f1"]
              for k in K_GRID}
    best = max(scores.values())
    return max(k for k, s in scores.items() if s == best), scores


def run(df, seed):
    train, test = stratified_split(df, seed=seed)
    default = train["class"].mode()[0]
    rules = prism_induce(train)
    k, val_scores = choose_k(train, seed)
    sweep = []
    for kk in K_GRID:
        pr = prune(rules, kk)
        m, c, u = evaluate_pruned(pr, test, default)
        sweep.append({"min_coverage": kk, "n_rules": len(pr),
                      "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                      "f1_good": m["f1"][2], "f1_vgood": m["f1"][3],
                      "conflicts": c, "unclassified": u})
    m, c, u = evaluate_pruned(prune(rules, k), test, default)
    a_pred, _ = run_expert(test)
    a = metrics(test["class"].tolist(), a_pred)
    return {"k": k, "val_scores": val_scores, "sweep": pd.DataFrame(sweep),
            "pruned": m, "n_pruned": len(prune(rules, k)), "conflicts": c,
            "unclassified": u, "expert": a, "n_full": len(rules)}


def main():
    df = load_data()
    r = run(df, SEED)
    print("Sweep on the test set (seed 42) - descriptive only, NOT used to choose k:")
    print(r["sweep"].round(3).to_string(index=False))
    r["sweep"].round(4).to_csv("results/pruning_sweep_seed42.csv", index=False)
    print(f"\nk chosen on inner validation split: {r['k']}")
    print(f"Pruned PRISM (k={r['k']}): {r['n_pruned']} rules (from {r['n_full']}), "
          f"accuracy {r['pruned']['accuracy']:.3f}, macro-F1 {r['pruned']['macro_f1']:.3f}, "
          f"conflicts {r['conflicts']}, unclassified {r['unclassified']}")
    print("Pruned confusion matrix:\n", r["pruned"]["cm"])

    # 30-split robustness with validation-selected k
    recs = []
    for s in range(30):
        x = run(df, s)
        recs.append({"seed": s, "k": x["k"], "rules": x["n_pruned"],
                     "pruned_acc": x["pruned"]["accuracy"],
                     "pruned_macro_f1": x["pruned"]["macro_f1"],
                     "expert_macro_f1": x["expert"]["macro_f1"]})
    rob = pd.DataFrame(recs)
    rob.to_csv("results/pruning_robustness_30_splits.csv", index=False)
    print("\nOver 30 splits (mean +/- sd):")
    for c in ["k", "rules", "pruned_acc", "pruned_macro_f1", "expert_macro_f1"]:
        print(f"  {c}: {rob[c].mean():.3f} +/- {rob[c].std():.3f}")

    # Figure: macro-F1 and rule count against minimum coverage
    sw = r["sweep"]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(sw["min_coverage"], sw["macro_f1"], marker="o", label="Macro-F1")
    ax1.plot(sw["min_coverage"], sw["accuracy"], marker="s", label="Accuracy")
    ax1.set_xlabel("Minimum rule coverage k"); ax1.set_ylabel("Score")
    ax2 = ax1.twinx()
    ax2.bar(sw["min_coverage"], sw["n_rules"], alpha=0.2, color="grey", label="Rules")
    ax2.set_ylabel("Number of rules")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left")
    ax1.set_title("Effect of pruning PRISM (seed 42)")
    fig.tight_layout(); fig.savefig("figures/pruning_effect.png", dpi=200)


if __name__ == "__main__":
    main()
