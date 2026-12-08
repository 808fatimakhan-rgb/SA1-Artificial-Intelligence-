# Rule-based AI on the Car Evaluation dataset (SA1, CPU5006-20)

Compares two rule-based algorithms on the UCI Car Evaluation dataset:

- **Algorithm A** - layered expert system (6 hand-written IF-THEN rules, ordered forward chaining)
- **Algorithm B** - PRISM-style sequential covering rule induction

## Run
```
pip install -r requirements.txt
python rule_based_car.py
```
Outputs: `results/` (tables, PRISM rule list, 30-split robustness) and `figures/`.

Extensions (each runs in under a minute):
```
python pruning_extension.py            # does pruning reduce PRISM's rule count without hurting performance?
python derived_feature_extension.py    # does giving PRISM the derived price score close the gap? + audit of the expert rules
```

## Method summary
Stratified 70/30 split (seed 42). Metrics: accuracy, per-class precision/recall/F1,
macro-F1, confusion matrix, rule count, conflicts, unclassified rows. Only pandas,
numpy and matplotlib are used; metrics are implemented by hand.

## Data
Bohanec, M. (1988) Car Evaluation [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5JP48 (CC BY 4.0)

## AI-tool disclosure
Code developed with assistance from Claude (Anthropic); AI-assisted sections are
marked in the source.
