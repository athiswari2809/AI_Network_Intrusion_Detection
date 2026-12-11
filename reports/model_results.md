# Model Results (UNSW-NB15, cleaned train/test)

## Isolation Forest (anomaly detection)
- Trained on Normal rows only (41,328 rows): 200 trees, max_samples 256, seed 42.
- Threshold from held-out normal validation rows (target false-positive rate 5%). Test data not used for tuning.
- Feature set chosen on validation ROC-AUC: reduced (56 features) 0.791 vs all (61) 0.748.
- Test (53,915 rows, 37.6% attacks): ROC-AUC 0.724, PR-AUC 0.581 (baseline 0.376), precision 0.632, recall 0.195, F1 0.298, false-positive rate 0.068.
- Per-class flag rate: Generic 72.3%, Backdoor 32.2%, Analysis 31.4%, Worms 15.9% (44 rows), DoS 14.2%, Fuzzers 9.3%, Exploits 8.3%, Reconnaissance 0.9%, Shellcode 0.0%. Normal 6.8%.
- Limitation: weak standalone detector on this dataset. Most attack classes look like normal flows in these features. One random seed.