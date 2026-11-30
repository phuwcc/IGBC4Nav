# Progress

| Stage | Status | Note |
|---|---|---|
| 0 Scaffold | done | conda env `hri` (py3.10, reused existing env; added scikit-learn, ruff), git init |
| 1 Map | done | data/places.yaml, 24 places / 2 floors, placeholder poses |
| 2 Grounding | done | normalisation + alias dict + char 2-4-gram TF-IDF + alias/attribute bonuses; revised once on dev |
| 3 Belief | done | softmax(T), entropy, Bayes, hard filter |
| 4 Questions/IG | done | templated questions, noisy answer model, IG tested against brute-force MI |
| 5 Policy | done | one run_dialogue loop for A/B/C/D |
| 6 User sim | done | eps_true, p_unknown, unknown_attrs; 10k-draw error test |
| 7 Cases + validator | done | dev 36, test 45; test frozen (sha256), one R6 fix logged |
| 8 Calibrate + freeze | done | T=0.0852, eps=0.03, tau=0.8, delta=0.01, B-dev=floor-type-area-landmark |
| 9 Grid | done | 218,700 dialogues + tau sweep; byte-identical across worker counts |
| 10 Analysis | done | tables/figures/paired bootstrap/McNemar + exploratory sensitivity |
