folder structure after train:
```commandline
rdm_frst_rgrs_5fold/
├── original_train_pairs.json
├── original_val_pairs.json
├── original_test_pairs.json
├── cv_summary.json
├── cv_summary.txt
├── fold_1/
│   ├── train_pairs.json
│   ├── val_pairs.json
│   ├── random_forest_fold_1.joblib
│   ├── val_metrics.json
│   ├── fold_summary.json
│   ├── summary.txt
│   └── val_predictions/
├── fold_2/
├── fold_3/
├── fold_4/
├── fold_5/
└── test_results/
    ├── fold_1_test_metrics.json
    ├── fold_2_test_metrics.json
    ├── ...
    ├── test_summary.json
    ├── test_summary.txt
    └── fold_1_predictions/
```