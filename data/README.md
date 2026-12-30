# Data

Datasets are not redistributed here. Download them and place them in this folder:

| File | Source | Used by |
| --- | --- | --- |
| `dataset_B_05_2020.csv` | Web Page Phishing Detection dataset, Hannousse & Yahiouche (2021), Mendeley Data: https://data.mendeley.com/datasets/c2gw7fy2j4/3 | `paper_experiments/`, `real_data_pipeline.py`, `statistical_validation.py`, `opacus_validation.py` |
| `private-phishing4.mbox` | Nazario phishing corpus | `validate_email_assumptions.py`, `real_rq3_pipeline.py` |
| `ham_corpus/easy_ham*/` | SpamAssassin public corpus (`20021010_easy_ham.tar.bz2`, `20030228_easy_ham_2.tar.bz2`), extracted here | `real_rq3_pipeline.py` |
