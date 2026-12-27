# Home loan default risk

Across 307,511 historical loan applications, 8.07% of borrowers defaulted. Predicting repayment for everyone would give 91.93% accuracy and miss every default. This analysis compares how well six models rank applicants by risk and measures the trade-off between missed defaults and false alarms.

[Read the analysis](HomeLoanDefault.ipynb) or [run it from the command line](RunHomeLoan.py). Section 7.9 of the notebook includes the data analysis, model comparison, risk segments and limitations.

## Model selection

Six history files were aggregated to one row per applicant. The resulting 165 features include external scores, previous refusals and installment payment history. The stratified split reserved 184,506 applicants for training, 61,502 for validation and 61,503 for testing.

| Model | Validation average precision | Validation ROC-AUC |
|---|---:|---:|
| Histogram gradient boosting | 0.2573 | 0.7692 |
| Tuned LightGBM | 0.2565 | 0.7704 |
| LightGBM | 0.2564 | 0.7699 |
| Logistic regression | 0.2408 | 0.7607 |
| Random forest | 0.2311 | 0.7530 |
| Constant baseline | 0.0807 | 0.5000 |

Tuned LightGBM scored the validation set in 1.14 seconds in the original benchmark, compared with 1.86 seconds for histogram boosting. Its average precision was within 0.001 of the leader. The notebook keeps that selection fixed across machines and chooses the cutoff that maximizes validation F1.

## Held-out results

At a cutoff of 0.177156, the model flagged 6,487 applicants. Of those, 1,839 defaulted and 4,648 did not. It missed another 3,126 defaults.

| Average precision | ROC-AUC | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0.2690 | 0.7722 | 28.35% | 37.04% | 0.3212 |

A flagged borrower was 3.51 times as likely to default as the average borrower in the test set. Most defaults still fell below the cutoff. False positive rates also varied by age and recorded gender. Historical outcomes exclude rejected applicants, and some early summaries used the entire sample. Independent validation on a later cohort is needed before using the scores in lending decisions.

## Reproduce the analysis

Use Python 3.13 and an isolated environment. Place the seven Home Credit Default Risk files under the following paths. Obtain the data separately under the dataset provider's terms.

```text
data/Data/
    application_train.csv
    bureau.csv
    bureau_balance.csv
    credit_card_balance.csv
    installments_payments.csv
    POS_CASH_balance.csv
    previous_application.csv
```

Run from the repository root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe RunHomeLoan.py --output runs/first
```

Use a fresh output directory for each run. Pass `--data` to point to a different input directory. The runner saves the fitted pipelines and metrics under `step6_results` and the interpretation reports under `step7_results` inside the chosen directory.

For interactive use, launch `python -m jupyter lab` in the activated environment and run the notebook in order. Interactive runs write both results folders in the repository root and can overwrite earlier results. Keep executed notebooks local because cell outputs can contain applicant records.

## Optional experiments

The [validation experiments](efficiency/) use the notebook's training and validation split. They explore review capacity, feature engineering, blending and Optuna. Their results are separate from the held-out benchmark.

Run the notebook first to populate the root results folders. Install `experiments.txt` with pip, then run these commands in order from the repository root using the same environment. Load only model files generated locally from trusted code.

```powershell
python efficiency/build.py
python efficiency/improve.py
python efficiency/improve_features.py
python efficiency/cv_train.py
python efficiency/cv_verify.py
python efficiency/blend_train.py
python efficiency/blend_train.py --full
python efficiency/blend_train.py --optuna
python efficiency/optuna_verify.py
```

Run `python -m unittest discover -s tests` to check the notebook structure and review queue logic without the dataset.
