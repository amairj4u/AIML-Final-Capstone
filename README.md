# Early Intervention Claims Triaging System

**Workers Compensation Capstone Project**

## Executive summary

**Project overview and goal.** In workers compensation insurance, a small number
of claims grow into very expensive, long running cases. These few claims drive
most of the total cost. The earlier an insurer notices that a claim is likely to
become serious, the sooner it can step in with help such as a nurse case manager
or a return to work plan, which leads to better outcomes for the injured worker
and lower cost for the insurer. The goal of this project is to flag the claims
most likely to become high cost, soon after they are filed, using only information
known early in the life of a claim.

**What we built.** We cleaned a dataset of 54,000 real workers compensation
claims, created features that describe each claim at the time it is reported, and
trained six machine learning models to sort new claims into high risk and low
risk. We compared the models on a fair measure, chose the best one, and tuned it to
catch as many high risk claims as possible.

**Findings.** The best model was Gradient Boosting, which correctly ranked a high
risk claim above a low risk one about 77 percent of the time; Random Forest,
Logistic Regression, and a Support Vector Machine were all close behind. After
tuning the model to favour catching high risk claims, it flagged about 70 percent
of the truly high risk claims. Across every model, the clearest early warning signs
of a high risk claim were the same three things:

- the injury description mentions a serious injury (for example a fracture, burn,
  crush, or amputation),
- the worker has higher weekly wages, and
- the claim was reported a long time after the accident happened.

**Results and conclusion.** Early claim information does carry a useful signal.
Even these simple models can flag a large share of the claims that go on to become
expensive, which gives an insurer a practical way to prioritize attention on the
claims where early help matters most. The models are not perfect, and some claims
they flag turn out routine, but for this purpose that is an acceptable trade off: a
flagged claim simply gets a closer look, while a missed one loses the chance for
early help.

**Next steps.** Add more detail from the injury description, try more advanced
models (such as Random Forest or Gradient Boosting), and tune how cautious the
system is so the insurer can balance catching high risk claims against raising too
many false alarms.

## Rationale

Why does this matter? When a worker is injured on the job, the insurer opens a
claim and begins paying for medical care and lost wages. Most claims are small and
close quickly. But a minority become severe, with permanent disability, long term
treatment, or legal disputes, and these absorb the majority of the money the
insurer pays out. Today, claims are often reviewed by hand, and a serious claim is
sometimes only recognized once it has already escalated, which is the most
expensive time to act. A system that points to the risky claims on day one lets the
insurer act while early help can still change the outcome.

## Research question

Can early stage workers compensation claims data reliably predict which claims will
become high cost, so each new claim can be flagged as high risk or low risk soon
after it is filed?

## Data

The project uses the Actuarial Loss Prediction dataset of workers compensation
claims. It contains 54,000 claims. Each row is one claim and includes the worker
details (age, gender, marital status, dependents), job details (weekly wage, hours,
full or part time), a short text description of the injury, the insurer first cost
estimate, and the final total cost of the claim.

**Download link (direct, no login required):**
https://raw.githubusercontent.com/chihangs/insurance_claims/main/train.csv

This is a public copy of the dataset. The original source is the Kaggle Actuarial
Loss Estimation competition
(https://www.kaggle.com/competitions/actuarial-loss-estimation), whose own data
page needs a free Kaggle account; the direct link above provides the same file
without one. Save the file as `data/train.csv`. A copy is already included in this
project.

**Defining high risk.** The dataset has no ready made high risk label, so we
created one: a claim is labelled high risk if its final cost is in the top 10
percent of all claims. The cost columns are then removed from the model inputs so
the model cannot simply read the answer; it has to predict risk from the early
information only.

**Data cleaning.** We removed duplicate rows, converted the accident and report
dates into real dates, treated a small number of invalid ages (recorded as zero) as
missing and filled them with the median age, and filled a few missing marital
status values with the most common value. We reviewed outliers in the cost and wage
columns: the very high cost claims are genuine and are the point of the project, so
we kept them, while a handful of extreme wage values were capped to reduce the
effect of likely data errors. After cleaning there were no missing values.

## Methodology

**Features.** We built features that are known early in a claim, such as the delay
between the accident and the report, the day and month of the accident, the number
of dependents, the length of the injury description, the body part involved, and
simple flags for serious injury words. Category fields such as gender and body part
were converted into numeric indicator columns.

**Validation.** Models were trained on a training set and judged on a separate test
set they had never seen. During tuning we used 5 fold cross validation, which tests
each setting on five different slices of the training data and averages the result,
giving a more reliable choice than a single split. We used GridSearchCV to
automatically search a range of settings (hyperparameters) for each model and keep
the best.

**Evaluation metric and why.** The data is imbalanced: only about 10 percent of
claims are high risk. Plain accuracy is misleading here, because a lazy model that
calls every claim low risk would still be about 90 percent accurate while catching
none of the claims we care about. So we focus on two measures instead:

- **Recall on high risk claims** is the share of truly high risk claims the model
  catches. This is the most important business number, because missing a high risk
  claim means losing the chance to intervene early.
- **ROC AUC** measures how well a model ranks claims from least to most risky. It is
  a fair single score for an imbalanced problem, so we used it to tune and to rank
  the models.

**Models.** We trained and tuned six classification models: four single models
(Logistic Regression, Decision Tree, K Nearest Neighbors, and a Support Vector
Machine) and two ensemble models that combine many trees (Random Forest and
Gradient Boosting). Where the model allows it, we told it to pay extra attention to
the rare high risk class (balanced class weights).

**Decision threshold.** A model flags a claim as high risk when its risk score
passes a threshold. The default threshold (0.5) is tuned for accuracy, not for
catching a rare class, so after choosing the best model we lowered its threshold,
using the training data only, to reach a target recall of about 70 percent. The
right threshold is a business choice about how many claims the team can review.

## Model evaluation and results

Results on the held out test set, ordered by ROC AUC (recall and precision shown at
the default threshold):

| Model | ROC AUC | Recall (high risk) | Precision (high risk) | F1 (high risk) |
|---|---|---|---|---|
| Gradient Boosting | 0.77 | 0.03 | 0.44 | 0.06 |
| Random Forest | 0.77 | 0.58 | 0.23 | 0.33 |
| Logistic Regression | 0.77 | 0.69 | 0.20 | 0.31 |
| SVM | 0.75 | 0.69 | 0.18 | 0.29 |
| Decision Tree | 0.74 | 0.61 | 0.22 | 0.32 |
| KNN | 0.72 | 0.00 | 1.00 | 0.01 |

**Reading the results.** The top four models (Gradient Boosting, Random Forest,
Logistic Regression, SVM) all rank claims about equally well, with ROC AUC near
0.77. Recall at the default threshold differs a lot, though, and this is the key
lesson of the comparison:

- Gradient Boosting has the best ranking (ROC AUC) but almost never flags a high
  risk claim at the default threshold, because it is not told to focus on the rare
  class. Lowering its threshold fixes this: at a threshold chosen for about 70
  percent recall, it catches roughly 70 percent of true high risk claims (precision
  about 0.21). This is the final model.
- Logistic Regression, SVM, Random Forest, and the Decision Tree catch a good share
  of high risk claims out of the box thanks to balanced class weights.
- KNN ranks claims reasonably but cannot be told to focus on the rare class, so it
  needs the same kind of threshold adjustment before it is useful.

Precision is low across the board, which is expected when the target is rare and we
deliberately favour catching high risk claims: the models cast a wide net, so many
flagged claims turn out routine. For this use case that is acceptable, because a
flagged claim just receives a closer review.

## Findings

Stated plainly, for a non technical reader:

- **A small group of claims drives the cost.** About 1 in 10 claims becomes high
  cost, and those are the ones worth extra early attention.
- **Three early signals stand out.** A claim is more likely to become expensive when
  the injury description mentions a serious injury, when the worker earns higher
  wages, and when the claim was reported well after the accident.
- **The signal is usable on day one.** Using only early information, the tuned best
  model catches about 70 percent of the high risk claims. This is a strong starting
  point for routing claims to the right level of attention.
- **Actionable use.** The insurer could use the model score to automatically send
  the highest risk new claims to a nurse case manager or senior adjuster, while
  letting clearly low risk claims follow a lighter, faster path. Late reported
  claims and claims with serious injury words are especially worth an early review.

## Next steps and recommendations

- **Use the injury description more fully.** Right now we only flag a few serious
  words. Reading the full description (for example the injury type and cause) should
  add a lot of signal.
- **Build on the ensemble models.** Gradient Boosting and Random Forest gave the
  best ranking; newer boosting libraries such as XGBoost or LightGBM, with more
  tuning, are the natural next step.
- **Tune how cautious the system is.** By adjusting the cut off (as we did for the
  best model), the insurer can choose the balance between catching more high risk
  claims and raising fewer false alarms, depending on how much review capacity it
  has.
- **Add the insurer first estimate.** Testing whether the adjuster first cost guess
  improves the prediction would show how much the model adds on its own.

## Project structure

```
workers-comp-claims-triage/
├── README.md
├── data/
│   └── train.csv
├── notebooks/
│   ├── 1_eda_and_data_cleaning.ipynb
│   └── 2_modeling_and_evaluation.ipynb
└── presentation/
    └── Workers_Comp_Claims_Triage.pptx
```

## Notebooks and presentation

- [Notebook 1: EDA and data cleaning](notebooks/1_eda_and_data_cleaning.ipynb) -
  loads the data, cleans it, analyzes outliers, builds the features and the high
  risk label, and explores the data with visualizations. It saves a processed data
  file (`data/claims_processed.csv`) that the second notebook uses.
- [Notebook 2: Modeling and evaluation](notebooks/2_modeling_and_evaluation.ipynb) -
  trains and tunes the six models with cross validation and grid search, compares
  them, tunes the decision threshold, and interprets the best one.
- [Presentation](presentation/Workers_Comp_Claims_Triage.pptx) - a short,
  non technical slide deck that summarizes the problem, findings, and
  recommendations.

## How to run

1. Install the requirements: pandas, numpy, matplotlib, seaborn, plotly,
   scikit-learn, and jupyter.
2. Make sure `data/train.csv` is present (it is included; the download link above
   provides a fresh copy if needed).
3. Run the notebooks in order:

```
jupyter notebook notebooks/1_eda_and_data_cleaning.ipynb
jupyter notebook notebooks/2_modeling_and_evaluation.ipynb
```

Run Notebook 1 first, because it creates the processed data file that Notebook 2
reads.

Link to the [notebook1](https://github.com/amairj4u/AIML-Final-Capstone/blob/main/workers-comp-claims-triage/notebooks/1_eda_and_data_cleaning.ipynb)
Link to the [notebook2](https://github.com/amairj4u/AIML-Final-Capstone/blob/main/workers-comp-claims-triage/notebooks/2_modeling_and_evaluation.ipynb)
