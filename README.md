# Heart Disease Prediction Using Machine Learning

## Project overview

A from-scratch heart disease analysis and prediction project built around the UCI Cleveland Heart Disease dataset. The source data contains **303 patient records**, **13 clinical attributes**, and a diagnosis target. The workflow takes the data from manual parsing and clinical-data preparation through statistical exploration, model training, validation, and interactive patient-level prediction.

The core data and model logic is **100% pure Python**, using the standard library (including `math`, `os`, and `json`) with explicit loops and basic data structures. Raw Matplotlib primitives provide plots, and Streamlit provides the interactive Spatial UI. The project does not rely on external machine-learning or data-analysis libraries.

## Repository structure

```text
.
├── .streamlit/
│   └── config.toml
├── app.py
├── data/
│   ├── final_cleaned_heart_03nov.csv
│   ├── processed.cleveland.data
│   └── processed_heart_27aug.csv
├── heart_disease_ml.ipynb
├── ml_engine.py
├── README.md
└── requirements.txt
```

- `data/processed.cleveland.data` is the original comma-separated Cleveland dataset.
- `data/processed_heart_27aug.csv` and `data/final_cleaned_heart_03nov.csv` are processed dataset exports created by the notebook.
- `heart_disease_ml.ipynb` is the exploratory, mathematical, and modeling walkthrough.
- `ml_engine.py` contains reusable data preparation, statistical, model-training, validation, and inference functions.
- `app.py` provides the Streamlit timeline and live patient simulator.
- `.streamlit/config.toml` configures the light Spatial UI theme.

## Pipeline and mathematical architecture

### Data preparation and feature engineering

The engine reads the Cleveland data line by line, splits each record on commas, converts numeric fields explicitly, stores missing markers as `None`, and maps the original diagnosis values to a binary target (`0` for no disease and `1` for disease).

The preparation workflow includes:

- Manual missing-value inspection and imputation. Missing `ca` values use the median; missing `thal` values use the mode so the imputed values remain valid discrete clinical categories.
- Row-by-row duplicate detection and removal.
- Explicit categorical mappings with a fallback code and a record of unseen category values.
- Dynamically fitted one-hot columns that can expand when a new category appears.
- A clinical `risk_factor` derived from cholesterol, maximum heart rate, their ratio and interaction, and percentile ranks. In simplified form:

  ```text
  ratio_score       = 100 × (chol / thalach) / maximum_observed_ratio
  interaction_score = 100 × ((chol / 200) × (150 / thalach)) / maximum_observed_interaction
  percentile_score  = 0.4 × chol_percentile + 0.6 × (100 - thalach_percentile)
  risk_factor       = 0.25 × ratio_score + 0.25 × interaction_score + 0.50 × percentile_score
  ```

- Manually calculated Z-score, Min-Max, and Robust scaling. Robust scaling uses `(x - median) / IQR`.
- IQR-based Winsorization, percentile capping, and `log1p` comparisons for skewed continuous measurements.
- A deterministic, stratified 80/20 training and holdout split.

### Statistical diagnostics and visual analysis

The notebook and application include manual summary statistics, Pearson correlations and ordinary-least-squares trendlines, category frequency analysis, and feature-versus-target comparisons. Visuals are drawn with raw Matplotlib commands and patches, including:

- Manually binned distributions and IQR box plots with calculated quartiles, fences, whiskers, and outlier points.
- Gaussian KDE violin distributions using a Silverman-rule bandwidth.
- A missingness context map that highlights missing cells in the original records.
- Correlation matrices and ROC curves drawn from manually calculated values.
- Chi-square independence tests. The chi-square statistic is computed from observed and expected contingency-table counts; the upper-tail probability is approximated by Simpson's numerical integration of the chi-square density.
- Variance Inflation Factor (VIF) diagnostics. Each predictor is regressed on the remaining predictors using normal equations, solved with Gaussian elimination and partial pivoting.
- IQR and Z-score outlier comparisons, category-frequency charts, and confusion-matrix error breakdowns.

### From-scratch classifiers

All model implementations use Python data structures and explicit calculations:

| Classifier | Core method |
|---|---|
| **Logistic Regression** | Sigmoid probabilities trained by batch gradient descent with binary cross-entropy loss. |
| **Decision Tree (CART)** | Recursive threshold splits selected by Gini impurity or entropy reduction; includes decision paths and feature importance. |
| **Random Forest** | Bootstrap samples, randomized feature subspaces, multiple decision trees, and majority voting. |
| **Gradient-Boosted XGBoost** | Sequential shallow trees fitted to logistic-loss gradients and Hessians, with L2 regularization and split-gain penalty. |
| **Soft-Margin SVM** | Linear classifier optimized with sub-gradient descent on a regularized hinge-loss objective; margins are sigmoid-calibrated for probability-style ranking. |
| **Polynomial & RBF Kernel SVM** | Dual soft-margin optimization with manual SMO-style alpha updates, hand-built polynomial/RBF Gram matrices, support-vector accounting, and ROC metrics. |
| **KD-Tree k-NN** | Euclidean nearest-neighbor search with median splitting, bounding-hyperplane pruning, exact brute-force parity checks, and inverse-distance tie-breaking. |
| **Regularized MLP (BatchNorm + Dropout)** | Configurable feed-forward network with mini-batch backpropagation, exact batch-normalization gradients, deterministic inverted dropout, and Bayesian-selected architecture and training settings. |
| **Leakage-Free OOF Stacking Meta-Ensemble** | Six diverse base learners generate five-fold out-of-fold probabilities for an L2-regularized logistic meta-learner, then refit on the full training partition. |

### Tuning and validation

The validation suite includes:

- Manual stratified five-fold grid search for Decision Tree settings.
- **Elbow Method Optimization** for k-NN: five-fold stratified evaluation over candidate neighbor counts, holdout error reporting, and geometric knee selection with fold-variance tie-breaking.
- **Gaussian-Process Bayesian Optimization**: a pure-Python RBF surrogate with partial-pivot Gaussian elimination and Expected Improvement searches 12 neural-network configurations against five-fold stratified validation.
- **Epoch-Level Train/Validation Diagnostics**: record binary cross-entropy after every epoch for plain and regularized MLPs using an internal stratified training split, with the independent holdout reserved for final evaluation.
- **Leakage-Free OOF Stacking**: create one held-out probability vector per training record from fold-isolated Logistic Regression, tuned CART, Random Forest, tuned XGBoost, RBF SVM, and regularized MLP models; fit the logistic meta-learner and calibrate its decision threshold using OOF training features only.
- **DL vs. Classical Overfitting Benchmark**: compare training and holdout accuracy, generalization gaps, precision, recall, F1-score, and AUC-ROC, with fold stability and transparent notes about small-sample tabular generalization.
- Deterministic LCG-based random search over XGBoost rounds, learning rate, depth, regularization, and split penalty. Candidate models are ranked by mean cross-validation accuracy and F1-score, then the selected configuration is retrained on the training split.
- Manual accuracy, precision, recall, F1-score, and confusion-matrix calculations.
- Manual ROC construction from descending score thresholds, trapezoidal AUC calculation, and Youden's `J = TPR - FPR` operating-threshold selection.
- Holdout ROC comparisons for Logistic Regression, Decision Tree, Random Forest, tuned XGBoost, and Soft-Margin SVM.
- Holdout accuracy, F1-score, AUC-ROC, and free/bounded support-vector distributions for linear, polynomial, and RBF dual SVMs.
- Side-by-side SVM, KD-Tree k-NN, and CART metrics include accuracy, precision, recall, specificity, F1-score, measured inference latency, and interpretability notes.
- **2D Decision Boundary Diagnostics** project observations onto the two most discriminative clinical features and compare RBF margins, k-NN neighborhoods, and CART partitions with raw Matplotlib primitives.

The threshold comparison makes the sensitivity and false-alarm trade-off explicit: lowering a decision threshold can detect more positive cases while also increasing false positives. A threshold should be selected with the intended clinical context in mind.

## Spatial UI Streamlit application

`app.py` presents the pipeline in a frosted, glassmorphic Spatial UI with a light background, translucent cards, subtle borders, and a consistent blue/teal/coral palette. The theme is configured in `.streamlit/config.toml`.

The app has two workspace modes:

- **Milestone Timeline Explorer** — browses the data preparation, diagnostic, visualization, model, tuning, and validation views, including kernel SVM comparisons, KD-Tree k-NN, elbow optimization, 2D decision boundaries, MLP diagnostics, Bayesian architecture search, epoch loss curves, and OOF stacking audits.
- **Live Clinical Risk Simulator** — accepts the Cleveland clinical attributes, applies the fitted preprocessing and scaling steps, and presents the Out-of-Fold Stacking Meta-Ensemble as the flagship prediction alongside Logistic Regression, the tuned Decision Tree, Random Forest, XGBoost, Soft-Margin SVM, RBF Kernel SVM, elbow-selected k-NN, and the Bayesian-tuned regularized MLP. The simulator also displays the engineered risk factor, model probabilities or votes where available, a Decision Tree path, and SVM signed margins.

This project is an educational and analytical demonstration, not a medical device. Its predictions are not a substitute for professional medical assessment.

## Quickstart and local setup

Use Python 3.10 or later. From the repository root, create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit matplotlib jupyter ipykernel
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

Launch the interactive application:

```bash
streamlit run app.py
```

Open the notebook interactively:

```bash
jupyter notebook heart_disease_ml.ipynb
```

To execute all notebook cells in place and save their outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace heart_disease_ml.ipynb
```

The model and statistical implementations do not import or rely on scikit-learn, pandas, NumPy, SciPy, Seaborn, or the XGBoost package. Matplotlib is used for plotting and Streamlit for the interface. The current `requirements.txt` contains a NumPy entry, but it is not used by the notebook, engine, or application.
