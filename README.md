# Cardiovascular Disease Risk Predictor

A machine learning project that predicts the likelihood of cardiovascular disease based on a person's health and lifestyle characteristics. Built end-to-end — from raw data to a deployed interactive app — as a portfolio project to demonstrate the full ML workflow.

> ⚠️ **Disclaimer:** This is an educational/portfolio project, not a medical diagnostic tool. Predictions should never be used for real medical decisions. Consult a qualified healthcare professional for any medical concerns.

## Objective

The goal was to work through the complete machine learning pipeline — data cleaning, exploratory analysis, model comparison, hyperparameter tuning, and deployment — using a real-world health dataset, and to practice making sound, justified decisions at each step rather than just chasing the highest accuracy.

## Dataset

- **Source:** [Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) (Kaggle)
- **Size:** ~70,000 patient records, 12 input features + 1 binary target
- **Target:** `cardio` — presence (1) or absence (0) of cardiovascular disease
- **Features:** age, gender, height, weight, systolic/diastolic blood pressure, cholesterol level, glucose level, smoking status, alcohol consumption, physical activity

The dataset is not included in this repository due to size — see [Installation](#installation--setup) for how to obtain it.

## Data Cleaning

Raw data contained physiologically impossible values (e.g., blood pressure readings in the thousands, heights under 60cm). Rather than blindly deleting outliers, each was checked against realistic human ranges before removal:

- Converted `age` from days to years
- Removed rows with blood pressure outside realistic bounds, or where diastolic > systolic (~1.9% of rows)
- Removed rows with implausible height/weight values (~0.2% of rows)
- Engineered a `bmi` feature from height and weight
- Dropped the non-predictive `id` column

Total data loss from cleaning: ~2.1% of rows — small enough to preserve dataset integrity and class balance.

## Exploratory Data Analysis

Key findings from EDA (see `notebooks/01_phase1_exploration.ipynb` for full visualizations):

- **Age** and **systolic blood pressure** show a clear, strong relationship with disease risk
- **Cholesterol** shows a strong, consistent trend — disease rate roughly doubles from normal (43.5%) to well-above-normal (76.2%) cholesterol levels
- **Smoking, alcohol, and physical activity** show weak or inconsistent relationships with the target in this dataset — likely due to self-reported survey data limitations, not evidence that these factors are unimportant in reality

Correlation *does not imply causation* — these are observed patterns in the data, not medical claims.

## Models Compared

Six classification models were trained and evaluated: Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, Support Vector Machine, and Gradient Boosting.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.725 | 0.750 | 0.665 | 0.705 |
| KNN | 0.695 | 0.696 | 0.681 | 0.689 |
| Decision Tree | 0.641 | 0.640 | 0.625 | 0.632 |
| Random Forest | 0.711 | 0.711 | 0.700 | 0.705 |
| SVM | 0.732 | 0.759 | 0.672 | 0.713 |
| **Gradient Boosting** | **0.733** | **0.752** | **0.689** | **0.719** |

Models were also compared via 5-fold stratified cross-validation to confirm results were stable, and across a range of classification thresholds (0.3–0.6) to understand the precision/recall trade-off — since in a medical screening context, missing a true disease case (false negative) carries more real-world cost than a false alarm.

## Final Model

**Gradient Boosting** was selected — it had the best or near-best performance across nearly every metric and threshold tested. Hyperparameters were tuned via `GridSearchCV` with 5-fold cross-validation:

- `n_estimators=300`
- `learning_rate=0.1`
- `max_depth=3`

Tuning improved cross-validated F1 only marginally (0.720 → 0.722) over default settings — evidence the default configuration was already close to this dataset's practical ceiling.

**Final test-set performance:** Accuracy 0.733, Precision 0.750, Recall 0.691, F1 0.720

### Feature Importance

The model relies heavily on just three features:

| Feature | Importance |
|---|---|
| Systolic BP (`ap_hi`) | 71.9% |
| Age | 12.9% |
| Cholesterol | 7.4% |

This aligns with established cardiovascular risk factors, which is reassuring evidence the model learned genuine medical signal rather than noise.

## Streamlit App

A simple interactive app (`app.py`) lets users enter health metrics and get a live risk prediction with probability.

**Run locally:**
```bash
streamlit run app.py
```

**Live demo:** _[add your deployed Streamlit Community Cloud link here once deployed]_

## Project Structure

```
cardio-disease-ml/
├── data/
│   └── cardio_train.csv        # not included — see setup instructions
├── models/
│   └── gradient_boosting_final.pkl
├── notebooks/
│   └── 01_phase1_exploration.ipynb
├── src/
│   ├── preprocessing.py        # reusable data cleaning function
│   └── train.py                # end-to-end training script
├── app.py                      # Streamlit application
├── requirements.txt
└── README.md
```

## Installation & Setup

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd cardio-disease-ml
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\Activate.ps1
   # Mac/Linux: source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) and place `cardio_train.csv` inside the `data/` folder.

5. (Optional) Retrain the model:
   ```bash
   cd src
   python train.py
   ```

6. Run the app:
   ```bash
   streamlit run app.py
   ```

## Limitations

- This dataset relies on self-reported lifestyle data (smoking, alcohol, activity), which likely explains the weak signal from those features
- The model's ceiling performance (~72% F1) reflects the limits of this specific feature set — real cardiovascular risk depends on many factors not captured here (genetics, family history, diet detail, medication, etc.)
- This project is for educational and portfolio purposes only, and must not be used for real medical decision-making

## Tech Stack

Python, pandas, scikit-learn, matplotlib, seaborn, Streamlit, joblib