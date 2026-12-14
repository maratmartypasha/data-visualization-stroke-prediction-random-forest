# Stroke Prediction with Demographic and Behavioural Data Using Random Forest

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maratmartypasha/data-visualization-stroke-prediction-random-forest/blob/main/stroke_prediction.ipynb)

This project analyses which demographic, clinical and behavioural factors are linked to stroke, and compares three classifiers for predicting it: Logistic Regression, Decision Tree and Random Forest. It replicates the method of [Shobayo et al. (2023)](https://www.mdpi.com/2813-2203/2/3/34), *Prediction of Stroke Disease with Demographic and Behavioural Data Using Random Forest Algorithm* (Analytics, 2(3), 604–617).

> Final project for the **Data Analysis and Visualization** (Analisis dan Visualisasi Data) course, Information Systems, Universitas Airlangga (2025).
> **Team (Group 16):** Muhammad Raka, Marat Martypasha
> 🎥 [Presentation video (YouTube)](https://youtu.be/PECu9xR2Qdc)

---

## Data

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) on Kaggle: 5,110 patients with 10 attributes (gender, age, hypertension, heart disease, marital status, work type, residence type, average glucose level, BMI, smoking status) and a stroke label.

The classes are highly imbalanced: only **249 patients (4.87%)** had a stroke.

![Class distribution](figures/class_distribution.png)

## Workflow

1. **Missing values:** filled the 201 missing BMI values with the median.
2. **EDA:** correlation of the numeric features and stroke rate per group of each attribute.
3. **Encoding:** one-hot encoding of the categorical attributes (16 features).
4. **Class balancing:** SMOTE, from 5,110 to 9,722 rows (4,861 per class).
5. **Split:** 70% training, 15% validation and 15% test, stratified.
6. **Scaling:** StandardScaler for Logistic Regression.
7. **Modelling:** Logistic Regression, Decision Tree and Random Forest (200 trees).
8. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices and feature importance.

## Exploratory findings

Age, BMI and average glucose level are only weakly correlated with each other (r = 0.17 to 0.32).

![Correlation of numeric features](figures/correlation_heatmap.png)

Stroke rate by group:

| Factor | Group | Stroke rate |
|---|---|---|
| Age | ≤ 25 / 25–50 / 50–75 / 75–100 | 0.15% / 1.24% / 7.82% / **20.65%** |
| Hypertension | No / Yes | 3.97% / **13.25%** |
| Heart disease | No / Yes | 4.18% / **17.03%** |
| Average glucose (mg/dL) | 30–90 / 90–150 / 150–210 / 210–270 | 3.70% / 3.54% / 11.03% / **13.78%** |
| BMI | < 20 / 20–25 / 25–30 / 30–35 / > 35 | 0.56% / 3.27% / **7.14%** / 5.48% / 4.63% |
| Smoking status | Never / Smokes / Formerly smoked | 4.76% / 5.32% / **7.91%** |
| Ever married | No / Yes | 1.65% / **6.56%** |
| Gender | Female / Male | 4.71% / 5.11% |

Stroke risk rises sharply with age, and is about three to four times higher for patients with hypertension or heart disease.

## Model results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.871 | 0.868 | 0.875 | 0.872 | 0.947 |
| Decision Tree | 0.925 | 0.910 | 0.942 | 0.926 | 0.925 |
| **Random Forest** | **0.963** | **0.957** | **0.970** | **0.963** | **0.994** |

Random Forest performed best on every metric, in line with the original paper (macro F1 94%).

![ROC curves of the three models](figures/roc_curves.png)

<img src="figures/confusion_matrix_random_forest.png" alt="Random Forest confusion matrix" width="420">

**Age** is by far the most important feature in the Random Forest, followed by **average glucose level** and **BMI**.

![Top 10 feature importance, Random Forest](figures/feature_importance.png)

## Limitations

Following the original paper, SMOTE was applied to the whole dataset **before** the train/validation/test split. The test set therefore contains synthetic stroke samples created from the same patients as the training data, so the scores above are optimistic. A stricter evaluation would split the original data first, apply SMOTE to the training set only, and test on real patients.

## Repository structure

```
├── stroke_prediction.ipynb                    # full notebook with outputs
├── requirements.txt                           # Python packages used
├── docs/
│   ├── stroke_prediction_report_id.pdf        # project report (Indonesian)
│   └── stroke_prediction_slides_id.pdf        # presentation slides (Indonesian)
└── figures/                                   # figures used in this README
```

## How to run

1. Click **Open In Colab** above.
2. Download `healthcare-dataset-stroke-data.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) and upload it in Colab's **Files** panel.
3. Run all cells. If `imblearn` is missing, run `!pip install imbalanced-learn` first.

The notebook narrative is in Indonesian.

**Tech stack:** Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), matplotlib, seaborn
