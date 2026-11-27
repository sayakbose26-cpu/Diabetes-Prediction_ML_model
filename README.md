# Diabetes Prediction

A Machine Learning project that predicts whether a person is likely to have diabetes based on medical and lifestyle-related features.

## 🧠 Project Overview

This project uses machine learning classification algorithms to predict diabetes.

The model takes features such as:

- Age
- Hypertension
- Heart Disease
- Smoking History
- BMI
- HbA1c Level
- Blood Glucose Level

The trained model predicts:

- `0` → No Diabetes
- `1` → Diabetes

The project also provides the probability/confidence of the prediction.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Joblib

## 📊 Classification Report

### XGBoost

```text
              precision    recall  f1-score   support

           0       1.00      1.00      1.00       ...
           1       1.00      1.00      1.00       ...

    accuracy                           1.00       ...
   macro avg       1.00      1.00      1.00       ...
weighted avg       1.00      1.00      1.00       ...
```

### LightGBM

```text
              precision    recall  f1-score   support

           0       1.00      1.00      1.00       ...
           1       1.00      1.00      1.00       ...

    accuracy                           1.00       ...
   macro avg       1.00      1.00      1.00       ...
weighted avg       1.00      1.00      1.00       ...
```

> Note: The exact classification report can vary depending on the train/test split and model configuration.

## 🔮 Sample Prediction

### Input

```text
Age: 45
Hypertension: 0
Heart Disease: 0
Smoking History: never
BMI: 27.5
HbA1c Level: 5.8
Blood Glucose Level: 120
```

### Output

```text
================================
       DIABETES PREDICTION
================================

Prediction: No Diabetes
Probability: 12.43%

================================
```

Another example:

```text
Age: 62
Hypertension: 1
Heart Disease: 1
Smoking History: former
BMI: 31.8
HbA1c Level: 7.2
Blood Glucose Level: 180
```

```text
================================
       DIABETES PREDICTION
================================

Prediction: Diabetes
Probability: 94.67%

================================
```

## 🚀 How to Run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm joblib
```

Train the model:

```bash
python train.py
```

Run prediction:

```bash
python predict.py
```

## 📁 Dataset

The project uses a diabetes prediction dataset containing medical and lifestyle-related information.

## 🎯 Features

- Binary diabetes classification
- XGBoost and LightGBM models
- Prediction probability
- Simple command-line prediction
- Saved trained model using Joblib

## ⚠️ Disclaimer

This project is for educational and machine learning purposes only. It is not intended to provide medical diagnosis or replace professional medical advice.
