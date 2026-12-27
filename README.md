# Titanic_dataset
Titanic ML pipeline: Cleaned raw data, handled age outliers using standard deviation limits, conducted categorical One-Hot encoding, and designed exploratory data visualizations.
Welcome to my Titanic dataset project! This repository contains a complete pipeline that prepares the Titanic passenger list for predictive machine learning models.

## 📌 Overview
The goal of this project is to clean, visualize, and encode passenger features to predict survival. I have focused heavily on thorough data cleaning and outlier handling to construct a high-quality dataset, ensuring reliable subsequent model training.

---

## 🛠️ Data Processing & Pipeline Stages

### 1. Data Cleaning & Feature Selection
* **Redundant Feature Removal:** Dropped `Name`, `Ticket`, and `Cabin` because they contain too many highly unique categories that can cause machine learning models to overfit.
* **Imputation:** Handled missing data by imputing missing values in the `Age` column using the column's mean.
* **Row Filtering:** Excluded rows with missing values in `Embarked` (accounting for only 0.22% of the dataset).

### 2. Statistical Outlier Removal (The Empirical Rule)
To ensure extreme age outliers didn't bias our predictive analysis, I applied a statistical threshold based on standard deviation:
* **Mean Age:** 29.64 years
* **Standard Deviation (\sigma):** 12.97 years
* **Retained Bound Range (Mean ± 2\sigma):** 3.71 to 55.58 years
* **Impact:** Reduced dataset size from 891 records to **821 highly consistent rows** (excluding infants < 3.7 years and seniors > 55.6 years).

### 3. Exploratory Data Analysis (EDA)
Through Seaborn visualizations, key historical insights were verified:
* **Gender Advantage:** Female passengers show a significantly higher rate of survival than males.
* **Socio-Economic Class Priority:** First-class passengers (`Pclass = 1`) had much higher survival probabilities compared to lower classes.
* **Age Density:** Younger demographics and children show a sharp spike in survival rates.

### 4. Categorical Feature Encoding
To feed this information into machine learning models, categorical text columns were converted to clean mathematical indicators using One-Hot Encoding via `pd.get_dummies()`:
* Converts `Sex` and `Embarked` into logical binary flags (e.g. `Sex_male`, `Embarked_Q`, `Embarked_S`).
* Avoids multicollinearity (the dummy variable trap) by using `drop_first=True`.

---

## 🚀 Next Steps / Project Roadmap
Now that data preprocessing is complete, I am transitioning into the next phase of the project:
- [ ] **Feature Engineering:** Calculate family size metrics using `SibSp` (siblings/spouses) and `Parch` (parents/children).
- [ ] **Data Splitting:** Divide `df_encoded` into training and testing subsets using `train_test_split`.
- [ ] **Model Selection:** Train baseline models (Logistic Regression, Random Forest Classifier) and evaluate accuracy scores.
