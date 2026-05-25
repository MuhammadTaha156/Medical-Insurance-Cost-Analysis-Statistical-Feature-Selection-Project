# Medical Insurance Cost Analysis & Statistical Feature Selection Pipeline

This project focuses on the comprehensive End-to-End Exploratory Data Analysis (EDA), Data Cleaning, Feature Engineering, and Statistical Feature Selection of a Medical Insurance dataset. The objective is to analyze customer demographics and health profiles to understand what factors drive healthcare insurance charges and prepare a fully optimized data pipeline for Machine Learning models.

## 🚀 Key Project Highlights
* **Exploratory Data Analysis (EDA):** Discovered distribution patterns, outliers, and skewness across client characteristics using visualization tools.
* **Feature Engineering:** Built custom categories like continuous-to-categorical transformations (`bmi_category`) and dummy variable encodings.
* **Feature Scaling:** Handled column dominance via `StandardScaler` (Z-score normalization) to avoid algorithmic bias.
* **Statistical Feature Selection:** Implemented **Pearson Correlation Coefficient** for continuous variables and **Chi-Square Test of Independence** for categorical features to keep only the statistically significant drivers of insurance cost.

---

## 📊 Dataset Overview
The dataset contains information on historical consumer profiles for healthcare costs:
* `age`: Age of the primary beneficiary.
* `sex`: Insurance contractor gender (female, male).
* `bmi`: Body Mass Index, providing an understanding of body weight relative to height.
* `children`: Number of children/dependents covered by health insurance.
* `smoker`: Smoking status (yes, no).
* `region`: The beneficiary's residential area in the US (northeast, northwest, southeast, southwest).
* `charges`: Individual medical costs billed by health insurance (Target Variable).

---

## 🛠️ Project Pipeline Structure

### 1. Exploratory Data Analysis (EDA)
* Plotted continuous data distributions (`age`, `bmi`, `charges`) using **Seaborn Histograms** and **KDE plots**.
* Tracked category distributions via **Countplots** (`children`, `sex`, `smoker`).
* Checked numerical feature distributions and potential outliers using **Boxplots**.
* Reviewed early linear trends with an interactive matrix heatmap.

### 2. Data Cleaning & Encoding
* **Deduplication:** Identified and dropped duplicate records to safeguard model integrity.
* **Label Encoding:** Converted binary columns (`sex`, `smoker`) into numerical values (`is_Male`, `is_smoker`).
* **One-Hot Encoding:** Encoded nominal regional values (`region_northeast`, etc.) into distinct binary representations.

### 3. Feature Engineering
* Transformed continuous BMI integers/floats into distinct risk groups using `pd.cut()`: `Underweight`, `Normal`, `Overweight`, and `Obese`.
* Performed dummy variable conversion on engineered categorical segments to match mathematical criteria for ML regressions.

### 4. Feature Scaling (Z-score Standardization)
* Scaled skewed multi-scale values (`age`, `bmi`, `children`) to a uniform range using **`StandardScaler`** where $\mu = 0$ and $\sigma = 1$.
* This protects distance/gradient-based learning algorithms from becoming biased by large raw numbers.

### 5. Advanced Feature Selection & Statistical Tests
To drop noisy indicators and extract optimal features, the project incorporates advanced mathematical validations:
* **Pearson Correlation:** Applied `scipy.stats.pearsonr` to extract precise relationship coefficients against continuous `charges`. (Revealed `is_smoker` with a high positive correlation of **~0.79**).
* **Chi-Square Contingency Test:** Implemented `chi2_contingency` on binned target metrics versus categorical dimensions to evaluate dependencies based on $p\text{-value} < 0.05$ (Alpha threshold), eliminating non-impactful categories.

---

## 🎯 Final Processed Dataset Features
After cross-verifying dependencies through statistics, the optimal feature subspace selected for downstream modeling consists of:
`['age', 'is_Male', 'bmi', 'children', 'is_smoker', 'region_southeast', 'bmi_category_Obese', 'charges']`

---

## 💻 Technical Stack Used
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn
* **Statistical Analysis:** SciPy (`scipy.stats`)
* **Preprocessing:** Scikit-Learn (`sklearn.preprocessing`)

---

## ⚙️ How to Setup & Run
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
   cd your-repo-name