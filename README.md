# 🍷 Wine Quality Prediction

A machine learning project that predicts whether a red wine is of **good quality** or **not good quality** based on its physicochemical properties, using a Random Forest Classifier.

## 📌 Problem Statement
Wine quality is traditionally judged by human tasters, which is subjective and inconsistent. This project uses measurable chemical properties (acidity, sulphates, alcohol content, etc.) to predict quality objectively, framed as a binary classification problem: **good (score ≥ 7)** vs **not good (score < 7)**.

## 📊 Dataset
- **Source:** [UCI Machine Learning Repository – Red Wine Quality Dataset](https://archive.ics.uci.edu/dataset/186/wine+quality)
- **Rows:** 1599 samples
- **Features:** 11 physicochemical properties (fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol)
- **Target:** Quality score (converted to binary: good / not good)

## ⚙️ Approach
1. **Exploratory Data Analysis (EDA):** Checked for missing values, visualized quality distribution, and analyzed feature correlations using heatmaps.
2. **Feature Insight:** Found that volatile acidity is negatively correlated with quality, while citric acid and alcohol are positively correlated.
3. **Label Binarization:** Converted quality scores into binary labels (1 = good, 0 = not good) using a threshold of 7.
4. **Model:** Trained a Random Forest Classifier, an ensemble method that combines multiple decision trees for more robust predictions.
5. **Evaluation:** Measured performance using accuracy score on a held-out test set (80/20 split).

## 📈 Results
- **Test Accuracy: 93.75%**

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn

## 🚀 How to Run
```bash
git clone https://github.com/gulshan-sagar/Wine_Quality_Prediction.git
cd Wine_Quality_Prediction
pip install -r requirements.txt
python wine_prediction_model.py
```

## 📂 Project Structure
Wine_Quality_Prediction/
├── wine_prediction_model.py   # Main script
├── README.md
└── .gitignore

## 🔮 Future Improvements
- Try other models (XGBoost, SVM) and compare performance
- Hyperparameter tuning using GridSearchCV
- Handle class imbalance (good wines are a minority class)
- Deploy as a simple web app using Streamlit or Flask

## 👤 Author
**Gulshan Sagar**
[LinkedIn](https://linkedin.com/in/gulshan-sagar251201) • [GitHub](https://github.com/gulshan-sagar)
