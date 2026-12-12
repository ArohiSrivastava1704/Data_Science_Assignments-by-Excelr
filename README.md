# 📚 Data Science & Machine Learning: Applied Notebooks

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM-9ACD32?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

**21 hands-on notebooks** completed during the **Data Science certification at ExcelR** (completed with distinction, December 2024). They cover the full workflow from statistics and EDA through classical ML, ensembles, unsupervised learning, NLP, recommender systems, deep learning and time series. Most work on a **real dataset**, with preprocessing, modelling and evaluation.

## What's inside

### 📊 Statistics & data analysis
| Notebook | Data | Topics |
|---|---|---|
| Basic Statistics | Sales data with discounts | Descriptive statistics, distributions, box plots, standardisation, one-hot encoding |
| Estimation & Confidence Intervals | Sample measurements | 99% confidence intervals using the t and normal distributions |
| Hypothesis Testing: t-test | Weekly operating costs | Hypotheses, test statistic, critical value, decision |
| Hypothesis Testing: Chi-square | Smart-home device satisfaction survey | Test of independence, expected frequencies |
| EDA 1 | Cardiotocography (fetal health) | Cleaning, IQR outlier detection, distributions, correlations |
| EDA 2 | Adult census income | Standard and min-max scaling, one-hot encoding, **Isolation Forest** outliers, **Predictive Power Score** |

### 🤖 Supervised learning
| Notebook | Data | Topics |
|---|---|---|
| Multiple Linear Regression | Toyota Corolla prices | EDA, multicollinearity, **Lasso & Ridge** regularisation, R² |
| Logistic Regression **+ deployment** | Titanic | Classification, **ROC-AUC**, model saved with joblib, **Streamlit app** (`logistic.py`) |
| Decision Trees | Heart disease | Tuning `max_depth` and `criterion`, tree visualisation, ROC evaluation |
| Random Forest & ensembles | Glass identification | Random forest, **bagging & AdaBoost**, class imbalance with **SMOTE** |
| XGBoost & LightGBM | Titanic | Gradient boosting, **GridSearchCV** tuning, model comparison |
| SVM | Mushroom classification | Linear and RBF kernels, **GridSearchCV** tuning |
| KNN | Zoo animals | Distance metrics, **GridSearchCV** for neighbours |

### 🧩 Unsupervised learning
| Notebook | Data | Topics |
|---|---|---|
| Clustering | East-West Airlines customers | **Customer segmentation** with K-Means, hierarchical and DBSCAN, silhouette score |
| PCA | Wine | Dimensionality reduction, K-Means clustering before and after PCA |
| Association Rules | Online retail transactions | **Market-basket analysis** with Apriori (mlxtend), support, confidence, lift |

### 🧠 NLP, recommendations, deep learning & forecasting
| Notebook | Data | Topics |
|---|---|---|
| NLP & Naive Bayes | Blog posts | NLTK preprocessing, **TF-IDF**, Multinomial Naive Bayes **text classification**, **sentiment analysis** with TextBlob |
| Recommendation System | Anime | Content-based recommendations using genre features and **cosine similarity** |
| Artificial Neural Network | Letter recognition | Keras ANN, **hyperparameter tuning** with grid search |
| Time Series | Exchange rates | Stationarity (ADF test), **ARIMA** and **exponential smoothing** forecasts, error metrics |
| Python Basics | — | Core Python exercises |

## Deployed app: Titanic survival prediction

`logistic.py` serves the trained logistic regression model (`titanic_model.pkl`) as a **Streamlit** web app. You enter a passenger's class, sex, age, family aboard, fare and port, and get a survival prediction.

```bash
pip install streamlit scikit-learn joblib numpy
streamlit run logistic.py
```

## Tools

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · imbalanced-learn · XGBoost · LightGBM · statsmodels · TensorFlow/Keras · mlxtend · NLTK · TextBlob · Streamlit · Jupyter

---

**Author:** Arohi Srivastava · [Portfolio](https://arohisrivastava1704.github.io) · [LinkedIn](https://linkedin.com/in/arohi19)
