# Electrical Grid Stability Classifier
CSE374s – Machine Learning and Pattern Recognition | Spring 2026

---

## Group Members

| Name | ID |
|---|---|
| Abdelrahman Khaled Aboellel | 2300818 |
| Ahmed Ashraf Ahmed | 2300161 |
| Yahia Yasser Fathy | 2301185 |

---

## What is this project?

A Python machine learning project that predicts whether an electrical power grid simulation is stable or unstable. We built a full pipeline from raw data to trained models — handling preprocessing, class imbalance, feature scaling, and training three different classifiers. The best model achieved 95.2% accuracy on the test set.

---

## Models We Used

**Gaussian Naive Bayes** — we used this as our baseline model. It is simple and fast but assumes all features are independent of each other, which limits its performance on this physics-based dataset where features interact.

**Decision Tree** — we tuned the max depth from 3 to 15 and found that depth 7 gave the best validation accuracy. It handles non-linear boundaries better than Naive Bayes but is still limited to rectangular decision boundaries.

**Shallow Neural Network (MLP)** — we tuned the hidden layer size across five configurations and found that 200 neurons gave the best results. It outperformed the other two models by a large margin because it can learn complex non-linear interactions between features.

---

## Preprocessing Pipeline

1. Dropped stab column — continuous version of the target, keeping it causes data leakage
2. Dropped p1 column — derived feature equal to -(p2+p3+p4), causes multicollinearity
3. Encoded target — unstable to 0, stable to 1
4. Stratified 80/10/10 split — train / validation / test with random_state=73
5. StandardScaler — fitted on training set only, then applied to validation and test
6. SMOTE — applied to training set only to balance classes to 5,104 samples each

---

## Plots

### Class Distribution
![Class Distribution](plots/class_distribution.png)

### tau1 vs Grid Stability
![tau1 Boxplot](plots/tau1_boxplot.png)

### g1 vs Grid Stability
![g1 Boxplot](plots/g1_boxplot.png)

### p2 vs Grid Stability
![p2 Boxplot](plots/p2_boxplot.png)

### Feature Correlation Heatmap
![Correlation Heatmap](plots/correlation_heatmap.jpeg)

### Naive Bayes Confusion Matrix
![Naive Bayes Confusion Matrix](plots/nb_confusion_matrix.png)

### Decision Tree Confusion Matrix
![Decision Tree Confusion Matrix](plots/dt_confusion_matrix.png)

### Neural Network Confusion Matrix
![Neural Network Confusion Matrix](plots/nn_confusion_matrix.png)

---

## Results

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| Gaussian Naive Bayes | 82.3% | 0.7745 | 0.8266 |
| Decision Tree | 85.6% | 0.8043 | 0.8477 |
| Shallow Neural Network | 95.2% | 0.9348 | 0.9516 |

---

## How to Run

Install the required libraries:

pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn

Then open the notebook in Google Colab or Jupyter and run all cells from top to bottom:

Notebook.ipynb

The dataset file must be in the same directory:

Data_for_UCI_named.csv

---

## Dataset

Name: Electrical Grid Stability Simulated Data
Source: UCI Machine Learning Repository
Link: https://archive.uci.edu/dataset/374/electrical+grid+stability+simulated+data
Instances: 10,000
Features: 11 numerical input features after cleaning

---

## AI Usage Declaration

We used Claude (claude.ai) and DeepSeek during this project.

We used them for brainstorming at the start — understanding the dataset features and deciding on the preprocessing strategy. We also asked syntax questions while coding like how SMOTE works with scaled data and how to correctly apply StandardScaler without leakage.

For the preprocessing pipeline specifically, we weren't sure whether to apply SMOTE before or after splitting, so we asked Claude to explain the correct order and why. We used that understanding to write the pipeline ourselves.

One example where it wasn't helpful — when we first asked about interpreting the tau1 boxplot, it gave us the wrong interpretation saying stable grids have higher tau1. After checking the actual plot output we corrected it to the opposite direction which matched the real data.

The core of the project — the pipeline design, split strategy, tuning logic, and model comparison — was fully written and understood by us.
