# Sonar Rock vs Mine Prediction using Machine Learning

## Overview
This project builds a Machine Learning model that can classify underwater objects as either **Rock** or **Mine** based on **Sonar signal readings**.  

The model is trained using the **Sonar dataset**, where each object is represented by **60 numerical features** corresponding to sonar signal reflections at different frequencies.

The goal is to use these features to train a classification model capable of distinguishing between rocks and underwater mines.

---

## Dataset
The dataset used in this project contains **208 samples** and **61 columns**.

- **60 Features:** Sonar signal energy values at different frequencies.
- **1 Label:** Object type  
  - `R` → Rock  
  - `M` → Mine  

Dataset structure:

| Feature1 | Feature2 | ... | Feature60 | Label |
|--------|--------|------|---------|------|
|0.0200|0.0371|...|0.0032|R|
|0.0453|0.0523|...|0.0044|R|
|...|...|...|...|...|

Total Samples:
- **208 observations**
- **111 Mines**
- **97 Rocks**

---

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn

Libraries used for:
- Data processing
- Model training
- Model evaluation
- Prediction system

---

## Machine Learning Algorithm
The project uses **Logistic Regression**, a supervised learning algorithm commonly used for **binary classification problems**.

In this project, the model learns the relationship between sonar signal features and the object type.

Classification task:
Sonar Signals → Rock or Mine


---

## Project Workflow

### 1. Data Collection
The sonar dataset is loaded using Pandas.

```python
pd.read_csv('Sonar Data.csv', header=None)
2. Data Exploration

Basic statistical analysis is performed using:

shape

describe()

value_counts()

This helps understand:

Feature distribution

Data balance

Dataset size

3. Data Preparation

Features and labels are separated.

X = sonar_data.drop(columns=60, axis=1)
Y = sonar_data[60]

Where:

X → input features

Y → target labels

4. Train-Test Split

The dataset is divided into training and testing data using Scikit-learn.

train_test_split(X, Y, test_size=0.1, stratify=Y)

Dataset split:

Dataset	Samples
Training Data	187
Testing Data	21
5. Model Training

A Logistic Regression model is trained using the training data.

model = LogisticRegression()
model.fit(X_train, Y_train)
6. Model Evaluation

Model performance is evaluated using accuracy score.

Training Accuracy:

83.42%

Testing Accuracy:

76.19%

This indicates that the model generalizes reasonably well to unseen data.

Predictive System

A simple prediction system was implemented to classify new sonar readings.

Example input:

input_data = (...)

The input is converted into a NumPy array and reshaped before prediction.

prediction = model.predict(input_data_reshaped)

Output example:

['M']
The object is a Mine
Results

The trained model can successfully predict whether a sonar signal corresponds to:

Rock

Mine

The system achieved approximately 76% accuracy on unseen data.

Possible Improvements

Several enhancements can improve model performance:

Feature scaling

Hyperparameter tuning

Trying other algorithms:

Support Vector Machine

Random Forest

Gradient Boosting

Cross-validation

Applications

This type of classification system can be used in:

Naval mine detection

Underwater object classification

Sonar signal analysis

Maritime security systems

Author

Developed as a Machine Learning classification project demonstrating the full pipeline from data processing to prediction system implementation.
