# Iris Species Classification using Artificial Neural Networks (ANN)

This repository contains a Google Colab notebook demonstrating a complete machine learning pipeline—from data preprocessing to deep learning—to classify Iris flower species. The project compares a baseline Perceptron model with a Multi-Layer Perceptron (MLP) built using Keras.

## 🚀 Project Overview

The goal is to predict the species of an iris flower (*Setosa, Versicolor, or Virginica*) based on four physical measurements: sepal length, sepal width, petal length, and petal width.

### Key Features:

* **Data Source:** Iris dataset loaded directly via URL.
* **Preprocessing:** Label Encoding for targets and Standard Scaling for features.
* **Baseline Model:** Scikit-Learn Perceptron.
* **Deep Learning Model:** Keras Sequential ANN with **ReLU** (hidden layers) and **Softmax** (output layer).
* **Performance:** Achieved **95% accuracy** on the test set.
* **Visualization:** Training vs. Validation accuracy plots.

---

## 🏗️ Model Architecture

The neural network is designed as follows:

1. **Input Layer:** 4 features (Sepal/Petal dimensions).
2. **Hidden Layers:** Dense layers using the **ReLU** () activation function to handle non-linearity.
3. **Output Layer:** 3 neurons (one per class) using the **Softmax** activation function to output class probabilities.

---

## 🛠️ Tech Stack

* **Language:** Python
* **Libraries:** * `Pandas` & `NumPy` (Data Manipulation)
* `Scikit-Learn` (Preprocessing & Perceptron)
* `TensorFlow/Keras` (Deep Learning)
* `Matplotlib` (Visualization)



---

## 📈 Workflow Details

### 1. Data Preprocessing

* **Label Encoding:** Converted categorical species names into numerical format.
* **Feature Scaling:** Applied `StandardScaler` to ensure all features contribute equally to the model's weight updates.
* **One-Hot Encoding:** Converted labels to categorical format for the Keras model to match the Softmax output.

### 2. Training

The Keras model was compiled using the `adam` optimizer and `categorical_crossentropy` loss. Training progress was monitored through accuracy metrics for both training and validation sets.

### 3. Evaluation

The model's performance was evaluated using:

* **Accuracy Score:** 95%
* **Classification Report:** Precision, Recall, and F1-score for each species.

---

## 📊 Results

The notebook includes a plot showing the convergence of accuracy over epochs. The small gap between training and validation accuracy indicates a well-generalized model without significant overfitting.

---

## 🧪 How to Use

1. Clone this repository.
2. Open the `.ipynb` file in **Google Colab** or **Jupyter Notebook**.
3. Ensure you have the required libraries installed:
```bash
pip install pandas numpy scikit-learn tensorflow matplotlib

```
4. Run all cells to replicate the results.
