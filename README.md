Student Placement Prediction Using Linear Regression
A simple machine learning project that explores the relationship between students' academic scores and CGPA and builds a Linear Regression model to predict the placement target using a placement dataset.
Project Overview
This project demonstrates a basic machine learning workflow in Python:
1. Load the placement dataset using Pandas.
2. Preview the first few records.
3. Visualize the relationship between score and cgpa using a scatter plot.
4. Separate the input features (X) from the target (y).
5. Split the data into training and testing sets.
6. Train a Linear Regression model.
7. Evaluate the model using the test-set R² score.
Dataset
The code expects a CSV file named placement_dataset.csv with at least these columns:
Column	Purpose
score	Student score; input feature
cgpa	Student CGPA; input feature
placement	Placement target to be predicted


The example uses all columns other than placement as input features. Keep the target column out of the feature set to prevent data leakage.
Note: The dataset is not included in this repository. Place placement_dataset.csv in the project folder, or update the file path in the code.

Technologies and Libraries
- Python 3
- Pandas — data loading and manipulation
- Matplotlib — plotting
- Seaborn — data visualization
- Scikit-learn — data splitting and machine learning
Installation
Install the required packages:
pip install pandas matplotlib seaborn scikit-learn
How to Run
1. Clone or download this repository.
2. Put placement_dataset.csv in the project directory.
3. Install the dependencies listed above.
4. Run the Python script or execute the cells in Jupyter Notebook.
Python Code
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load the dataset. Update the path if your CSV is stored elsewhere.
dataset = pd.read_csv("placement_dataset.csv")

# Preview the first three rows.
print(dataset.head(3))

# Visualize score against CGPA.
sns.scatterplot(x="score", y="cgpa", data=dataset, hue="cgpa")
plt.title("Score vs CGPA")
plt.xlabel("Score")
plt.ylabel("CGPA")
plt.tight_layout()
plt.show()

# Separate features and target explicitly.
X = dataset.drop(columns=["placement"])
y = dataset["placement"]

# Split into training and testing sets (80% / 20%).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# Train the Linear Regression model.
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate using the coefficient of determination (R-squared).
r2_score = model.score(X_test, y_test)
print(f"Test R-squared: {r2_score:.4f}")
print(f"Test R-squared (%): {r2_score * 100:.2f}%")
Model Evaluation
The expression model.score(X_test, y_test) returns the coefficient of determination (R²) for LinearRegression.
- An R² value of 1 indicates a perfect fit on the test data.
- An R² value of 0 indicates performance equivalent to predicting the test-set target mean, under the standard R² definition.
- An R² value below 0 means the model performs worse than that baseline.
The percentage printed by multiplying R² by 100 is not classification accuracy. Run the code with your dataset to obtain the actual score; no result is stated here because the dataset was not provided.
Important Modeling Note
Check how placement is represented in the dataset. If it is a binary outcome (for example, 0 = not placed and 1 = placed), Logistic Regression is generally a more appropriate starting point than Linear Regression. For a classification task, evaluate predictions with metrics such as accuracy, precision, recall, F1-score, and ROC-AUC. Linear Regression and its R² score are retained above to match the original experiment.
Suggested Repository Structure
placement-prediction/
├── README.md
├── placement_dataset.csv   # keep local; do not commit private data
└── placement_prediction.py
Future Improvements
- Explore the dataset with summary statistics and missing-value checks.
- Compare Linear Regression with Logistic Regression if placement is binary.
- Use cross-validation and additional evaluation metrics.
- Add plots comparing actual and predicted values.
