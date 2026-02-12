# Online Payments Fraud Detection - Machine Learning Project

# STEP 1: IMPORTING NECESSARY LIBRARIES
# ---------------------------------------
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("Libraries imported")
# pip install pandas numpy scikit-learn matplotlib seaborn.. for installingg all the lib 
    
# STEP 2: LOADING THE DATASET
#IMPORTANT: Make sure the dataset file 'fraud_dataset.csv' or just 'fraud_dataset'(sometimes shows error ) is in the same directory as this python code
try:
    data = pd.read_csv('fraudata.csv')
    print("Dataset loaded successfully.")
    print("Shape of the dataset:", data.shape)
except FileNotFoundError:
    print("Error: 'fraudata.csv' not found. Please ensure the dataset file is in the correct directory.")
    exit()

# STEP 3: Preprocessing 
# ---------------------------------------------------------

# Display the first few rows of the dataset
print("\nFirst 5 rows of the dataset:")
print(data.head())

# Get information about the dataset, including data types and non-null values
print("\nDataset Info:")
data.info()

# Check for any missing values in the dataset
print("\nChecking for missing values:")
print(data.isnull().sum())
# Note: The dataset appears to be clean with no missing values.

# Analyze the distribution of the target variable 'isFraud'
print("\nDistribution of Fraudulent vs. Non-Fraudulent Transactions:")
fraud_counts = data['isFraud'].value_counts()
print(fraud_counts)

# Visualize the class distribution
plt.figure(figsize=(8, 6))
sns.barplot(x=fraud_counts.index, y=fraud_counts.values, palette='viridis')
plt.title('Distribution of Fraudulent Transactions')
plt.xlabel('Is Fraud (0: No, 1: Yes)')
plt.ylabel('Number of Transactions')
plt.xticks([0, 1], ['Non-Fraudulent', 'Fraudulent'])
plt.show()
# Observation: The dataset is highly imbalanced, which is common in fraud detection.

# Analyze the 'type' of transactions
print("\nTransaction types and their counts:")
print(data['type'].value_counts())

# The 'type' column is categorical. We need to convert it into a numerical format.
# We will use one-hot encoding for this.
data = pd.get_dummies(data, columns=['type'], prefix='type', drop_first=True)
print("\nDataset after one-hot encoding the 'type' column:")
print(data.head())

# Drop columns that are not useful for the model
# 'nameOrig' and 'nameDest' are identifiers and have too many unique values to be useful features.
# 'isFlaggedFraud' is a system flag and not a direct feature for prediction.
data = data.drop(['nameOrig', 'nameDest', 'isFlaggedFraud'], axis=1)
print("\nDropped unnecessary columns: 'nameOrig', 'nameDest', 'isFlaggedFraud'")

# STEP 4: Feature selectiom
# --------------------------------------------

# Define features (X) and the target variable (y)
X = data.drop('isFraud', axis=1)
y = data['isFraud']

# Split the data into training and testing sets
# We use an 80-20 split. stratify=y ensures the proportion of 'isFraud' is the same in train and test sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("\nData split into training and testing sets.")
print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# STEP 5: Moodel training -_-
# ----------------------
# We will use a RandomForestClassifier, which is an ensemble model known for its high accuracy and robustness.
print("\nTraining the RandomForestClassifier model ...")
print("\nTakes realllllyyy longg timeee  ...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

# Train the model on the training data
model.fit(X_train, y_train)
print("Model training completed.")

# STEP 6: Model eval
# ------------------------
print("\nEval the model on the test set...")

# Make predictions on the test data
y_pred = model.predict(X_test)

# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy Score: {accuracy:.4f}")

# Display the classification report
# This provides precision, recall, and f1-score for each class.
# Recall is particularly important for fraud detection.
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Non-Fraudulent', 'Fraudulent']))

# Display the confusion matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualize the confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted Non-Fraud', 'Predicted Fraud'],
            yticklabels=['Actual Non-Fraud', 'Actual Fraud'])
plt.title('Confusion Matrix')
plt.ylabel('Actual Class')
plt.xlabel('Predicted Class')
plt.show()

# STEP 7: Features
# --------------------------
# Get feature importances from the trained model to understand which features are most influential.
print("\nFeature Importances:")
importances = model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)
print(feature_importance_df)

# Visualize feature importances
plt.figure(figsize=(12, 8))
sns.barplot(x='importance', y='feature', data=feature_importance_df, palette='viridis')
plt.title('Feature Importances in Fraud Detection')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.tight_layout()
plt.show()

print("\n--- Project khatam finish over tata !!! ---")
 