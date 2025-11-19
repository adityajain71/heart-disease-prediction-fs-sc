import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve

# baseline models
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv(Path("C:\\Users\\adity\\Downloads\\HeartDiseaseProject\\data\\heart.csv"))
print(df.head())
df.info()
df.describe()
df.isnull().sum()

# The dataset column is named 'target' (not 'output') — use that as the label
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

#Logistic Regression (NO scaling)  

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)
lr_prec = precision_score(y_test, lr_pred)
lr_rec = recall_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)

print("Logistic Regression Performance:")
print(f"Accuracy: {lr_acc:.4f}")	
print(f"Precision: {lr_prec:.4f}")
print(f"Recall: {lr_rec:.4f}")
print(f"F1 Score: {lr_f1:.4f}")
print("\n")

# Decision Tree Classifier
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)
dt_prec = precision_score(y_test, dt_pred)
dt_rec = recall_score(y_test, dt_pred)
dt_f1 = f1_score(y_test, dt_pred)

print("Decision Tree Performance:")
print(f"Accuracy: {dt_acc:.4f}")	
print(f"Precision: {dt_prec:.4f}")
print(f"Recall: {dt_rec:.4f}")
print(f"F1 Score: {dt_f1:.4f}")
print("\n")

# Random Forest Classifier
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
rf_prec = precision_score(y_test, rf_pred)	
rf_rec = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)

print("Random Forest Performance:")
print(f"Accuracy: {rf_acc:.4f}")
print(f"Precision: {rf_prec:.4f}")
print(f"Recall: {rf_rec:.4f}")
print(f"F1 Score: {rf_f1:.4f}")
print("\n")

# K-Nearest Neighbors Classifier
knn = KNeighborsClassifier()
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)
knn_prec = precision_score(y_test, knn_pred)
knn_rec = recall_score(y_test, knn_pred)
knn_f1 = f1_score(y_test, knn_pred)

print("K-Nearest Neighbors Performance:")
print(f"Accuracy: {knn_acc:.4f}")
print(f"Precision: {knn_prec:.4f}")
print(f"Recall: {knn_rec:.4f}")
print(f"F1 Score: {knn_f1:.4f}")
print("\n")

# confusion matrix for decision tree
cm = confusion_matrix(y_test, dt_pred)
outputs_dir = Path(__file__).resolve().parents[1] / 'outputs'
outputs_dir.mkdir(exist_ok=True)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, cmap='Blues', fmt='g')
plt.title("Decision Tree Confusion Matrix")
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig(outputs_dir / 'stageA_confusion_decision_tree.png', bbox_inches='tight')
plt.close()
plt

# confusion matrix for random forest
cm = confusion_matrix(y_test, rf_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, cmap='Greens', fmt='g')
plt.title("Random Forest Confusion Matrix")
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig(outputs_dir / 'stageA_confusion_random_forest.png', bbox_inches='tight')
plt.close()

# confusion matrix for knn
cm = confusion_matrix(y_test, knn_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, cmap='Oranges', fmt='g')
plt.title("K-Nearest Neighbors Confusion Matrix")
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig(outputs_dir / 'stageA_confusion_knn.png', bbox_inches='tight')
plt.close()

# accuracy table
models = ['Logistic Regression', 'Decision Tree', 'Random Forest', 'K-Nearest Neighbors']
accuracies = [lr_acc, dt_acc, rf_acc, knn_acc]

accuracy_df = pd.DataFrame({
    "Model": models,
    "Accuracy": accuracies
})

print(accuracy_df)