import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# baseline models
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif


def main():
    data_path = Path(__file__).resolve().parents[1] / 'data' / 'heart.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path!s}. Place 'heart.csv' in the project's data folder.")

    df = pd.read_csv(data_path)
    print(df.head())
    print(df.columns.tolist())

    # Use 'target' as the label (same as StageA)
    X = df.drop('target', axis=1)
    y = df['target']

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # We'll compute a baseline (Stage A) with no preprocessing, then improved pipelines per model.
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import cross_val_score, StratifiedKFold

    # baseline models trained on raw features (same as original StageA)
    baseline_models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier()
    }

    baseline_results = {}
    for name, model in baseline_models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        baseline_results[name] = {
            'accuracy': accuracy_score(y_test, pred),
            'precision': precision_score(y_test, pred),
            'recall': recall_score(y_test, pred),
            'f1': f1_score(y_test, pred),
            'confusion': confusion_matrix(y_test, pred)
        }

    # Improved pipelines: scaling + feature selection for LR and KNN; no selection for trees (trees prefer raw features)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    k_candidates = [4, 6, 8, 10, X.shape[1]]

    improved_results = {}

    # Logistic Regression: scale + select K (choose k by CV)
    best_k_lr = k_candidates[0]
    best_score = -np.inf
    for k in k_candidates:
        pipe = Pipeline([('scaler', StandardScaler()), ('select', SelectKBest(f_classif, k=k)), ('clf', LogisticRegression(max_iter=1000))])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='accuracy')
        if scores.mean() > best_score:
            best_score = scores.mean()
            best_k_lr = k
    pipe_lr = Pipeline([('scaler', StandardScaler()), ('select', SelectKBest(f_classif, k=best_k_lr)), ('clf', LogisticRegression(max_iter=1000))])
    pipe_lr.fit(X_train, y_train)
    pred_lr = pipe_lr.predict(X_test)
    improved_results['Logistic Regression'] = {
        'accuracy': accuracy_score(y_test, pred_lr),
        'precision': precision_score(y_test, pred_lr),
        'recall': recall_score(y_test, pred_lr),
        'f1': f1_score(y_test, pred_lr),
        'confusion': confusion_matrix(y_test, pred_lr),
        'k': best_k_lr,
        'selected_features': X.columns[pipe_lr.named_steps['select'].get_support()].tolist()
    }

    # KNN: scale + select K (choose k by CV)
    best_k_knn = k_candidates[0]
    best_score = -np.inf
    for k in k_candidates:
        pipe = Pipeline([('scaler', StandardScaler()), ('select', SelectKBest(f_classif, k=k)), ('clf', KNeighborsClassifier())])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='accuracy')
        if scores.mean() > best_score:
            best_score = scores.mean()
            best_k_knn = k
    pipe_knn = Pipeline([('scaler', StandardScaler()), ('select', SelectKBest(f_classif, k=best_k_knn)), ('clf', KNeighborsClassifier())])
    pipe_knn.fit(X_train, y_train)
    pred_knn = pipe_knn.predict(X_test)
    improved_results['K-Nearest Neighbors'] = {
        'accuracy': accuracy_score(y_test, pred_knn),
        'precision': precision_score(y_test, pred_knn),
        'recall': recall_score(y_test, pred_knn),
        'f1': f1_score(y_test, pred_knn),
        'confusion': confusion_matrix(y_test, pred_knn),
        'k': best_k_knn,
        'selected_features': X.columns[pipe_knn.named_steps['select'].get_support()].tolist()
    }

    # Decision Tree & Random Forest: train on full features (no selection/scaling)
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    pred_dt = dt.predict(X_test)
    improved_results['Decision Tree'] = {
        'accuracy': accuracy_score(y_test, pred_dt),
        'precision': precision_score(y_test, pred_dt),
        'recall': recall_score(y_test, pred_dt),
        'f1': f1_score(y_test, pred_dt),
        'confusion': confusion_matrix(y_test, pred_dt),
        'selected_features': X.columns.tolist()
    }

    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    improved_results['Random Forest'] = {
        'accuracy': accuracy_score(y_test, pred_rf),
        'precision': precision_score(y_test, pred_rf),
        'recall': recall_score(y_test, pred_rf),
        'f1': f1_score(y_test, pred_rf),
        'confusion': confusion_matrix(y_test, pred_rf),
        'selected_features': X.columns.tolist()
    }

    # Print comparison table
    rows = []
    for model_name in baseline_results:
        base_acc = baseline_results[model_name]['accuracy']
        imp_acc = improved_results[model_name]['accuracy']
        rows.append({'Model': model_name, 'Baseline Accuracy': base_acc, 'Improved Accuracy': imp_acc, 'Delta': imp_acc - base_acc})
    comp_df = pd.DataFrame(rows)
    print('\nBaseline vs Improved accuracy:')
    print(comp_df)

    # save comparison
    out_dir = Path(__file__).resolve().parents[1] / 'outputs'
    out_dir.mkdir(exist_ok=True)
    comp_df.to_csv(out_dir / 'accuracy_comparison.csv', index=False)
    print(f"Saved comparison to {out_dir / 'accuracy_comparison.csv'}")

    # print selected features for LR and KNN
    print('\nFeature selection details:')
    print('Logistic Regression selected k=', improved_results['Logistic Regression']['k'], 'features ->', improved_results['Logistic Regression']['selected_features'])
    print('KNN selected k=', improved_results['K-Nearest Neighbors']['k'], 'features ->', improved_results['K-Nearest Neighbors']['selected_features'])

    # save confusion matrices for improved models
    out_dir = Path(__file__).resolve().parents[1] / 'outputs'
    out_dir.mkdir(exist_ok=True)
    for name in improved_results:
        cm = improved_results[name]['confusion']
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='g', cmap='Blues')
        plt.title(f"{name} (Improved) Confusion Matrix")
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        safe = name.replace(' ', '_').lower()
        plt.savefig(out_dir / f'stageB_confusion_{safe}.png', bbox_inches='tight')
        plt.close()


if __name__ == '__main__':
    main()

