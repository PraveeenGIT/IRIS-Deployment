# iris_train.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from scipy.stats import randint, uniform
import joblib

# Load the dataset
df = pd.read_csv('iris.csv')

# Encode target
le = LabelEncoder()
df['species'] = le.fit_transform(df['species'])

# Split features and target
X = df.drop('species', axis=1)
y = df['species']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models and parameter grids
models_and_params = {
    'RandomForest': {
        'model': RandomForestClassifier(random_state=42),
        'params': {
            'n_estimators': [50, 100, 150],
            'max_depth': [None, 5, 10],
            'min_samples_split': [2, 5]
        },
        'search': 'grid'
    },
    'SVM': {
        'model': SVC(probability=True),
        'params': {
            'C': uniform(0.1, 10),
            'gamma': uniform(0.001, 1),
            'kernel': ['linear', 'rbf']
        },
        'search': 'random'
    },
    'KNN': {
        'model': KNeighborsClassifier(),
        'params': {
            'n_neighbors': randint(3, 10),
            'weights': ['uniform', 'distance']
        },
        'search': 'random'
    }
}

best_score = 0
best_model = None
best_name = ""

# Perform hyperparameter tuning
for name, config in models_and_params.items():
    print(f"Training {name}...")
    if config['search'] == 'grid':
        search = GridSearchCV(config['model'], config['params'], cv=5, scoring='accuracy')
    else:
        search = RandomizedSearchCV(config['model'], config['params'], n_iter=10, cv=5, scoring='accuracy', random_state=42)

    search.fit(X_train, y_train)
    preds = search.best_estimator_.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc:.4f}")
    print("Best Parameters:", search.best_params_)
    print(classification_report(y_test, preds))

    if acc > best_score:
        best_score = acc
        best_model = search.best_estimator_
        best_name = name

# Save best model
joblib.dump(best_model, 'best_iris_classifier.pkl')
print(f"Best model ({best_name}) saved as best_iris_classifier.pkl")
