import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Start MLflow Run
mlflow.set_experiment("wine-quality-experiment")

with mlflow.start_run():
    # 2. Prepare Data
    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2)

    # 3. Define Hyperparameters
    n_estimators = 100
    max_depth = 5
    
    # 4. Log Parameters
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)

    # 5. Train Model
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
    rf.fit(X_train, y_train)

    # 6. Evaluate & Log Metrics
    predictions = rf.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    mlflow.log_metric("accuracy", accuracy)
    print(f"Model Accuracy: {accuracy}")

    # 7. Log the Model (The Artifact)
    mlflow.sklearn.log_model(rf, "model")