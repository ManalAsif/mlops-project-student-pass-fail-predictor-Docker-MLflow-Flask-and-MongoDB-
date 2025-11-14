import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

# Load data
data = pd.read_csv("student_data.csv")
X = data[['study_hours', 'sleep_hours']]
y = data['passed']  # 1=pass, 0=fail

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# MLflow setup
mlflow.set_tracking_uri("http://mlflow_server:5000")
mlflow.set_experiment("student_pass_fail")

with mlflow.start_run() as run:
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    
    # Log parameters and metrics
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", acc)
    
    # Log and register the model
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        registered_model_name="cheating_detector"
    )
    
    print(f"Model trained and registered with accuracy: {acc}")
