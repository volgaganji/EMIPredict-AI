import mlflow

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("EMIPredict_Model_Tracking")

print("MLflow tracking initialized. Run the UI with:")
print("   mlflow ui --port 5000")
