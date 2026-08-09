import mlflow
import os

mlflow.set_tracking_uri("file:///D:/ALL%20CODES/ONE%20FOR%20ALL/MLOps%20_LAB/mlruns")

mlflow.set_experiment("MLOps Lab 1 Experiment")

# Start a run
with mlflow.start_run():

    # Parameters
    learning_rate = 0.01
    epochs = 10

    mlflow.log_param("learning_rate", learning_rate)
    mlflow.log_param("epochs", epochs)

    # Metric
    accuracy = 0.92

    mlflow.log_metric("accuracy", accuracy)

    # Create an artifact
    os.makedirs("reports", exist_ok=True)

    with open("reports/result.txt", "w") as file:
        file.write("MLOps Lab 1 Experiment\n")
        file.write(f"Learning Rate: {learning_rate}\n")
        file.write(f"Epochs: {epochs}\n")
        file.write(f"Accuracy: {accuracy}\n")

    # Log artifact
    mlflow.log_artifact("reports/result.txt")

    print("MLflow run completed successfully.")