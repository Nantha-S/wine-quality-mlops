# End-to-End MLOps: Wine Quality Predictor (Sklearn to Kubernetes)

This project demonstrates a complete MLOps pipeline: training a Machine Learning model, tracking experiments with MLflow, containerizing it with Docker, and deploying it as a microservice on a local Kubernetes cluster.

## 🏗 Architecture
**Scikit-Learn** (Model) -> **MLflow** (Tracking) -> **Docker** (Containerization) -> **Kubernetes** (Orchestration)

## 🚀 How to Run

### 1. Prerequisites
* Python 3.9+
* Docker Desktop
* Minikube

### 2. Setup Environment
```bash
# Create environment
python -m venv venv
source venv/bin/activate  # (Windows: .\venv\Scripts\Activate)

# Install dependencies
pip install mlflow scikit-learn pandas numpy

Train the Model
This script trains a Random Forest classifier and logs artifacts to MLflow.

Bash

python train.py
4. Build & Deploy to Kubernetes
We use Minikube's internal Docker registry to host the image locally.

Bash

# Start Minikube
minikube start --driver=docker

# Point shell to Minikube's Docker daemon
minikube -p minikube docker-env --shell powershell | Invoke-Expression

# Build the image using MLflow
mlflow models build-docker -m "runs:/<YOUR_RUN_ID>/model" -n wine-predictor:v1

# Deploy to Cluster
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml
5. Make a Prediction
Once the pod is running, expose the service and send a request.

Bash

# Get the service URL
minikube service wine-predictor-service --url

# Send a test request (PowerShell)
$uri = "[http://127.0.0.1](http://127.0.0.1):<PORT>/invocations"
$body = '{"inputs": [[13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050]]}'
Invoke-RestMethod -Uri $uri -Method Post -Body $body -ContentType "application/json"
 Project Structure
train.py: Model training script.

deployment.yaml: Kubernetes Deployment config.

service.yaml: Kubernetes Service config (LoadBalancer).