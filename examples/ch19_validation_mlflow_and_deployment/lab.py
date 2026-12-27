import numpy as np, pandas as pd, mlflow
from mlflow.models import infer_signature
from sklearn.datasets import make_moons
from machinegnostics.models import LogisticRegressor, train_test_split
from machinegnostics.integration import mlflow as mg_mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")   # a local database
mlflow.set_experiment("Machine_Gnostics_Chapter_18")

# Two interleaved half-moons: a public, synthetic sample
X, y = make_moons(n_samples=200, noise=0.2, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                      random_seed=43)

accuracy = {}
for d in [1, 2, 3, 5]:                          # one run per degree
    with mlflow.start_run(run_name=f"LogReg_Degree{d}"):
        m = LogisticRegressor(degree=d, early_stopping=True)
        m.fit(Xtr, ytr)
        accuracy[d] = float(np.mean(np.ravel(m.predict(Xte)) == yte))
        mlflow.log_param("degree", d)
        mlflow.log_metric("accuracy", accuracy[d])
        print(f"degree {d}: test accuracy {accuracy[d]:.3f}")

# Save the last model (degree 5) as an MLflow model, then reload it
with mlflow.start_run(run_name="LogReg_Degree5_Model") as run:
    sig = infer_signature(Xtr, m.predict(Xtr))
    mg_mlflow.log_model(m, artifact_path="model", signature=sig)
    run_id = run.info.run_id

loaded = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
df = pd.DataFrame(Xte, columns=[f"feature_{i}" for i in range(2)])
same = np.array_equal(np.ravel(loaded.predict(df)),
                      np.ravel(m.predict(Xte)))
print("reloaded model gives the same predictions:", same)
