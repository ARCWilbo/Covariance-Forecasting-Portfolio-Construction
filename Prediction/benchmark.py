import pickle
import numpy as np
import yaml


def frobenius(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return np.sqrt((diff ** 2).sum())


def persistence_benchmark(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    with open(cfg["data"]["rcov_path"], "rb") as f:
        daily_rcov = pickle.load(f)

    dates = sorted(daily_rcov.keys())
    n_total = len(dates)
    train_end = int(n_total * cfg["data"]["train_ratio"])

    # Predict tomorrow's cov = today's cov; evaluate on consecutive train pairs
    norms = []
    for i in range(train_end - 1):
        today    = daily_rcov[dates[i]].values.astype(float)
        tomorrow = daily_rcov[dates[i + 1]].values.astype(float)
        norms.append(frobenius(today, tomorrow))

    mean_frob = float(np.mean(norms))
    std_frob  = float(np.std(norms))

    print(f"Persistence benchmark (train set, n={len(norms)} pairs)")
    print(f"  Mean Frobenius norm: {mean_frob:.6f}")
    print(f"  Std  Frobenius norm: {std_frob:.6f}")
    return {"mean_frobenius": mean_frob, "std_frobenius": std_frob}


if __name__ == "__main__":
    persistence_benchmark("Prediction/config.yaml")
