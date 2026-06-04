import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import yaml
import os


# ── Encoding / Decoding ───────────────────────────────────────────────────────

def log_chol_encode(cov: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(cov)
    L[np.diag_indices_from(L)] = np.log(np.diag(L))
    return L[np.tril_indices_from(L)]


def log_chol_decode(h: np.ndarray, n: int) -> np.ndarray:
    L = np.zeros((n, n))
    L[np.tril_indices(n)] = h
    L[np.diag_indices(n)] = np.exp(np.diag(L))
    return L @ L.T


# ── Loss ──────────────────────────────────────────────────────────────────────

class FrobeniusLoss(nn.Module):
    """
    Decodes log-Cholesky vectors → covariance matrices in PyTorch,
    then returns the mean Frobenius norm ||Σ_pred - Σ_true||_F over the batch.
    """
    def __init__(self, n: int):
        super().__init__()
        self.n = n
        rows, cols = torch.tril_indices(n, n)
        self.register_buffer("tril_rows", rows)
        self.register_buffer("tril_cols", cols)
        self.register_buffer("diag_idx",  torch.arange(n))

    def _decode(self, vecs: torch.Tensor) -> torch.Tensor:
        B = vecs.shape[0]
        L = torch.zeros(B, self.n, self.n, device=vecs.device, dtype=vecs.dtype)
        L[:, self.tril_rows, self.tril_cols] = vecs
        L[:, self.diag_idx, self.diag_idx]   = torch.exp(L[:, self.diag_idx, self.diag_idx])
        return L @ L.transpose(-1, -2)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = self._decode(pred) - self._decode(target)
        return torch.sqrt((diff ** 2).sum(dim=(-2, -1))).mean()


# ── Dataset ───────────────────────────────────────────────────────────────────

class CovSequenceDataset(Dataset):
    """
    Builds (X, y) pairs strictly within the supplied window.
    X[i] = features[i : i+seq_len]   shape (seq_len, feat_size)
    y[i] = targets[i + seq_len]      shape (vec_size,)
    No sample crosses outside [features, targets] — splits must be applied
    before constructing the dataset to prevent leakage.
    """
    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_len: int):
        X, y = [], []
        for i in range(len(features) - seq_len):
            X.append(features[i : i + seq_len])
            y.append(targets[i + seq_len])
        self.X = torch.tensor(np.array(X), dtype=torch.float32)
        self.y = torch.tensor(np.array(y), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ── Model ─────────────────────────────────────────────────────────────────────

class CovLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 dropout: float, output_size: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


# ── Trainer ───────────────────────────────────────────────────────────────────

class LSTMTrainer:

    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.n        = self.cfg["data"]["n_symbols"]
        self.vec_size = self.n * (self.n + 1) // 2   # 55 — log-Cholesky target
        self.feat_size = self.vec_size * 4 + self.n  # 55*4 + 10 = 230
        self.seq_len  = self.cfg["data"]["seq_len"]
        self.device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Set by load_data()
        self.features: np.ndarray | None = None
        self.targets:  np.ndarray | None = None
        self.split1:   int | None = None   # end of train
        self.split2:   int | None = None   # end of val / start of test
        self.model:    CovLSTM | None = None
        self._best_epoch: int | None = None

    # ── Feature engineering ───────────────────────────────────────────────────

    def _build_features(self, raw_covs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Features at time t (no future information used):
          log_chol(Σ_t)          55   current
          log_chol(avg5_t)       55   5-day rolling avg  [t-4 : t+1]
          log_chol(avg20_t)      55   20-day rolling avg [t-19: t+1]
          log_chol(avg60_t)      55   60-day rolling avg [t-59: t+1]
          eigvals(Σ_{t-1})       10   sorted descending

        Rolling windows use only past/present data (expanding at the start),
        so there is zero look-ahead leakage.
        """
        jitter = np.eye(self.n) * 1e-8
        features, targets = [], []

        for t in range(len(raw_covs)):
            cov_t  = raw_covs[t] + jitter
            cov_t1 = raw_covs[t - 1] + jitter if t > 0 else cov_t

            lc_cur   = log_chol_encode(cov_t)
            lc_avg5  = log_chol_encode(raw_covs[max(0, t - 4) : t + 1].mean(0) + jitter)
            lc_avg20 = log_chol_encode(raw_covs[max(0, t - 19): t + 1].mean(0) + jitter)
            lc_avg60 = log_chol_encode(raw_covs[max(0, t - 59): t + 1].mean(0) + jitter)
            eigvals  = np.sort(np.linalg.eigvalsh(cov_t1))[::-1]

            targets.append(lc_cur)
            features.append(np.concatenate([lc_cur, lc_avg5, lc_avg20, lc_avg60, eigvals]))

        return np.array(features), np.array(targets)

    # ── Data loading ──────────────────────────────────────────────────────────

    def load_data(self) -> None:
        with open(self.cfg["data"]["rcov_path"], "rb") as f:
            daily_rcov = pickle.load(f)

        dates    = sorted(daily_rcov.keys())
        raw_covs = np.array([daily_rcov[d].values.astype(float) for d in dates])

        self.features, self.targets = self._build_features(raw_covs)

        N = len(self.features)
        self.split1 = int(N * self.cfg["data"]["train_ratio"])        # 70 %
        self.split2 = int(N * (self.cfg["data"]["train_ratio"]
                                + self.cfg["data"]["val_ratio"]))      # 80 %

        print(f"Total days : {N}")
        print(f"Train : {self.split1}  |  Val : {self.split2 - self.split1}"
              f"  |  Test : {N - self.split2}")
        print(f"Feature size: {self.feat_size}  (target: {self.vec_size})")

    # ── Model ─────────────────────────────────────────────────────────────────

    def _build_model(self) -> CovLSTM:
        m = self.cfg["model"]
        return CovLSTM(
            input_size=self.feat_size,
            hidden_size=m["hidden_size"],
            num_layers=m["num_layers"],
            dropout=m["dropout"],
            output_size=self.vec_size,
        ).to(self.device)

    # ── Core training loop ────────────────────────────────────────────────────

    def _train(
        self,
        train_feats: np.ndarray, train_tgts: np.ndarray,
        val_feats:   np.ndarray, val_tgts:   np.ndarray,
        max_epochs:  int | None = None,
        use_early_stop: bool = True,
        verbose: bool = False,
    ) -> tuple[CovLSTM, float, int]:
        """
        Returns (model, best_val_loss, best_epoch).
        When use_early_stop=False runs for exactly max_epochs epochs.
        """
        t_cfg = self.cfg["training"]
        epochs = max_epochs if max_epochs is not None else t_cfg["epochs"]

        model     = self._build_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=t_cfg["lr"])
        criterion = FrobeniusLoss(self.n).to(self.device)

        train_dl = DataLoader(
            CovSequenceDataset(train_feats, train_tgts, self.seq_len),
            batch_size=t_cfg["batch_size"], shuffle=False,
        )
        val_ds = CovSequenceDataset(val_feats, val_tgts, self.seq_len)
        val_dl = DataLoader(val_ds, batch_size=t_cfg["batch_size"], shuffle=False)

        best_val, best_epoch, patience_ctr, best_state = float("inf"), 0, 0, None

        for epoch in range(epochs):
            model.train()
            for xb, yb in train_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                criterion(model(xb), yb).backward()
                optimizer.step()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_dl:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    val_loss += criterion(model(xb), yb).item() * len(xb)
            val_loss /= max(len(val_ds), 1)

            if val_loss < best_val:
                best_val   = val_loss
                best_epoch = epoch + 1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_ctr = 0
            elif use_early_stop:
                patience_ctr += 1
                if patience_ctr >= t_cfg["patience"]:
                    if verbose:
                        print(f"  Early stop at epoch {epoch + 1} (best={best_epoch})")
                    break

            if verbose and (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1:3d}  val_loss={val_loss:.6f}")

        if best_state is not None:
            model.load_state_dict(best_state)
        return model, best_val, best_epoch

    # ── Validate ──────────────────────────────────────────────────────────────

    def validate(self) -> dict:
        """
        Train on [0, split1), evaluate on [split1, split2).
        Datasets are built strictly within each window — no sample crosses the boundary.
        """
        train_feats = self.features[:self.split1]
        train_tgts  = self.targets[:self.split1]
        val_feats   = self.features[self.split1:self.split2]
        val_tgts    = self.targets[self.split1:self.split2]

        print("\n── Validation ──")
        model, val_loss, best_epoch = self._train(
            train_feats, train_tgts, val_feats, val_tgts,
            use_early_stop=True, verbose=True,
        )
        self._best_epoch = best_epoch
        print(f"  Val Frobenius={val_loss:.6f}  best_epoch={best_epoch}")
        return {"val_mse": val_loss, "best_epoch": best_epoch}

    # ── Retrain on train + val, evaluate on test ──────────────────────────────

    def train_final(self) -> dict:
        """
        Retrain from scratch on [0, split2) for best_epoch epochs (no early stopping).
        Then evaluate on [split2, end) — no data from test was ever seen during training.
        """
        if self._best_epoch is None:
            raise RuntimeError("Call validate() before train_final()")

        trainval_feats = self.features[:self.split2]
        trainval_tgts  = self.targets[:self.split2]
        test_feats     = self.features[self.split2:]
        test_tgts      = self.targets[self.split2:]

        print(f"\n── Retraining on train+val for {self._best_epoch} epochs ──")
        # Use last 10% of train+val as a dummy val arg (required by _train); early stopping off
        dummy_split = int(len(trainval_feats) * 0.9)
        self.model, _, _ = self._train(
            trainval_feats[:dummy_split], trainval_tgts[:dummy_split],
            trainval_feats[dummy_split:], trainval_tgts[dummy_split:],
            max_epochs=self._best_epoch,
            use_early_stop=False,
            verbose=True,
        )

        os.makedirs("Prediction/checkpoints", exist_ok=True)
        torch.save(self.model.state_dict(), "Prediction/checkpoints/lstm_final.pt")
        print("Saved: Prediction/checkpoints/lstm_final.pt")

        return self.evaluate(test_feats, test_tgts)

    # ── Evaluate ──────────────────────────────────────────────────────────────

    def evaluate(self, test_feats: np.ndarray, test_tgts: np.ndarray) -> dict:
        if self.model is None:
            raise RuntimeError("Call train_final() first")

        self.model.eval()
        test_ds   = CovSequenceDataset(test_feats, test_tgts, self.seq_len)
        test_dl   = DataLoader(test_ds, batch_size=self.cfg["training"]["batch_size"])
        criterion = FrobeniusLoss(self.n).to(self.device)

        total_loss, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in test_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                total_loss += criterion(self.model(xb), yb).item() * len(xb)
                n += len(xb)

        test_frob = total_loss / n
        print(f"\n── Test Results ──")
        print(f"  Mean Frobenius norm: {test_frob:.6f}")
        return {"test_frobenius": test_frob}


def main():
    trainer = LSTMTrainer("Prediction/config.yaml")
    trainer.load_data()
    trainer.validate()
    trainer.train_final()


if __name__ == "__main__":
    main()
