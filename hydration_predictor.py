import copy
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import pickle

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# -----------------------------
# Hyperparameters
# -----------------------------
PERSONAL_EPOCHS = 5
FINE_TUNE_BATCH = 16
PERSONAL_LR = 1e-4
WEIGHT_DECAY = 1e-3
BUFFER_MAX_LEN = 512
BUFFER_MIN_LEN = 128
TARGET_STD_THRESHOLD = 2  # MAY NEED TO BE TUNED


# -----------------------------
# Dataset
# -----------------------------
class TorchDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# -----------------------------
# Model
# -----------------------------
class EmbeddingNetWithRegressor(nn.Module):
    def __init__(self, input_dim, hidden=(128, 32), dropout_prob=0.2):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.ReLU(),
                nn.LayerNorm(h),
                nn.Dropout(dropout_prob),
            ]
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.regressor = nn.Linear(prev, 1)

    def forward(self, x):
        h = self.backbone(x)
        return self.regressor(h).squeeze(-1)


# -----------------------------
# Trainer
# -----------------------------
class RegressionTrainer:
    def __init__(self):
        self.criterion = nn.HuberLoss()

    def train_epoch(self, model, loader, optimizer, device):
        model.train()
        total_loss, n = 0.0, 0
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = self.criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * Xb.size(0)
            n += Xb.size(0)
        return total_loss / max(1, n)

    def eval_model(self, model, X_val, y_val):
        model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
            y_pred = model(X_t)
            loss = self.criterion(
                y_pred, torch.tensor(y_val, dtype=torch.float32).to(DEVICE)
            )
        return loss.item()


# -----------------------------
# Subject Model
# -----------------------------
class SubjectModel:
    def __init__(
        self,
        global_model,
        global_scaler,
        feature_cols,
        buffer_max_len=BUFFER_MAX_LEN,
        buffer_min_len=BUFFER_MIN_LEN,
        target_std_threshold=TARGET_STD_THRESHOLD,
    ):
        self.global_model = global_model
        self.global_scaler = global_scaler
        self.feature_cols = feature_cols
        self.model = copy.deepcopy(global_model).to(DEVICE)
        self.trainer = RegressionTrainer()
        self.buffer_X = []
        self.buffer_y = []
        self.buffer_max_len = buffer_max_len
        self.buffer_min_len = buffer_min_len
        self.target_std_threshold = target_std_threshold

    def infer(self, features, label=None, force_finetune=False):
        """
        features = [hr, rmssd]
        features = [hr, sdnn]
        """
        # filter out None features
        if label is not None:
            self.update(features, label, force_finetune=force_finetune)

        X_scaled = self.global_scaler.transform(np.atleast_2d(features))
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE)
            pred = self.model(X_t).cpu().numpy()
        return pred.squeeze()

    def update(self, features, label, force_finetune=False):
        if label is None:
            raise ValueError("Label must be provided for online fine-tuning.")
        self._add_to_buffer(features, label)
        buf_y_std = np.std(self.buffer_y)
        if force_finetune or (
            len(self.buffer_y) >= self.buffer_min_len
            and buf_y_std >= self.target_std_threshold
        ):
            val_loss = self._fine_tune_model()
            # clear buffer after fine-tune
            self.buffer_X, self.buffer_y = [], []
            return val_loss
        return None

    def _add_to_buffer(self, features, label):
        if len(self.buffer_y) < self.buffer_max_len:
            self.buffer_X.append(features)
            self.buffer_y.append(label)
        else:
            # Replace least diverse (closest to mean)
            buf_y = np.array(self.buffer_y)
            mean_y = buf_y.mean()
            distances = np.abs(buf_y - mean_y)
            min_dist_idx = np.argmin(distances)
            self.buffer_X[min_dist_idx] = features
            self.buffer_y[min_dist_idx] = label

    def _fine_tune_model(self):
        X_buf = np.array(self.buffer_X)
        y_buf = np.array(self.buffer_y)
        X_scaled = self.global_scaler.transform(X_buf)

        # Ensure validation split is non-empty
        val_size = max(int(len(X_scaled) * 0.25), 1)
        if len(X_scaled) - val_size < 1:
            val_size = 0.2 * len(X_scaled)  # fallback fraction
        if val_size < 1:
            # Not enough data to fine-tune
            return None

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_scaled, y_buf, test_size=val_size, random_state=SEED
        )
        if len(X_val) == 0:
            # Skip fine-tuning if validation is empty
            return None

        optimizer = optim.Adam(
            self.model.parameters(), lr=PERSONAL_LR, weight_decay=WEIGHT_DECAY
        )
        loader_tr = DataLoader(
            TorchDataset(X_tr, y_tr),
            batch_size=min(FINE_TUNE_BATCH, len(y_tr)),
            shuffle=True,
        )

        best_loss, best_state = float("inf"), None
        patience, bad = 3, 0
        for _ in range(PERSONAL_EPOCHS):
            self.trainer.train_epoch(self.model, loader_tr, optimizer, DEVICE)
            val_loss = self.trainer.eval_model(self.model, X_val, y_val)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return best_loss


# -----------------------------
# Multi-Subject Wrapper
# -----------------------------
class MultiSubjectModel:
    def __init__(self, bundle_path: str, input_dim=2):
        """
        Loads RMSSD/SDNN global models + scalers from a single bundle.
        """
        self.bundle_path = bundle_path

        with open(bundle_path, "rb") as f:
            bundle = pickle.load(f)

        self.global_models = {}
        self.scalers = {}

        for ft in ["rmssd", "sdnn"]:
            model = EmbeddingNetWithRegressor(input_dim)
            model.load_state_dict(bundle[ft]["state_dict"])
            self.global_models[ft] = model
            self.scalers[ft] = bundle[ft]["scaler"]

        self.subject_models = {}

    def infer(self, features, subject_id, threshold=None, label=None, force_finetune=False):
        """
        features = {"hr":..., "rmssd":..., "sdnn":...}
        """

        # ---------------------------
        # 1. Normalize feature format
        # ---------------------------
        hr = features.get("hr")
        rmssd = features.get("rmssd", None)
        sdnn = features.get("sdnn", None)

        # safety: at least hr must exist
        if hr is None:
            raise ValueError("features['hr'] is required.")

        # ---------------------------
        # 2. Determine feature type
        # ---------------------------
        if rmssd is None:
            ft_type = "sdnn"
            selected_featuers = [hr, sdnn]
        else:
            ft_type = "rmssd"
            selected_featuers = [hr, rmssd]

        # ---------------------------
        # 3. Init subject model if needed
        # ---------------------------
        if subject_id not in self.subject_models:
            base_model = self.global_models[ft_type]
            base_scaler = self.scalers[ft_type]

            self.subject_models[subject_id] = SubjectModel(
                base_model,
                base_scaler,
                feature_cols=None
            )

        # ---------------------------
        # 4. Inference
        # ---------------------------
        sm = self.subject_models[subject_id]
        pred = sm.infer(selected_featuers, label=label, force_finetune=force_finetune)

        return pred > threshold if threshold else pred

    def _save_bundle(self):
        bundle = {
            "sdnn": {
                "state_dict": self.global_models["sdnn"].state_dict(),
                "scaler": self.scalers["sdnn"],
            },
            "rmssd": {
                "state_dict": self.global_models["rmssd"].state_dict(),
                "scaler": self.scalers["rmssd"],
            },
        }

        with open(self.bundle_path, "wb") as f:
            pickle.dump(bundle, f)

    def retrain_global(
        self,
        feature_type="rmssd",
        epochs=50,
        batch_size=32,
        lr=1e-3,
        weight_decay=1e-3,
        val_split=0.15,
    ):
        # collect buffers
        X_all, y_all = [], []
        for sm in self.subject_models.values():
            if (
                sm.global_model is self.global_models[feature_type]
                and len(sm.buffer_y) > 0
            ):
                X_all.extend(sm.buffer_X)
                y_all.extend(sm.buffer_y)

        if len(y_all) < 20:
            print(f"Not enough data ({len(y_all)}) to retrain {feature_type}.")
            return None

        X_all = np.array(X_all)
        y_all = np.array(y_all)

        # new scaler
        scaler = StandardScaler().fit(X_all)
        X_scaled = scaler.transform(X_all)

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_scaled, y_all, test_size=val_split, random_state=SEED
        )

        model = EmbeddingNetWithRegressor(X_scaled.shape[1]).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        trainer = RegressionTrainer()

        best_loss, best_state = float("inf"), None
        patience, bad = 5, 0

        loader_tr = DataLoader(
            TorchDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True
        )

        for _ in range(epochs):
            trainer.train_epoch(model, loader_tr, optimizer, DEVICE)
            val_loss = trainer.eval_model(model, X_val, y_val)

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        # update global
        self.global_models[feature_type] = model
        self.scalers[feature_type] = scaler

        # refresh subject models
        for sm in self.subject_models.values():
            if sm.global_model is self.global_models[feature_type]:
                sm.global_model = model
                sm.global_scaler = scaler
                sm.model = copy.deepcopy(model).to(DEVICE)
                sm.buffer_X, sm.buffer_y = [], []

        self._save_bundle()

        return best_loss


# Usage Example
if __name__ == "__main__":
    msm = MultiSubjectModel("global_hydration_model.pkl")

    p = msm.infer({
            "hr": np.random.randint(60, 100),
            "rmssd": np.random.randint(30, 100),
            "sdnn": None
        }, subject_id=3, label=3)
    print("Pred:", p)

    mse = msm.retrain_global("rmssd")
    print("RMSSD retrained MSE:", mse)
