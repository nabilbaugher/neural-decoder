from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base import DecoderBatch, TrajectoryDecoder


class GRUDecoderModel(nn.Module):
    def __init__(
        self,
        n_units: int,
        hidden_size: int = 128,
        n_layers: int = 1,
        n_outputs: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_units,
            hidden_size=hidden_size,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_size, n_outputs)
        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(
        self, x: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_seq, h_seq_final = self.gru(x, hidden)
        v_hat = self.fc(h_seq)
        return v_hat, h_seq_final


class GRUDecoder(TrajectoryDecoder):
    decoder_id = "gru"
    display_name = "Gated Recurrent Unit Decoder"

    def fit(self, train: DecoderBatch, val: DecoderBatch | None = None) -> None:
        if train.target is None:
            raise ValueError("GRUDecoder requires supervised targets for fitting.")

        self.device = self._resolve_device(str(self.config.get("device", "auto")))
        seed = self.config.get("seed")
        if seed is not None:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))

        self.input_mean, self.input_std = self._feature_stats(train.spikes)
        train_x = self._standardize_spikes(train.spikes)
        train_y, train_mask = self._velocity_targets(train.target)
        if not np.any(train_mask):
            raise ValueError("GRUDecoder found no valid velocity targets to fit.")

        self.target_mean, self.target_std = self._target_stats(train_y, train_mask)
        train_y = self._standardize_targets(train_y)

        hidden_size = int(self.config.get("hidden_size", 64))
        self.model = GRUDecoderModel(
            n_units=train.n_units,
            hidden_size=hidden_size,
            n_layers=int(self.config.get("n_layers", 1)),
            n_outputs=2,
            dropout=float(self.config.get("dropout", 0.2)),
        ).to(self.device)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.config.get("lr", 1e-3)),
            weight_decay=float(self.config.get("weight_decay", 0.0)),
        )
        n_epochs = int(self.config.get("n_epochs", 20))
        batch_size = int(self.config.get("batch_size", min(64, train.n_trials)))
        if train.n_trials <= 0 or batch_size <= 0:
            raise ValueError("GRUDecoder requires at least one training trial.")
        grad_clip = float(self.config.get("grad_clip", 1.0))
        patience = int(self.config.get("patience", 5))
        min_delta = float(self.config.get("min_delta", 1e-5))
        verbose = bool(self.config.get("verbose", True))
        log_every = int(self.config.get("log_every", max(1, n_epochs // 10)))

        train_x_tensor = torch.as_tensor(
            train_x,
            dtype=torch.float32,
            device=self.device,
        )
        train_y_tensor = torch.as_tensor(
            train_y,
            dtype=torch.float32,
            device=self.device,
        )
        train_mask_tensor = torch.as_tensor(
            train_mask,
            dtype=torch.bool,
            device=self.device,
        )

        val_tensors = None
        if val is not None and val.target is not None and val.n_trials > 0:
            val_y, val_mask = self._velocity_targets(val.target)
            if np.any(val_mask):
                val_tensors = (
                    torch.as_tensor(
                        self._standardize_spikes(val.spikes),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    torch.as_tensor(
                        self._standardize_targets(val_y),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    torch.as_tensor(val_mask, dtype=torch.bool, device=self.device),
                )

        self.training_history: list[dict[str, float]] = []
        best_state = None
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        n_trials = train_x_tensor.shape[0]

        for epoch in range(n_epochs):
            self.model.train()
            permutation = torch.randperm(n_trials, device=self.device)
            batch_losses = []
            for start in range(0, n_trials, batch_size):
                indices = permutation[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                prediction, _ = self.model(train_x_tensor[indices])
                loss = self._masked_mse(
                    prediction,
                    train_y_tensor[indices],
                    train_mask_tensor[indices],
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "GRUDecoder encountered a non-finite training loss."
                    )
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                optimizer.step()
                batch_losses.append(float(loss.detach().cpu().item()))

            train_loss = float(np.mean(batch_losses))
            val_loss = self._validation_loss(val_tensors)
            history_row = {"epoch": float(epoch + 1), "train_loss": train_loss}
            if val_loss is not None:
                history_row["val_loss"] = val_loss
            self.training_history.append(history_row)

            monitored_loss = val_loss if val_loss is not None else train_loss
            if monitored_loss + min_delta < best_val_loss:
                best_val_loss = monitored_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if patience > 0 and epochs_without_improvement >= patience:
                    if verbose:
                        print(
                            "GRUDecoder early stopping "
                            f"at epoch {epoch + 1}/{n_epochs} "
                            f"(best_loss={best_val_loss:.4f})",
                            flush=True,
                        )
                    break
            if verbose and (
                epoch == 0
                or (epoch + 1) % log_every == 0
                or epoch == n_epochs - 1
            ):
                progress = (
                    f"GRUDecoder epoch {epoch + 1}/{n_epochs}: "
                    f"train_loss={train_loss:.4f}"
                )
                if val_loss is not None:
                    progress += f", val_loss={val_loss:.4f}"
                print(progress, flush=True)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

    def predict(self, batch: DecoderBatch) -> np.ndarray:
        if not hasattr(self, "model"):
            raise RuntimeError("GRUDecoder has not been fit yet.")
        self.model.eval()
        x = torch.as_tensor(
            self._standardize_spikes(batch.spikes),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            prediction, _ = self.model(x)
        velocity = prediction.detach().cpu().numpy().astype(np.float32, copy=False)
        velocity = (
            velocity * self.target_std[None, None, :] + self.target_mean[None, None, :]
        )
        velocity[:, 0, :] = np.nan
        return velocity.astype(np.float32, copy=False)

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device != "auto":
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @staticmethod
    def _feature_stats(spikes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.nanmean(spikes, axis=(0, 1)).astype(np.float32, copy=False)
        std = np.nanstd(spikes, axis=(0, 1)).astype(np.float32, copy=False)
        mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32, copy=False)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(
            np.float32,
            copy=False,
        )
        return mean, std

    @staticmethod
    def _velocity_targets(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        velocity = np.full_like(target, np.nan, dtype=np.float32)
        velocity[:, 1:, :] = target[:, 1:, :] - target[:, :-1, :]
        mask = np.all(np.isfinite(velocity), axis=-1)
        return np.nan_to_num(velocity, nan=0.0), mask

    @staticmethod
    def _target_stats(
        target: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        valid_target = target[mask]
        mean = valid_target.mean(axis=0).astype(np.float32, copy=False)
        std = valid_target.std(axis=0).astype(np.float32, copy=False)
        std = np.where(std > 1e-6, std, 1.0).astype(np.float32, copy=False)
        return mean, std

    def _standardize_spikes(self, spikes: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(spikes), spikes, self.input_mean[None, None, :])
        return (
            (filled - self.input_mean[None, None, :]) / self.input_std[None, None, :]
        ).astype(
            np.float32,
            copy=False,
        )

    def _standardize_targets(self, target: np.ndarray) -> np.ndarray:
        return (
            (target - self.target_mean[None, None, :]) / self.target_std[None, None, :]
        ).astype(
            np.float32,
            copy=False,
        )

    @staticmethod
    def _masked_mse(
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.any(mask):
            return prediction.new_tensor(0.0)
        return torch.mean(torch.square(prediction[mask] - target[mask]))

    def _validation_loss(
        self,
        val_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> float | None:
        if val_tensors is None:
            return None
        val_x, val_y, val_mask = val_tensors
        self.model.eval()
        with torch.no_grad():
            prediction, _ = self.model(val_x)
            loss = self._masked_mse(prediction, val_y, val_mask)
        return float(loss.detach().cpu().item())
