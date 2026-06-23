import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_factory.data_loader import get_loader_segment
from model.rfpd_ad import RFPDAD
from utils.config import build_solver_config
from utils.loss import prediction_loss
from utils.result import (
    print_label_score_stats,
    print_score_stats,
    write_result_csv,
)
from utils.score import score_from_prediction_discrepancy

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


def progress_bar(iterable, **kwargs):
    if os.environ.get("RFPD_DISABLE_TQDM", "0") == "1":
        return iterable
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


class Solver(object):
    """Training and evaluation solver for RFPD-AD."""

    def __init__(self, config):
        cfg = build_solver_config(config)
        self.config = cfg
        self.__dict__.update(cfg)

        self.device = self._build_device()
        self._configure_torch_backends()
        self._build_loaders()
        self.input_c = self._resolve_input_dim()
        self._build_model()

    def _build_device(self):
        requested = str(getattr(self, "device", "cuda") or "cuda").strip().lower()
        if not bool(getattr(self, "use_gpu", True)):
            requested = "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)

    def _configure_torch_backends(self):
        if self.device.type != "cuda":
            return
        allow_tf32 = bool(getattr(self, "enable_tf32", False))
        try:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.backends.cudnn.allow_tf32 = allow_tf32
        except Exception:
            pass
        try:
            torch.backends.cudnn.benchmark = bool(getattr(self, "cudnn_benchmark", False))
        except Exception:
            pass

    def _loader_win_size(self):
        return self._history_span() + int(self.pred_len)

    def _history_span(self):
        """Raw history needed to select N points at the requested dilation."""
        return (int(self.win_size) - 1) * int(self.dilation_t) + 1

    def _build_loaders(self):
        data_root = os.path.join("dataset", self.data_path)
        loader_win_size = self._loader_win_size()
        train_loader = get_loader_segment(
            self.index,
            data_root,
            batch_size=self.batch_size,
            win_size=loader_win_size,
            step=self.step,
            mode="train",
            dataset=self.dataset,
        )
        test_loader = get_loader_segment(
            self.index,
            data_root,
            batch_size=self.batch_size,
            win_size=loader_win_size,
            step=self.step,
            mode="test",
            dataset=self.dataset,
        )
        self.train_loader = self._wrap_loader(train_loader, shuffle=True)
        self.test_loader = self._wrap_loader(test_loader, shuffle=False)

    def _wrap_loader(self, loader, shuffle):
        num_workers = max(0, int(self.num_workers))
        pin_memory = bool(self.pin_memory) and self.device.type == "cuda"
        generator = torch.Generator()
        generator.manual_seed(int(self.seed))
        return DataLoader(
            dataset=loader.dataset,
            batch_size=int(self.batch_size),
            shuffle=bool(shuffle),
            num_workers=num_workers,
            drop_last=False,
            pin_memory=pin_memory,
            generator=generator,
        )

    def _resolve_input_dim(self):
        inferred = None
        dataset = getattr(self.train_loader, "dataset", None)
        train_data = getattr(dataset, "train", None)
        if train_data is not None and hasattr(train_data, "shape") and len(train_data.shape) == 2:
            inferred = int(train_data.shape[1])

        configured = int(self.input_c) if self.input_c is not None else 0
        if inferred is None:
            if configured <= 0:
                raise ValueError("input_c must be set when data channel count cannot be inferred")
            return configured

        if configured > 0 and configured != inferred:
            print(f"[Config] input_c={configured} differs from data channels={inferred}; using data channels")
        return inferred

    def _build_model(self):
        self.model = RFPDAD(
            input_dim=self.input_c,
            history_len=self._history_span(),
            sample_points=self.win_size,
            pred_len=self.pred_len,
            dense_channels=self.dense_channels,
            dilated_channels=self.dilated_channels,
            dilation_t=self.dilation_t,
            mask_ratio=self.mask_ratio,
            dropout=self.dropout,
            activation=self.activation,
        ).to(self.device)
        self.sample_points = int(self.model.sample_points)
        self.context_span = int(self.model.history_len)
        self.masked_points = int(self.model.masked_points)
        self.config["sample_points"] = self.sample_points
        self.config["context_span"] = self.context_span
        self.config["masked_points"] = self.masked_points
        self.config["mask_granularity"] = "time_variable_point"
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def _checkpoint_path(self):
        checkpoint_name = self.checkpoint_name
        if not checkpoint_name:
            checkpoint_name = f"{self._checkpoint_name_prefix()}.pt"
        return os.path.join(self.model_save_path, checkpoint_name)

    def _checkpoint_name_prefix(self):
        return (
            f"rfpd_{self.dataset}_N{self.sample_points}_H{int(self.pred_len)}_"
            f"m{int(self.dense_channels)}_n{int(self.dilated_channels)}_"
            f"dil{int(self.dilation_t)}_mask{float(self.mask_ratio):g}"
        )

    def _latest_checkpoint_path(self):
        if self.checkpoint_name:
            return self._checkpoint_path()
        prefix = self._checkpoint_name_prefix()
        if not os.path.isdir(self.model_save_path):
            return self._checkpoint_path()
        candidates = []
        for name in os.listdir(self.model_save_path):
            if name.startswith(prefix) and name.endswith(".pt"):
                path = os.path.join(self.model_save_path, name)
                candidates.append((os.path.getmtime(path), path))
        if not candidates:
            return self._checkpoint_path()
        candidates.sort(reverse=True)
        return candidates[0][1]

    def _save_checkpoint(self):
        os.makedirs(self.model_save_path, exist_ok=True)
        torch.save(self.model.state_dict(), self._checkpoint_path())
        print(f"[Checkpoint] saved to {self._checkpoint_path()}")

    def load_checkpoint(self):
        path = self._latest_checkpoint_path()
        if not os.path.exists(path):
            raise FileNotFoundError(f"checkpoint not found: {path}")
        state_dict = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        print(f"[Checkpoint] loaded from {path}")

    def _split_history_target(self, x):
        history_len = self._history_span()
        pred_len = int(self.pred_len)
        expected = history_len + pred_len
        if x.dim() != 3:
            raise ValueError(f"Expected window [B,L+H,M], got {tuple(x.shape)}")
        if int(x.size(1)) < expected:
            raise ValueError(f"Expected at least {expected} time steps, got {int(x.size(1))}")
        history = x[:, :history_len, :]
        target = x[:, history_len:history_len + pred_len, :]
        return history, target

    def _forward_loss(self, x):
        history, target = self._split_history_target(x)
        pred_dense, pred_dilated = self.model(history)

        loss_dense = prediction_loss(pred_dense, target)
        loss_dilated = prediction_loss(pred_dilated, target)
        loss_agreement = prediction_loss(pred_dense, pred_dilated)
        loss = loss_dense + loss_dilated + float(self.agreement_weight) * loss_agreement

        score = score_from_prediction_discrepancy(
            pred_dense,
            pred_dilated,
            horizon_score_reduction=self.horizon_score_reduction,
            variable_score_reduction=self.variable_score_reduction,
        )
        return loss, score, loss_dense, loss_dilated, loss_agreement

    def _train_one_epoch(self, epoch):
        start_time = time.time()
        self.model.train()
        losses = []
        dense_losses = []
        dilated_losses = []
        agreement_losses = []
        scores = []

        train_iter = progress_bar(
            self.train_loader,
            desc=f"Epoch {epoch:03d}/{int(self.num_epochs):03d} train",
            leave=True,
            dynamic_ncols=True,
        )
        for input_data, _ in train_iter:
            x = input_data.float().to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            loss, score, loss_dense, loss_dilated, loss_agreement = self._forward_loss(x)
            loss.backward()
            self.optimizer.step()

            losses.append(float(loss.item()))
            dense_losses.append(float(loss_dense.detach().item()))
            dilated_losses.append(float(loss_dilated.detach().item()))
            agreement_losses.append(float(loss_agreement.detach().item()))
            scores.append(score.detach().cpu().numpy())

            if hasattr(train_iter, "set_postfix"):
                train_iter.set_postfix(
                    loss=f"{float(loss.item()):.6f}",
                    score=f"{float(score.detach().mean().item()):.6f}",
                )

        epoch_scores = np.concatenate(scores, axis=0) if scores else np.array([0.0])
        print(
            f"Epoch {epoch:03d}/{int(self.num_epochs):03d} | "
            f"loss={np.mean(losses):.6f} | "
            f"dense_loss={np.mean(dense_losses):.6f} | "
            f"dilated_loss={np.mean(dilated_losses):.6f} | "
            f"agreement_loss={np.mean(agreement_losses):.6f} | "
            f"score_mean={np.mean(epoch_scores):.6f} | "
            f"score_std={np.std(epoch_scores):.6f} | "
            f"time={time.time() - start_time:.2f}s"
        )

    def train(self):
        print("\n========== RFPD-AD training ==========")
        for epoch in range(1, int(self.num_epochs) + 1):
            self._train_one_epoch(epoch)
        self._save_checkpoint()

    @torch.no_grad()
    def score_loader(self, loader, return_labels=False, desc="score"):
        self.model.eval()
        all_scores = []
        all_labels = []

        score_iter = progress_bar(
            loader,
            desc=desc,
            leave=True,
            dynamic_ncols=True,
        )
        for input_data, labels in score_iter:
            x = input_data.float().to(self.device, non_blocking=True)
            _, score, _, _, _ = self._forward_loss(x)
            all_scores.append(score.detach().cpu().numpy())

            if hasattr(score_iter, "set_postfix"):
                score_iter.set_postfix(score=f"{float(score.detach().mean().item()):.6f}")

            if return_labels:
                label_values = labels[:, -1]
                if label_values.dim() > 1:
                    reduce_dims = tuple(range(1, label_values.dim()))
                    label_values = torch.amax(label_values, dim=reduce_dims)
                all_labels.append(label_values.detach().cpu().numpy())

        scores = np.concatenate(all_scores, axis=0).reshape(-1)
        labels = None
        if return_labels:
            labels = np.concatenate(all_labels, axis=0).reshape(-1)
        return scores, labels

    def _threshold_ratios(self):
        sweep = getattr(self, "threshold_sweep", None)
        if not sweep:
            return [float(self.anormly_ratio)]
        return [float(ratio) for ratio in sweep]

    def _evaluate_predictions(self, test_scores, test_labels, threshold):
        pred = (test_scores > threshold).astype(int)
        gt = test_labels.astype(int)
        from sklearn.metrics import accuracy_score
        from sklearn.metrics import precision_recall_fscore_support

        raw_accuracy = accuracy_score(gt, pred)
        raw_precision, raw_recall, raw_f_score, _ = precision_recall_fscore_support(
            gt,
            pred,
            average="binary",
            zero_division=0,
        )
        try:
            from metrics.f1_score_f1_pa import get_adjust_F1PA

            point_adjusted = get_adjust_F1PA(pred.copy(), gt.copy())
        except Exception as exc:
            print(f"[MetricsWarning] point-adjusted F1 failed: {exc}")
            point_adjusted = (0.0, 0.0, 0.0, 0.0)

        try:
            from metrics.metrics import combine_all_evaluation_scores

            metric_scores = combine_all_evaluation_scores(pred.copy(), gt.copy(), test_scores.copy())
        except Exception as exc:
            print(f"[MetricsWarning] extended metrics failed: {exc}")
            metric_scores = {}

        return {
            "raw": (raw_accuracy, raw_precision, raw_recall, raw_f_score),
            "point_adjusted": point_adjusted,
            "metrics": metric_scores,
        }

    def _print_evaluation_result(self, result):
        accuracy, precision, recall, f_score = result["raw"]
        print(
            "Raw Accuracy : {:0.4f}, Precision : {:0.4f}, Recall : {:0.4f}, F-score : {:0.4f}".format(
                accuracy,
                precision,
                recall,
                f_score,
            )
        )

        pa_accuracy, pa_precision, pa_recall, pa_f_score = result["point_adjusted"]
        print(
            "PA  Accuracy : {:0.4f}, Precision : {:0.4f}, Recall : {:0.4f}, F-score : {:0.4f}".format(
                pa_accuracy,
                pa_precision,
                pa_recall,
                pa_f_score,
            )
        )
        for key, value in result.get("metrics", {}).items():
            print("{0:21} : {1:0.4f}".format(key, value))

    def test(self, load_model=False):
        if load_model:
            self.load_checkpoint()

        print("\n========== RFPD-AD prediction-discrepancy evaluation ==========")
        train_scores, _ = self.score_loader(
            self.train_loader,
            return_labels=False,
            desc="Scoring train",
        )
        test_scores, test_labels = self.score_loader(
            self.test_loader,
            return_labels=True,
            desc="Scoring test",
        )

        print_score_stats("train", train_scores)
        print_score_stats("test", test_scores)
        print_label_score_stats(test_scores, test_labels)

        score_stats = {
            "score_mean": float(np.mean(test_scores)),
            "score_std": float(np.std(test_scores)),
            "score_max": float(np.max(test_scores)),
        }
        threshold_ratios = self._threshold_ratios()
        if len(threshold_ratios) > 1:
            sweep_text = ", ".join(f"{ratio:.3f}" for ratio in threshold_ratios)
            print(f"threshold_sweep: {sweep_text}")

        best_result = None
        best_pa_f_score = None
        for ratio in threshold_ratios:
            threshold = np.quantile(train_scores, float(ratio))
            print("================ Threshold Setting ===============")
            print("threshold computed from train scores")
            print(f"anormly_ratio: {float(ratio):.3f}")
            print(f"Threshold: {threshold:.6f}")

            result = self._evaluate_predictions(test_scores, test_labels, threshold)
            result["score_stats"] = dict(score_stats)
            result["threshold"] = threshold
            result["anormly_ratio"] = round(float(ratio), 3)

            self._print_evaluation_result(result)
            write_result_csv(
                result=result,
                config=self.config,
                result_dir=self.result_dir,
                result_csv_path=self.result_csv_path,
            )

            pa_f_score = float(result["point_adjusted"][3])
            if best_pa_f_score is None or pa_f_score > best_pa_f_score:
                best_pa_f_score = pa_f_score
                best_result = result

        if len(threshold_ratios) > 1 and best_result is not None:
            print("================ Best Threshold Sweep Result ===============")
            print(f"anormly_ratio: {float(best_result['anormly_ratio']):.3f}")
            print(f"Threshold: {float(best_result['threshold']):.6f}")
            print(f"PA F-score: {float(best_result['point_adjusted'][3]):.4f}")

        return best_result
