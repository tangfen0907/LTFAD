import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_factory.data_loader import get_loader_segment
from model.prototype_model import PointwisePrototypeModel
from utils.config import build_solver_config
from utils.loss import (
    prototype_anchor_ap_loss,
    reconstruction_loss,
    training_loss,
)
from utils.prototype import (
    print_prototype_usage_diagnostics,
    print_random_prototype_initialization,
)
from utils.result import (
    print_collapse_diagnostics,
    print_label_score_stats,
    print_score_stats,
    write_result_csv,
)
from utils.score import (
    embedding_std,
    score_from_reconstruction,
    target_from_window,
)

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


def progress_bar(iterable, **kwargs):
    if os.environ.get("LTFAD_DISABLE_TQDM", "0") == "1":
        return iterable
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


class Solver(object):
    """Training and evaluation solver for the current mainline model.

    Mainline assumptions:
    - flatten encoder only
    - random prototype initialization only
    - no k-means, hub loss, or legacy contrastive routes
    - threshold is always computed from train scores
    - anomaly score is local/prototype reconstruction disagreement with configurable variable reduction
    """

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
        # Flatten encoder uses one additional step so the model can reconstruct the last point.
        return int(self.win_size) + 1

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
        self.model = PointwisePrototypeModel(
            input_dim=self.input_c,
            embed_dim=self.embed_dim,
            win_size=self.win_size,
            dropout=self.dropout,
            activation=self.activation,
            recon_hidden_dim=self.recon_hidden_dim,
            prototype_k=self.prototype_k,
            prototype_top_k=self.prototype_top_k,
            flatten_conv_channels=self.flatten_conv_channels,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def _checkpoint_path(self):
        checkpoint_name = self.checkpoint_name
        if not checkpoint_name:
            checkpoint_name = f"{self._checkpoint_name_prefix()}.pt"
        return os.path.join(self.model_save_path, checkpoint_name)

    def _checkpoint_name_prefix(self):
        topk_suffix = "" if int(self.prototype_top_k) == 3 else f"_top{int(self.prototype_top_k)}"
        channels = int(self.flatten_conv_channels)
        return (
            f"pointwise_{self.dataset}_proto_flatten_last_shared_"
            f"c{channels}_k{int(self.prototype_k)}{topk_suffix}"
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
        try:
            self.model.load_state_dict(state_dict)
        except RuntimeError:
            result = self.model.load_state_dict(state_dict, strict=False)
            allowed_missing = {
                "prototype_memory.log_weight_scale",
            }
            allowed_unexpected = {
                "prototype_memory.log_weight_scale",
            }
            missing = set(result.missing_keys)
            unexpected = set(result.unexpected_keys)
            if missing <= allowed_missing and unexpected <= allowed_unexpected:
                missing_text = ", ".join(sorted(missing))
                unexpected_text = ", ".join(sorted(unexpected))
                print(
                    "[Checkpoint] legacy prototype weighting keys differ "
                    f"(missing: {missing_text or 'none'}; "
                    f"unexpected: {unexpected_text or 'none'}); using initialized weighting"
                )
            else:
                raise
        print(f"[Checkpoint] loaded from {path}")

    def _make_local_view(self, x):
        return x

    def _forward_loss(self, x, include_ap=True):
        x_local = self._make_local_view(x)
        target = target_from_window(x)
        z_local, z_proto, xhat_local, xhat_proto = self.model(x_local)

        local_loss = reconstruction_loss(xhat_local, target)
        proto_loss = reconstruction_loss(xhat_proto, target)
        consistency_loss = reconstruction_loss(xhat_local, xhat_proto)

        ap_loss = x.new_tensor(0.0)
        if bool(include_ap):
            ap_loss = prototype_anchor_ap_loss(
                z_local,
                self.model.prototype_memory.prototypes,
                temperature=float(self.ap_temperature),
            )

        loss = training_loss(
            local_loss,
            proto_loss,
            consistency_loss,
            ap_loss,
            local_loss_weight=float(self.local_loss_weight),
            prototype_loss_weight=float(self.prototype_loss_weight),
            prototype_consistency_weight=float(self.prototype_consistency_weight),
            ap_loss_weight=float(self.ap_loss_weight),
        )
        score = score_from_reconstruction(
            xhat_local,
            xhat_proto,
            variable_score_reduction=self.variable_score_reduction,
        )
        return loss, score, z_local, z_proto, ap_loss

    def _forward_local_pretrain_loss(self, x):
        x_local = self._make_local_view(x)
        target = target_from_window(x)
        z_local = self.model.encode_local(x_local)
        xhat_local = self.model.reconstruct(z_local)
        local_loss = reconstruction_loss(xhat_local, target)
        score = ((xhat_local - target) ** 2).max(dim=-1).values
        return local_loss, score, z_local

    def _pretrain_encoder(self):
        total_epochs = int(self.pretrain_encoder_epochs)
        if total_epochs <= 0:
            return

        print("\n========== Encoder local reconstruction pretraining ==========")
        for epoch in range(1, total_epochs + 1):
            start_time = time.time()
            self.model.train()
            losses = []
            scores = []
            z_local_stds = []

            train_iter = progress_bar(
                self.train_loader,
                desc=f"Pretrain {epoch:03d}/{total_epochs:03d}",
                leave=True,
                dynamic_ncols=True,
            )
            for input_data, _ in train_iter:
                x = input_data.float().to(self.device)
                self.optimizer.zero_grad()
                loss, score, z_local = self._forward_local_pretrain_loss(x)
                loss.backward()
                self.optimizer.step()

                losses.append(float(loss.item()))
                scores.append(score.detach().cpu().numpy())
                z_local_stds.append(embedding_std(z_local))
                if hasattr(train_iter, "set_postfix"):
                    train_iter.set_postfix(
                        local_loss=f"{float(loss.item()):.6f}",
                        recon_score=f"{float(score.detach().mean().item()):.6f}",
                    )

            epoch_scores = np.concatenate(scores, axis=0) if scores else np.array([])
            print(
                f"Pretrain {epoch:03d}/{total_epochs:03d} | "
                f"local_loss={np.mean(losses):.6f} | "
                f"recon_score_mean={np.mean(epoch_scores):.6f} | "
                f"recon_score_std={np.std(epoch_scores):.6f} | "
                f"z_local_std={np.mean(z_local_stds):.6f} | "
                f"time={time.time() - start_time:.2f}s"
            )

    def _train_one_epoch(self, epoch):
        start_time = time.time()
        self.model.train()
        losses = []
        ap_losses = []
        scores = []
        z_local_stds = []
        z_proto_stds = []

        train_iter = progress_bar(
            self.train_loader,
            desc=f"Epoch {epoch:03d}/{int(self.num_epochs):03d} train",
            leave=True,
            dynamic_ncols=True,
        )
        for input_data, _ in train_iter:
            x = input_data.float().to(self.device)

            self.optimizer.zero_grad()
            loss, score, z_local, z_proto, ap_loss = self._forward_loss(x)
            loss.backward()
            self.optimizer.step()

            losses.append(float(loss.item()))
            ap_losses.append(float(ap_loss.detach().item()))
            scores.append(score.detach().cpu().numpy())
            z_local_stds.append(embedding_std(z_local))
            z_proto_stds.append(embedding_std(z_proto))

            if hasattr(train_iter, "set_postfix"):
                train_iter.set_postfix(
                    loss=f"{float(loss.item()):.6f}",
                    score=f"{float(score.detach().mean().item()):.6f}",
                    ap=f"{float(ap_loss.detach().item()):.6f}",
                )

        epoch_scores = np.concatenate(scores, axis=0) if scores else np.array([])
        print(
            f"Epoch {epoch:03d}/{int(self.num_epochs):03d} | "
            f"loss={np.mean(losses):.6f} | "
            f"ap_loss={np.mean(ap_losses):.6f} | "
            f"score_mean={np.mean(epoch_scores):.6f} | "
            f"score_std={np.std(epoch_scores):.6f} | "
            f"z_local_std={np.mean(z_local_stds):.6f} | "
            f"z_proto_std={np.mean(z_proto_stds):.6f} | "
            f"time={time.time() - start_time:.2f}s"
        )

    def train(self):
        self._pretrain_encoder()
        print_random_prototype_initialization(self.model)
        print("\n========== Pointwise last-point reconstruction training ==========")

        for epoch in range(1, int(self.num_epochs) + 1):
            self._train_one_epoch(epoch)

        self._save_checkpoint()
        print_prototype_usage_diagnostics(
            model=self.model,
            train_loader=self.train_loader,
            device=self.device,
            prototype_k=self.prototype_k,
            make_local_view=self._make_local_view,
            progress_bar=progress_bar,
        )

    @torch.no_grad()
    def score_loader(self, loader, return_labels=False, desc="score"):
        self.model.eval()
        all_scores = []
        all_labels = []
        z_local_stds = []
        z_proto_stds = []

        score_iter = progress_bar(
            loader,
            desc=desc,
            leave=True,
            dynamic_ncols=True,
        )
        for input_data, labels in score_iter:
            x = input_data.float().to(self.device)
            _, score, z_local, z_proto, _ = self._forward_loss(x, include_ap=False)
            all_scores.append(score.detach().cpu().numpy())
            z_local_stds.append(embedding_std(z_local))
            z_proto_stds.append(embedding_std(z_proto))

            if hasattr(score_iter, "set_postfix"):
                score_iter.set_postfix(score=f"{float(score.detach().mean().item()):.6f}")

            if return_labels:
                label_values = labels[:, -1]
                all_labels.append(label_values.detach().cpu().numpy())

        scores = np.concatenate(all_scores, axis=0).reshape(-1)
        labels = None
        if return_labels:
            labels = np.concatenate(all_labels, axis=0).reshape(-1)

        stats = {
            "z_local_std": float(np.mean(z_local_stds)) if z_local_stds else 0.0,
            "z_proto_std": float(np.mean(z_proto_stds)) if z_proto_stds else 0.0,
        }
        return scores, labels, stats

    def _compute_threshold(self, train_scores):
        threshold_quantile = float(self.anormly_ratio)
        return np.quantile(train_scores, threshold_quantile)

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

        score_target = "last-point"
        print(f"\n========== Pointwise {score_target} reconstruction evaluation ({score_target} score) ==========")
        train_scores, _, train_stats = self.score_loader(
            self.train_loader,
            return_labels=False,
            desc="Scoring train",
        )
        test_scores, test_labels, test_stats = self.score_loader(
            self.test_loader,
            return_labels=True,
            desc="Scoring test",
        )

        print_score_stats("train", train_scores)
        print_score_stats("test", test_scores)
        print_label_score_stats(test_scores, test_labels)
        print_collapse_diagnostics(
            train_scores=train_scores,
            test_scores=test_scores,
            train_stats=train_stats,
            test_stats=test_stats,
            collapse_eps=self.collapse_eps,
        )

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
