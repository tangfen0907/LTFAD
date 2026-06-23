import unittest

import torch

from model.rfpd_ad import RFPDAD
from utils.config import build_solver_config


class RFPDADSamplingTest(unittest.TestCase):
    def build_model(self, **overrides):
        kwargs = {
            "input_dim": 3,
            "history_len": 19,
            "sample_points": 10,
            "pred_len": 1,
            "dense_channels": 4,
            "dilated_channels": 7,
            "dilation_t": 2,
            "mask_ratio": 0.2,
            "dropout": 0.0,
        }
        kwargs.update(overrides)
        return RFPDAD(**kwargs)

    def test_dense_and_dilated_views_both_contain_n_points(self):
        model = self.build_model(mask_ratio=0.0)
        model.eval()
        history = torch.arange(19.0).view(1, 19, 1).expand(-1, -1, 3)

        dense, dilated = model.select_views(history)

        self.assertEqual(tuple(dense.shape), (1, 10, 3))
        self.assertEqual(tuple(dilated.shape), (1, 10, 3))
        self.assertEqual(dense[0, :, 0].tolist(), list(range(9, 19)))
        self.assertEqual(dilated[0, :, 0].tolist(), list(range(0, 19, 2)))

    def test_m_and_n_kernel_counts_are_independent(self):
        model = self.build_model(dense_channels=3, dilated_channels=8, mask_ratio=0.0)
        self.assertEqual(model.dense_branch.conv.out_channels, 3)
        self.assertEqual(model.dilated_branch.conv.out_channels, 8)
        self.assertEqual(model.dense_branch.conv.kernel_size, (10, 3))
        self.assertEqual(model.dilated_branch.conv.kernel_size, (10, 3))

        pred_dense, pred_dilated = model(torch.randn(2, 19, 3))
        self.assertEqual(tuple(pred_dense.shape), (2, 1, 3))
        self.assertEqual(tuple(pred_dilated.shape), (2, 1, 3))

    def test_training_mask_hides_time_variable_points_without_full_rows(self):
        torch.manual_seed(7)
        model = self.build_model(mask_ratio=0.2)
        model.train()

        dense, dilated = model.select_views(torch.ones(4, 19, 3))
        mask = model.last_point_mask

        self.assertIsNotNone(mask)
        self.assertEqual(tuple(mask.shape), (4, 10, 3))
        self.assertEqual(mask.flatten(start_dim=1).sum(dim=1).tolist(), [6, 6, 6, 6])
        self.assertFalse(torch.any(mask.all(dim=-1)))
        self.assertTrue(torch.all(dense[mask] == 0))
        self.assertTrue(torch.all(dilated[mask] == 0))
        self.assertTrue(torch.all(dense[~mask] == 1))
        self.assertTrue(torch.all(dilated[~mask] == 1))

    def test_evaluation_does_not_randomly_mask_points(self):
        model = self.build_model(mask_ratio=0.2)
        model.eval()
        dense, dilated = model.select_views(torch.ones(2, 19, 3))
        self.assertIsNone(model.last_point_mask)
        self.assertTrue(torch.all(dense == 1))
        self.assertTrue(torch.all(dilated == 1))


class SamplingConfigTest(unittest.TestCase):
    def test_win_size_is_shared_n_and_context_expands_for_dilation(self):
        cfg = build_solver_config({"win_size": 10, "dilation_t": 2})
        self.assertEqual(cfg["sample_points"], 10)
        self.assertEqual(cfg["dense_kernel_t"], 10)
        self.assertEqual(cfg["dilated_kernel_t"], 10)
        self.assertEqual(cfg["context_span"], 19)

    def test_stale_unequal_kernel_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must both sample N points"):
            build_solver_config(
                {"win_size": 10, "dense_kernel_t": 10, "dilated_kernel_t": 5}
            )


if __name__ == "__main__":
    unittest.main()
