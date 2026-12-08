"""Focused checks for mathematical, state and optimizer invariants."""
import argparse
import io
import unittest

import torch
import torch.nn.functional as F

from models import Top_K
from .model import METHODS, WIDTH, build_model, gradient_diagnostics, transfer_pretraining

DEVICE = "cpu"


class StudyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def model(self, experiment, k=10, pretrain=False):
        method = METHODS[experiment]
        model = build_model(method, k, torch.device(DEVICE), pretrain,
                            anneal_steps=5 if method.annealed else 0)
        model.check_enforce_pos_and_l2_norm_weights()
        return model

    def test_initialization_matches(self):
        a = self.model("AUX-E1")
        a_weights = [p.clone() for p in a.parameters()]
        for experiment in METHODS:
            torch.manual_seed(0)
            b = self.model(experiment)
            for one, two in zip(a_weights, b.parameters()):
                self.assertTrue(torch.equal(one, two))

    def test_upstream_gaba(self):
        for k in (1, 10):
            model = self.model("AUX-E1", k)
            layer = model.sdm_module.top_k
            baseline = Top_K(model.params, WIDTH, model.log_wandb, model.return_curr_ep)
            layer.neuron_activation_counters.copy_(torch.arange(WIDTH, device=DEVICE) * 500)
            baseline.neuron_activation_counters.copy_(layer.neuron_activation_counters)
            features = torch.randn(9, WIDTH, device=DEVICE, requires_grad=True)
            torch.testing.assert_close(layer(features), baseline(features), atol=0, rtol=0)
            torch.testing.assert_close(layer.neuron_activation_counters, baseline.neuron_activation_counters)

    def test_subtraction_and_ties(self):
        for k in (1, 10):
            layer = self.model("AUX-E2", k).sdm_module.top_k
            raw = torch.arange(WIDTH, device=DEVICE, dtype=torch.float32).reshape(1, -1)
            post, indices = layer.select(raw)
            self.assertEqual(int((post > 0).sum()), k)
            self.assertEqual(int(indices[0, 0]), WIDTH - 1)
            torch.testing.assert_close(post, (raw - (WIDTH-k-1)).relu())
            tied, membership = layer.select(torch.ones_like(raw))
            self.assertEqual(membership.numel(), k)
            self.assertEqual(int((tied > 0).sum()), 0)

    def test_auxiliary_math(self):
        for experiment in ("AUX-E3", "AUX-E4a", "AUX-E4b"):
            layer = self.model(experiment).sdm_module.top_k
            layer.raw = torch.randn(WIDTH // 10, WIDTH, device=DEVICE, requires_grad=True)
            layer.members = torch.arange(WIDTH, device=DEVICE).reshape(-1, 10)
            loss, coefficient = layer.auxiliary(0)
            self.assertAlmostEqual(float(loss), 1, places=5)
            self.assertEqual(coefficient, 0.01)
            self.assertAlmostEqual(float(layer.raw.softmax(1).mean(0).sum()), 1, places=5)
            if experiment == "AUX-E4a":
                self.assertTrue(torch.all(layer.historical_counts == 1))
            if experiment == "AUX-E4b":
                self.assertAlmostEqual(float(layer.ema.sum()), 1, places=5)

    def test_history_ema_and_inert_evaluation(self):
        x = torch.randn(8, 256, device=DEVICE)
        for experiment in ("AUX-E1", "AUX-E4a", "AUX-E4b", "AUX-E5b"):
            model = self.model(experiment, k=1)
            layer = model.sdm_module.top_k
            for step in range(3):
                model(x)
                old = layer.ema.clone()
                if layer.method.frequency:
                    layer.auxiliary(step)
                if experiment == "AUX-E4b":
                    count = torch.zeros_like(old)
                    count.scatter_add_(0, layer.members.flatten(), torch.full((8,), 1/8, device=DEVICE))
                    torch.testing.assert_close(layer.ema, old * 0.999 + 0.001 * count)
            if layer.method.frequency == "cumulative":
                self.assertEqual(int(layer.historical_counts.sum()), 24)
            before = {k: v.clone() for k, v in model.state_dict().items()}
            with torch.no_grad():
                model(x)  # even a no-grad forward while in train mode is read-only
                model.eval()(x)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]), name)

    def test_gradient_diagnostics_do_not_touch_training(self):
        model = self.model("AUX-E3", k=1)
        layer = model.sdm_module.top_k
        addresses = model.sdm_module.fc1.weight
        optimizer = model.configure_optimizers()
        features = torch.rand(12, 256, device=DEVICE)
        logits = model(features)
        ce = F.cross_entropy(logits, torch.arange(12, device=DEVICE) % 10)
        auxiliary, weight = layer.auxiliary(0)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        loss = ce + weight * auxiliary
        expected = torch.autograd.grad(loss, addresses, retain_graph=True)[0]
        diagnostic = gradient_diagnostics(ce, auxiliary, weight, addresses, layer.post)
        self.assertGreater(diagnostic["nonwinning_aux_gradient_neurons"], 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, state[name]))
        loss.backward()
        torch.testing.assert_close(addresses.grad, expected)
        optimizer.step()
        model.check_enforce_pos_and_l2_norm_weights()
        self.assertTrue(all(bool((p >= 0).all()) for p in model.parameters()))
        torch.testing.assert_close(addresses.norm(dim=1), torch.ones(WIDTH, device=DEVICE))

    def test_checkpoint_and_pretraining_transfer(self):
        source = self.model("AUX-E5b", pretrain=True)
        layer = source.sdm_module.top_k
        source(torch.ones(8, 256, device=DEVICE))
        layer.auxiliary(0)
        layer.steps.fill_(2)
        stream = io.BytesIO()
        torch.save(dict(model=source.state_dict(), config=dict(
            experiment="AUX-E5b", stage="pretrain", k=10, anneal_steps=5)), stream)
        stream.seek(0)
        checkpoint = torch.load(stream, weights_only=True)
        resumed = self.model("AUX-E5b", pretrain=True)
        resumed.load_state_dict(checkpoint["model"])
        target = self.model("AUX-E5b")
        head = target.sdm_module.purkinje_layer.weight.detach().clone()
        transfer_pretraining(target, checkpoint, "AUX-E5b", 10, 5)
        torch.testing.assert_close(target.sdm_module.purkinje_layer.weight, head)
        for model in (target, resumed):
            layer = model.sdm_module.top_k
            self.assertEqual(int(layer.steps), 2)
            self.assertEqual(int(layer.historical_counts.sum()), 80)
            model(torch.ones(4, 256, device=DEVICE))
            _, weight = layer.auxiliary(int(layer.steps))
            self.assertAlmostEqual(weight, 0.006)
            self.assertEqual(int(layer.historical_counts.sum()), 120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    options, unittest_args = parser.parse_known_args()
    DEVICE = options.device
    torch.set_num_threads(1)
    unittest.main(argv=[__file__, *unittest_args])
