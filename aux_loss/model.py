"""Fixed-k and GABA SDMLP for the AUX study."""
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from models import SDM, Top_K
from py_scripts.model_params import ModelStyles, assign_model_params, default_settings


@dataclass(frozen=True)
class Method:
    gaba: bool = False
    frequency: str = ""
    annealed: bool = False


METHODS = {
    "AUX-E1": Method(gaba=True),
    "AUX-E2": Method(),
    "AUX-E3": Method(frequency="batch"),
    "AUX-E4a": Method(frequency="cumulative"),
    "AUX-E4b": Method(frequency="ema"),
    "AUX-E5a": Method(frequency="batch", annealed=True),
    "AUX-E5b": Method(frequency="cumulative", annealed=True),
}
WIDTH = 1000
BATCH = 128
THRESHOLD = 500_000
COEFFICIENT = 0.01
TEMPERATURE = 1.0
BETA = 0.999


class StudyTopK(Top_K):
    def __init__(self, model, method, anneal_steps, coefficient, temperature):
        params = model.params
        super().__init__(params, WIDTH, model.log_wandb, model.return_curr_ep)
        self.method = method
        self.anneal_steps = anneal_steps
        self.coefficient = coefficient
        self.temperature = temperature
        # The upstream GABA tensor is a plain attribute. Register it so device moves
        # and state_dict use the same state as the forward pass.
        counters = self.neuron_activation_counters
        del self.neuron_activation_counters
        self.register_buffer("neuron_activation_counters", counters)
        self.register_buffer("historical_counts", torch.zeros(WIDTH, dtype=torch.int32))
        self.register_buffer("ema", torch.full((WIDTH,), 1 / WIDTH))
        self.register_buffer("steps", torch.zeros((), dtype=torch.int32))

    def coefficients(self):
        return torch.clamp(-1 + (2 / THRESHOLD) * self.neuron_activation_counters, -1, 1)

    def select(self, raw):
        scores = F.relu(raw)
        # Sorted k+1 makes the first k indices explicit even at a tie.
        values, indices = scores.topk(self.params.k_min + 1, dim=1)
        amount = values[:, -1:].detach()
        response = self.coefficients().type_as(raw) if self.method.gaba else 1
        return F.relu(scores - response * amount), indices[:, :-1]

    def forward(self, raw, k_dim=1, layer_ind=None):
        post, members = self.select(raw)
        if self.training and torch.is_grad_enabled():
            self.raw = raw
            self.post = post.detach()
            self.members = members.detach()
            if self.method.gaba:
                self.neuron_activation_counters.add_((post.detach() > 0).sum(dim=0, keepdim=True))
        return post

    def auxiliary(self, step):
        if not self.method.frequency:
            return None, 0.0
        with torch.no_grad():
            members = self.members.reshape(-1)
            counts = torch.zeros_like(self.historical_counts)
            counts.scatter_add_(0, members, torch.ones_like(members, dtype=counts.dtype))
            batch_frequency = counts.float() / members.numel()
            if self.method.frequency == "cumulative":
                self.historical_counts.add_(counts)
                # Total is positive after the first nonempty batch.
                frequency = self.historical_counts.float()
                frequency = frequency / frequency.sum().clamp_min(1)
            elif self.method.frequency == "ema":
                self.ema.lerp_(batch_frequency, 1 - BETA)
                frequency = self.ema
            else:
                frequency = batch_frequency
        probability = (self.raw / self.temperature).softmax(dim=1).mean(dim=0)
        weight = self.coefficient
        if self.method.annealed:
            weight *= max(0.0, 1 - step / self.anneal_steps)
        return WIDTH * torch.dot(frequency, probability), weight


def build_model(method, k, device, pretrain=False, anneal_steps=0,
                coefficient=COEFFICIENT, temperature=TEMPERATURE):
    settings = dict(default_settings, **assign_model_params(ModelStyles.SDM))
    settings.update(
        device=device, input_size=256, output_size=1000 if pretrain else 10,
        img_dim=None, nneurons=[WIDTH], k_max=None, k_min=k,
        num_binary_activations_for_gaba_switch=THRESHOLD,
        logger=None, log_metrics=False, log_for_dead_neurons=False,
        count_dead_train_neurons=False, log_gradients=False,
        opt="SGDM" if pretrain else "SGD", lr=0.03 if pretrain else 0.05,
        sgdm_momentum=0.9, gradient_clip=1.0,
    )
    params = SimpleNamespace(**settings)
    model = SDM(params)
    model.sdm_module.top_k = StudyTopK(model, method, anneal_steps, coefficient, temperature)
    model.to(device)
    return model


def transfer_pretraining(model, checkpoint, method_name, k, anneal_steps):
    """Load addresses and utilization state while preserving the new ten-way head."""
    meta = checkpoint["config"]
    if (meta["experiment"], meta["k"], meta["stage"], meta["anneal_steps"]) != (
        method_name, k, "pretrain", anneal_steps
    ):
        raise ValueError("Continual learning requires a matching AUX pretraining checkpoint")
    layer = model.sdm_module.top_k
    if layer.method.frequency and (meta.get("coefficient", COEFFICIENT), meta.get("temperature", TEMPERATURE)) != (
        layer.coefficient, layer.temperature
    ):
        raise ValueError("Pretraining checkpoint has a different auxiliary coefficient or temperature")
    source = {key: value for key, value in checkpoint["model"].items() if "purkinje_layer" not in key}
    missing, unexpected = model.load_state_dict(source, strict=False)
    if missing != ["sdm_module.purkinje_layer.weight"] or unexpected:
        raise ValueError(f"Incompatible pretraining state: {missing}, {unexpected}")


def gradient_diagnostics(ce, auxiliary, coefficient, addresses, post):
    if auxiliary is None:
        return None
    ce_grad, = torch.autograd.grad(ce, addresses, retain_graph=True)
    aux_grad, = torch.autograd.grad(auxiliary, addresses, retain_graph=True)
    ce_norm = ce_grad.norm()
    aux_norm = aux_grad.norm()
    inactive = ~(post > 0).any(dim=0)
    return {
        "ce_norm": float(ce_norm),
        "aux_norm": float(aux_norm),
        "weighted_ratio": float(coefficient * aux_norm / (ce_norm + 1e-12)),
        "cosine": float((ce_grad * aux_grad).sum() / (ce_norm * aux_norm + 1e-12)),
        "nonwinning_aux_gradient_neurons": int(((aux_grad.abs().sum(1) > 0) & inactive).sum()),
    }
