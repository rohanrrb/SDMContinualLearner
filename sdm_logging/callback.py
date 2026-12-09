"""
Plasticity logging for SDMLP continual-learning runs (see ../../LOGGING_SPEC.md).

Implemented as a PyTorch-Lightning callback so the repo's own training loop
(models/Base_Model.py) runs unmodified.

Hard rule: logging must not change training.
  * Everything runs under torch.no_grad().
  * Training-time quantities are captured with forward hooks that only store
    detached tensors.
  * Extra evaluation passes (probe set, test accuracy) use `readonly_forward`,
    a re-implementation of SDM.forward that does NOT touch the Top_K GABA
    counters or SDMBase.activation_summer (calling the real module would
    increment those counters and shift the GABA switch).
  * Randomness used by logging comes from a private numpy Generator.

Win definition used here: a neuron "wins" for an input iff its post-activation
(output of Top_K, i.e. after subtracting the (k+1)-th value) is > 0. Once the
GABA switch has finished this is exactly the top-k set. Before the switch,
nearly every neuron is active, so usage statistics (wins.npy, frac_ever_used,
old/fresh, recruited, dead_ever) only count wins from the GABA-switch milestone
onward. Raw counts including the pre-switch phase are saved in wins_all.npy.
"""
import csv
import hashlib
import json
import math
import os
import time

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gaba_response(top_k_module):
    """Per-neuron GABA coefficient in [-1, 1] (read-only copy of Top_K logic)."""
    c = top_k_module.neuron_activation_counters
    lin = 2 / top_k_module.linear_coef_threshold
    return torch.clamp(-1 + lin * c, -1.0, 1.0)  # shape [1, N]


@torch.no_grad()
def readonly_forward(model, x):
    """Same math as SDM.forward -> SDMBase.forward -> Top_K.forward, with no side effects.

    Returns (sims, post_acts, logits). sims are cosine similarities between the
    L2-normalized input and the L2-normalized neuron addresses.
    """
    p = model.params
    m = model.sdm_module
    assert "GABA_SWITCH" in p.k_approach, "readonly_forward only implements the GABA-switch k_approach"
    x = x.flatten(start_dim=1)
    if p.all_positive_weights:
        x = F.relu(x)
    if p.norm_addresses:
        x = x / torch.norm(x, dim=1, keepdim=True)
    sims = m.fc1(x)
    a = F.relu(sims)
    curr_k = m.top_k.get_curr_k()
    vals, _ = torch.topk(a, min(curr_k, m.top_k.k_max), dim=1, sorted=False)
    inhib = vals.min(dim=1, keepdim=True)[0]
    post = F.relu(a - gaba_response(m.top_k).type_as(a) * inhib)
    logits = m.purkinje_layer(post)
    return sims, post, logits


def isin(a, vals):
    vals = torch.as_tensor(vals, device=a.device)
    return (a.unsqueeze(-1) == vals).any(-1)


def jaccard_rows(a_sets, b_sets, n):
    """Mean Jaccard between paired rows of index arrays a_sets[i], b_sets[i] ([P, k] each)."""
    P = a_sets.shape[0]
    A = torch.zeros(P, n, dtype=torch.bool, device=a_sets.device)
    B = torch.zeros(P, n, dtype=torch.bool, device=b_sets.device)
    A.scatter_(1, a_sets, True)
    B.scatter_(1, b_sets, True)
    inter = (A & B).sum(1).float()
    union = (A | B).sum(1).float()
    return inter / union.clamp(min=1)


class SDMPlasticityLogger(pl.Callback):
    def __init__(self, run_dir, params, config_extra, seed, split_dir, all_test_path,
                 probe_per_class=100, learning_speed_epochs=(1, 10, 100),
                 n_spotcheck=20, wandb_run=None, pretrained=False,
                 eval_every=None, no_step_log=False):
        super().__init__()
        self.run_dir = run_dir
        self.eval_every = eval_every
        self.no_step_log = no_step_log
        os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
        self.p = params
        self.seed = seed
        self.k = params.k_min
        self.N = params.nneurons[0]
        self.T = params.num_data_splits
        self.E = params.epochs_per_dataset
        self.learning_speed_epochs = set(learning_speed_epochs)
        self.n_spotcheck = n_spotcheck
        self.wandb_run = wandb_run
        self.rng = np.random.default_rng(seed + 1_000_003)  # logging-only RNG

        # ---- data used only for evaluation/logging ----
        self.split_dir = split_dir
        self.test_x, self.test_y, self.task_classes = [], [], []
        for t in range(self.T):
            d, l = torch.load(os.path.join(split_dir, f"split_test_{t}.pt"))
            self.test_x.append(d.float().to(params.device))
            self.test_y.append(l.long().to(params.device))
            tr_l = torch.load(os.path.join(split_dir, f"split_train_{t}.pt"))[1]
            self.task_classes.append(sorted(tr_l.unique().tolist()))
        self.class_to_task = {c: t for t, cs in enumerate(self.task_classes) for c in cs}
        self.nclasses = params.nclasses

        # ---- probe set: 100 held-out test examples per class, deterministic from seed ----
        self.all_test_x, self.all_test_y = torch.load(all_test_path)
        self.all_test_x = self.all_test_x.float()
        prng = np.random.default_rng(seed)
        idx = []
        ally = self.all_test_y.numpy()
        for c in range(self.nclasses):
            cand = np.nonzero(ally == c)[0]
            idx.extend(sorted(prng.choice(cand, probe_per_class, replace=False).tolist()))
        self.probe_idx = np.array(idx, dtype=np.int64)
        self.probe_hash = hashlib.sha256(self.probe_idx.tobytes()).hexdigest()
        # all_test_x/all_test_y stay on CPU (ally.numpy() above needs that); only the probe subset
        # actually fed through the model needs to live on the model's device.
        self.probe_x = self.all_test_x[self.probe_idx].to(params.device)
        self.probe_y = self.all_test_y[self.probe_idx].to(params.device)
        with open(os.path.join(run_dir, "probe_indices.json"), "w") as f:
            json.dump({"source": all_test_path, "per_class": probe_per_class,
                       "indices": self.probe_idx.tolist(), "sha256": self.probe_hash}, f)

        # ---- run metadata ----
        files_used = [all_test_path] + [os.path.join(split_dir, f"split_{s}_{t}.pt")
                                        for s in ("train", "test") for t in range(self.T)]
        cfg = dict(config_extra)
        cfg.update(dict(
            seed=seed,
            hyperparameters=dict(
                N=self.N, k=self.k, lr=params.lr, optimizer=params.opt,
                momentum=params.sgdm_momentum if params.opt == "SGDM" else 0.0,
                weight_decay=params.adamw_l2_loss_weight if params.opt == "AdamW" else 0.0,
                gradient_clip=params.gradient_clip,
                epochs_per_task=self.E, epochs_total=params.epochs_to_train_for,
                batch_size=params.batch_size,
                k_approach=params.k_approach,
                num_binary_activations_for_gaba_switch=params.num_binary_activations_for_gaba_switch,
                k_max=params.k_max, k_transition_epochs=params.k_transition_epochs,
                all_positive_weights=params.all_positive_weights, norm_addresses=params.norm_addresses,
                use_bias=params.use_bias, use_output_layer_bias=params.use_output_layer_bias,
                cl_baseline=params.cl_baseline,
            ),
            selection_variant=dict(name="deterministic_topk_gaba_subtract", params={}),
            all_params={k: str(v) for k, v in vars(params).items()},
            embedding_sha256={pth: sha256_file(pth) for pth in files_used},
            class_order=[c for cs in self.task_classes for c in cs],
            task_split=self.task_classes,
            device=str(params.device),
            start_time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            win_definition="post-activation > 0; usage stats count wins from the GABA-switch milestone on",
        ))
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

        self.metrics_f = open(os.path.join(run_dir, "metrics.jsonl"), "w", buffering=1 << 20)
        self.drift_f = open(os.path.join(run_dir, "weight_drift.csv"), "w", newline="")
        self.drift_w = csv.writer(self.drift_f)
        self.drift_w.writerow(["task", "layer", "index", "l2_change", "cosine", "row_norm", "is_old"])

        # ---- state ----
        # Subclasses with a non-fixed-width assembly (e.g. NGA's adaptive breadth) can legitimately
        # violate the "<=k fully-switched-neuron" sanity check below -- it assumes a fixed-width
        # top-k/GABA-switch assembly, where total active count is already capped at k, so trivially
        # at most k of those can be committed. See sdm_logging/nga_callback.py.
        self._assert_switched_le_k = True
        self.acc_matrix = np.full((self.T, self.T), np.nan)
        self.wins = np.zeros((self.T, self.N), dtype=np.int64)      # post-milestone
        self.wins_all = np.zeros((self.T, self.N), dtype=np.int64)  # including pre-switch
        self.switch_done = False
        self.pretrained = pretrained  # if True: GABA switch already done in pretraining; count wins from step 0
        self.switch_epoch = None
        self.probe_sets_at_task_end = {}
        self.prev_fc1 = None
        self.prev_out = None
        self.global_step = 0
        self.log_time = 0.0
        self.t_start = None
        self._cap = {}
        self._hooks = []
        self.n_steps_logged = 0

    # ------------------------------------------------------------------ utils
    def _emit(self, rec):
        self.metrics_f.write(json.dumps(rec) + "\n")
        if self.wandb_run is not None:
            self.wandb_run.log({k: v for k, v in rec.items() if isinstance(v, (int, float))})

    def _seen_mask(self, t):
        m = torch.full((self.nclasses,), float("-inf"), device=self.p.device)
        for tt in range(t + 1):
            # list-index + scalar-assign (m[idx] = 0.0) works on CPU but hits an internal assert
            # in torch 1.9's CUDA indexing kernel; index_fill_ is the dedicated op for this and
            # avoids the broadcast-during-fancy-assignment edge case entirely.
            idx = torch.as_tensor(self.task_classes[tt], dtype=torch.long, device=m.device)
            m.index_fill_(0, idx, 0.0)
        return m

    def _predict_seen(self, model, x, t):
        _, post, logits = readonly_forward(model, x)
        return (logits + self._seen_mask(t)).argmax(1), post

    # ------------------------------------------------------------------ hooks
    def on_fit_start(self, trainer, model):
        m = model.sdm_module

        def cap(name):
            def hook(mod, inp, out):
                if mod.training:
                    self._cap[name] = out.detach()
            return hook
        def pre_topk(mod, inp):
            if mod.training:  # GABA coefficients as seen by this forward (counters update inside it)
                self._cap["gaba"] = gaba_response(mod)[0].clone()
        self._hooks = [m.top_k.register_forward_pre_hook(pre_topk),
                       m.fc1.register_forward_hook(cap("sims")),
                       m.top_k.register_forward_hook(cap("post")),
                       m.purkinje_layer.register_forward_hook(cap("logits"))]
        self.t_start = time.perf_counter()
        # weights at init (after the repo's on_fit_start positivity/L2 enforcement, which
        # runs before callbacks? -> enforce happens in model.on_fit_start; snapshot lazily at first epoch)

    def on_train_epoch_start(self, trainer, model):
        t0 = time.perf_counter()
        with torch.no_grad():
            if self.prev_fc1 is None:
                if self.pretrained:
                    # first epoch start: BaseModel.on_train_start has reloaded the GABA counters by now
                    self.switch_done = True
                    self.switch_epoch = -1
                    self._save_ckpt(trainer, model, "pretrain")
                    gr = gaba_response(model.sdm_module.top_k)[0]
                    self._emit(dict(type="milestone", name="pretrain", epoch=-1,
                                    frac_gaba_switched=float((gr >= 1).float().mean()),
                                    reason="loaded ImageNet32-pretrained SDMLP; output head reset to 10 classes"))
                self.prev_fc1 = model.sdm_module.fc1.weight.detach().clone()
                self.prev_out = model.sdm_module.purkinje_layer.weight.detach().clone()
            self.epoch_start_fc1 = model.sdm_module.fc1.weight.detach().clone()
        self.ep_wins = torch.zeros(1, self.N, device=self.p.device)
        self.ep_stats = []
        self.log_time += time.perf_counter() - t0

    STEP_FIELDS = ["train_loss", "n_grad_neurons", "max_sim_mean", "topk_gap_mean", "n_active_mean",
                   "batch_unique_winners", "_bad_grad_mass", "_max_switched_active", "_max_active", "_correct", "_n"]

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx, *args):
        # Per-step stats are kept as tensors and converted once per epoch: torch-1.9 CPU
        # reductions on [128, 1000] are ~80us each, so row/column sums are done with matmuls.
        t0 = time.perf_counter()
        with torch.no_grad():
            x, y = batch
            sims, post, logits = self._cap["sims"], self._cap["post"], self._cap["logits"]
            B = post.shape[0]
            if not hasattr(self, "_oN"):
                self._oN = torch.ones(self.N, 1, device=self.p.device)
                self._oD = torch.ones(model.sdm_module.fc1.weight.shape[1], 1, device=self.p.device)
            A = torch.sign(post)                       # 1 where neuron active (post >= 0)
            n_active = (A @ self._oN)[:, 0]            # [B]
            col = torch.ones(1, B, device=self.p.device) @ A   # [1, N] wins in this batch
            self.ep_wins += col
            nonwin = (col == 0).type_as(col)
            gabs = model.sdm_module.fc1.weight.grad.abs() @ self._oD   # [N, 1]
            n_grad = (gabs > 0).type_as(gabs).sum()
            bad = nonwin @ gabs                        # >0 iff a non-winning neuron got gradient
            sw = (self._cap["gaba"] >= 1.0).type_as(A)[:, None]
            n_sw_active = (A @ sw)[:, 0]
            top = torch.topk(sims, self.k + 1, dim=1).values   # sorted desc
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            self.ep_stats.append(torch.stack([
                loss.detach().float(), n_grad, top[:, 0].mean(), (top[:, self.k - 1] - top[:, self.k]).mean(),
                n_active.mean(), self.N - nonwin.sum(), bad[0, 0], n_sw_active.max(), n_active.max(),
                (logits.argmax(1) == y).sum().float(), torch.tensor(float(B), device=self.p.device)]))
        self.log_time += time.perf_counter() - t0

    def on_train_epoch_end(self, trainer, model, *args):
        t0 = time.perf_counter()
        with torch.no_grad():
            ep = trainer.current_epoch
            t = trainer.datamodule.curr_index
            ep_in_task = ep - t * self.E + 1
            S = torch.stack(self.ep_stats)
            self.ep_stats = []
            # Sanity 1 (all phases): only neurons active for some input in the batch get gradient.
            bad_steps = int((S[:, 6] > 0).sum())
            assert bad_steps == 0, f"{bad_steps} steps in epoch {ep} gave gradient to non-winning neurons"
            # Sanity 1 (top-k phase): per input, at most k fully-switched neurons are active.
            # Only meaningful for a fixed-width assembly; see self._assert_switched_le_k above.
            if self._assert_switched_le_k:
                assert float(S[:, 7].max()) <= self.k, \
                    f"epoch {ep}: an input had {float(S[:, 7].max())} > k={self.k} active fully-switched neurons"
            for row in S.tolist():
                r = dict(type="step", step=self.global_step, epoch=ep, task=t, k_current=self.k)
                for name, v in zip(self.STEP_FIELDS, row):
                    if not name.startswith("_"):
                        r[name] = int(v) if name in ("n_grad_neurons", "batch_unique_winners") else v
                if not self.no_step_log:
                    self._emit(r)
                self.global_step += 1
            self.n_steps_logged += len(S)
            self.ep_correct = float(S[:, 9].sum())
            self.ep_n = float(S[:, 10].sum())
            self.ep_active_sum = float((S[:, 4] * S[:, 10]).sum())
            self.ep_active_max = int(S[:, 8].max())
            self.ep_wins = self.ep_wins[0].round().long()

            w = self.ep_wins.cpu().numpy()
            self.wins_all[t] += w
            if self.switch_done:
                self.wins[t] += w

            gr = gaba_response(model.sdm_module.top_k)[0]
            rec = dict(type="epoch", epoch=ep, task=t, epoch_in_task=ep_in_task,
                       train_acc_current_task=self.ep_correct / max(self.ep_n, 1),
                       dead_current_task=int((w == 0).sum()),
                       n_active_mean=self.ep_active_sum / max(self.ep_n, 1),
                       n_active_max=self.ep_active_max,
                       frac_gaba_switched=float((gr >= 1).float().mean()),
                       gaba_response_mean=float(gr.mean()),
                       switch_done=self.switch_done)

            # Sanity 3: SGD, no weight decay -> neurons with zero wins this epoch are unchanged.
            if self.p.opt == "SGD":
                zero = np.nonzero(w == 0)[0]
                if len(zero):
                    pick = self.rng.choice(zero, min(self.n_spotcheck, len(zero)), replace=False)
                    W = model.sdm_module.fc1.weight
                    diff = (W[pick] - self.epoch_start_fc1[pick]).abs().max().item()
                    assert diff < 1e-5, f"dead neuron weights changed by {diff} in epoch {ep}"
                    rec["spotcheck_dead_max_abs_change"] = diff
                    rec["spotcheck_n"] = int(len(pick))

            # GABA-switch milestone: first epoch in which no training input had > k active neurons.
            if not self.switch_done and self.ep_active_max <= self.k:
                self._mark_switch(trainer, model, ep, reason="max active per input <= k for a full epoch")
            self._emit(rec)

            if ep_in_task in self.learning_speed_epochs:
                pred, _ = self._predict_seen(model, self.test_x[t], t)
                acc = float((pred == self.test_y[t]).float().mean())
                self._emit(dict(type="learning_speed", task=t, epoch=ep, epoch_in_task=ep_in_task,
                                test_acc_current_task=acc))
            elif self.eval_every and ep_in_task % self.eval_every == 0:
                pred, _ = self._predict_seen(model, self.test_x[t], t)
                acc = float((pred == self.test_y[t]).float().mean())
                self._emit(dict(type="periodic_eval", task=t, epoch=ep, epoch_in_task=ep_in_task,
                                test_acc_current_task=acc))

            if ep_in_task == self.E:
                if t == 0 and not self.switch_done:
                    self._mark_switch(trainer, model, ep, reason="fallback: end of task 0")
                    self.wins[0] += 0  # no post-switch epochs counted in task 0
                self._task_end(trainer, model, t, ep)
        self.log_time += time.perf_counter() - t0

    def _mark_switch(self, trainer, model, ep, reason):
        self.switch_done = True
        self.switch_epoch = ep
        self._save_ckpt(trainer, model, "gaba_switch")
        self._emit(dict(type="milestone", name="gaba_switch", epoch=ep, reason=reason))

    def _save_ckpt(self, trainer, model, name):
        torch.save(dict(
            state_dict=model.state_dict(),
            optimizer=trainer.optimizers[0].state_dict(),
            wins_post_switch=self.wins.copy(),
            wins_all=self.wins_all.copy(),
            gaba_neuron_activation_counters=model.sdm_module.top_k.neuron_activation_counters.clone(),
            epoch=trainer.current_epoch,
        ), os.path.join(self.run_dir, "checkpoints", f"{name}.pt"))

    # --------------------------------------------------------------- task end
    def _task_end(self, trainer, model, t, ep):
        rd = self.run_dir
        rec = dict(type="task_end", task=t, epoch=ep)

        # Accuracy (predictions over all classes seen so far)
        all_pred, all_y = [], []
        for j in range(t + 1):
            pred, _ = self._predict_seen(model, self.test_x[j], t)
            self.acc_matrix[t, j] = float((pred == self.test_y[j]).float().mean())
            all_pred.append(pred)
            all_y.append(self.test_y[j])
        all_pred = torch.cat(all_pred)
        all_y = torch.cat(all_y)
        rec["acc_row"] = [float(a) for a in self.acc_matrix[t, :t + 1]]
        rec["overall_acc_seen"] = float((all_pred == all_y).float().mean())
        rec["recent_bias"] = float(isin(all_pred, self.task_classes[t]).float().mean())
        rec["per_class_acc"] = {int(c): float((all_pred[all_y == c] == c).float().mean())
                                for c in sorted(all_y.unique().tolist())}
        # Repo-native metric: argmax over all 10 outputs on full test set of seen tasks
        _, _, lg = readonly_forward(model, torch.cat(self.test_x[:t + 1]))
        rec["acc_all_outputs"] = float((lg.argmax(1) == all_y).float().mean())
        np.save(os.path.join(rd, "acc_matrix.npy"), self.acc_matrix)

        # Neuron usage (post-switch wins)
        np.save(os.path.join(rd, "wins.npy"), self.wins)
        np.save(os.path.join(rd, "wins_all.npy"), self.wins_all)
        cum = self.wins[:t + 1].sum(0)
        before = self.wins[:t].sum(0) if t > 0 else np.zeros(self.N, dtype=np.int64)
        rec["frac_ever_used"] = float((cum > 0).mean())
        pdist = cum / max(cum.sum(), 1)
        nz = pdist[pdist > 0]
        rec["usage_eff_num"] = float(math.exp(-(nz * np.log(nz)).sum())) if len(nz) else 0.0
        rec["recruited_t"] = int(((before == 0) & (self.wins[t] > 0)).sum())
        rec["dead_ever"] = int((cum == 0).sum())
        rec["n_old"] = int((before > 0).sum())

        # Assemblies on the probe set (top-k indices of similarities)
        sims, post, _ = readonly_forward(model, self.probe_x)
        topk_idx = torch.topk(sims, self.k, dim=1).indices
        np.save(os.path.join(rd, f"probe_topk_task{t}.npy"), topk_idx.cpu().numpy())
        assert hashlib.sha256(self.probe_idx.tobytes()).hexdigest() == self.probe_hash, "probe set changed"
        rec["probe_hash"] = self.probe_hash
        self.probe_sets_at_task_end[t] = topk_idx
        drift = {}
        for j in range(t):
            mask = isin(self.probe_y, self.task_classes[j])
            drift[j] = float(jaccard_rows(topk_idx[mask], self.probe_sets_at_task_end[j][mask], self.N).mean())
        rec["assembly_drift"] = drift
        seen = [c for tt in range(t + 1) for c in self.task_classes[tt]]
        act = (post > 0)
        assemblies = {}
        for c in seen:
            freq = act[self.probe_y == c].sum(0).float()
            assemblies[c] = set(torch.topk(freq, 2 * self.k).indices.tolist())
        M = np.full((self.nclasses, self.nclasses), np.nan)
        for a in seen:
            for b in seen:
                M[a, b] = len(assemblies[a] & assemblies[b]) / len(assemblies[a] | assemblies[b])
        np.save(os.path.join(rd, f"class_overlap_task{t}.npy"), M)
        within, between = [], []
        for a in seen:
            for b in seen:
                if a == b:
                    continue
                (within if self.class_to_task[a] == self.class_to_task[b] else between).append(M[a, b])
        rec["overlap_within_task"] = float(np.mean(within)) if within else None
        rec["overlap_between_task"] = float(np.mean(between)) if between else None

        # Weight drift vs end of previous task (task 0: vs initialization)
        W = model.sdm_module.fc1.weight.detach()
        O = model.sdm_module.purkinje_layer.weight.detach()
        d = (W - self.prev_fc1).norm(dim=1)
        cos = F.cosine_similarity(W, self.prev_fc1, dim=1)
        old = torch.from_numpy(before > 0).to(W.device)
        for i in range(self.N):
            self.drift_w.writerow([t, "fc1", i, f"{d[i]:.6g}", f"{cos[i]:.6g}", f"{W[i].norm():.6g}", int(old[i])])
        do = (O - self.prev_out).norm(dim=1)
        for c in range(O.shape[0]):
            self.drift_w.writerow([t, "output", c, f"{do[c]:.6g}",
                                   f"{F.cosine_similarity(O[c:c+1], self.prev_out[c:c+1])[0]:.6g}",
                                   f"{O[c].norm():.6g}", ""])
        self.drift_f.flush()
        rec["drift_mean_old"] = float(d[old].mean()) if old.any() else None
        rec["drift_mean_fresh"] = float(d[~old].mean()) if (~old).any() else None
        n1 = max(1, int(round(0.01 * self.N)))
        rec["drift_top1pct_share"] = float(torch.topk(d, n1).values.sum() / d.sum().clamp(min=1e-12))
        rec["output_row_change"] = {int(c): float(do[c]) for c in range(O.shape[0])}
        rec["output_row_norm"] = {int(c): float(O[c].norm()) for c in range(O.shape[0])}
        self.prev_fc1 = W.clone()
        self.prev_out = O.clone()

        self._save_ckpt(trainer, model, f"task_{t}")
        self._emit(rec)
        self.metrics_f.flush()
        print(f"[task_end {t}] acc_row={rec['acc_row']} overall_seen={rec['overall_acc_seen']:.4f} "
              f"acc_all_outputs={rec['acc_all_outputs']:.4f} frac_ever_used={rec['frac_ever_used']:.3f} "
              f"recruited={rec['recruited_t']} dead_ever={rec['dead_ever']}", flush=True)

    def on_fit_end(self, trainer, model):
        for h in self._hooks:
            h.remove()
        wall = time.perf_counter() - self.t_start
        summary = dict(type="run_end", wall_s=wall, logging_s=self.log_time,
                       logging_frac=self.log_time / wall, n_steps=self.n_steps_logged,
                       gaba_switch_epoch=self.switch_epoch,
                       end_time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        self._emit(summary)
        self.metrics_f.close()
        self.drift_f.close()
        print("[run_end]", json.dumps(summary), flush=True)
