"""Training utilization and read-only evaluation for the AUX study."""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .model import WIDTH


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_torch(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


def atomic_arrays(path, **arrays):
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def utilization_stats(counts, examples, k):
    rates = counts / max(1, examples)
    active = float(rates.mean())
    mean = float(counts.mean())
    positive = counts > 0
    return dict(
        examples=examples, population_active_fraction=active, population_inactive_fraction=1-active,
        inactive_neuron_ratio=float((~positive).mean()),
        near_dead_ratio=float((positive & (rates < 0.01 * k / WIDTH)).mean()),
        below_uniform_cutoff_ratio=float((rates < 0.01 * k / WIDTH).mean()),
        near_dead_observed_ratio=float((positive & (rates < 0.01 * active)).mean()),
        below_observed_cutoff_ratio=float((rates < 0.01 * active).mean()),
        min_count=int(counts.min()), max_count=int(counts.max()), mean_count=mean,
        median_count=float(np.median(counts)), std_count=float(counts.std()),
        count_quantiles=np.quantile(counts, [0.01, 0.1, 0.25, 0.75, 0.9, 0.99]).tolist(),
        count_cv=float(counts.std() / mean) if mean else None,
    )


def overlaps(counts):
    used = counts > 0
    shared = used.astype(int) @ used.astype(int).T
    sizes = used.sum(1)
    union = sizes[:, None] + sizes[None, :] - shared
    jaccard = np.divide(shared, union, out=np.zeros_like(shared, dtype=float), where=union > 0)
    normalized = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    weighted = np.minimum(normalized[:, None, :], normalized[None, :, :]).sum(2)
    return jaccard, weighted


def placement(scores, addresses, centroids, labels, task_for_class, task):
    # Same normalized cosine/nearest-class definition as analysis/e3_diagnostics.py.
    nearest = (addresses @ centroids.T).argmax(dim=1)
    best = scores.max(dim=1).values
    previous = task_for_class[labels] < task
    return nearest, {
        "task_one_address_fraction": float((task_for_class[nearest] == 0).float().mean()),
        "class_address_counts": [(nearest == c).sum().item() for c in range(len(centroids))],
        "class_coverage": [float(best[labels == c].mean()) for c in range(len(centroids))],
        "old_class_coverage": float(best[previous].mean()) if previous.any() else None,
    }


class Evaluation:
    def __init__(self, features, labels, order, k, lightweight=False):
        self.features = features
        self.labels = labels
        self.k = k
        self.order = order
        self.task_for_class = torch.tensor(np.argsort(np.asarray(order).flatten()) // 2, device=labels.device)
        self.task_labels = self.task_for_class[labels]
        self.class_masks = [labels == c for c in range(10)]
        self.task_masks = [self.task_labels == t for t in range(5)]
        if not lightweight:
            self.centroids = F.normalize(torch.stack([features[mask].mean(0) for mask in self.class_masks]))
        self.best = np.full(5, -np.inf)

    @torch.no_grad()
    def measure(self, model, task, detailed=False, update_best=False, overlap_only=False,
                measure_activity=True):
        module = model.sdm_module
        correct, acts, memberships, magnitudes, scores = [], [], [], [], []
        active_count = torch.zeros((), dtype=torch.int32, device=self.labels.device)
        for features in self.features.split(1024):
            raw = module.fc1(features)
            post, members = module.top_k.select(raw)
            correct.append(module.purkinje_layer(post).argmax(dim=1))
            if measure_activity or detailed or overlap_only:
                active = post > 0
                active_count.add_(active.sum(dtype=torch.int32))
                if detailed or overlap_only:
                    acts.append(active)
            if detailed:
                memberships.append(torch.zeros_like(post, dtype=torch.bool).scatter_(1, members, True))
                magnitudes.append(post)
                scores.append(raw)
        correct = torch.cat(correct) == self.labels
        accuracy = np.asarray([float(correct[mask].float().mean()) for mask in self.task_masks])
        if update_best:
            self.best[:task+1] = np.maximum(self.best[:task+1], accuracy[:task+1])
        forgetting = (np.maximum(self.best[:task], accuracy[:task]) - accuracy[:task]).tolist()
        active = int(active_count) / (len(self.labels) * WIDTH)
        summary = dict(validation_accuracy=float(correct.float().mean()), task_accuracy=accuracy.tolist(),
                       seen_task_accuracy=float(accuracy[:task+1].mean()), forgetting=forgetting,
                       mean_forgetting=float(np.mean(forgetting)) if forgetting else None)
        if measure_activity:
            summary.update(inference_population_active_fraction=active,
                           inference_population_inactive_fraction=1-active)
        if overlap_only:
            activities = torch.cat(acts)
            counts = torch.stack([activities[mask].sum(0) for mask in self.task_masks]).cpu().numpy()
            jac, weighted = overlaps(counts)
            return summary, dict(eval_counts=counts, eval_jaccard=jac, eval_weighted_overlap=weighted)
        if not detailed:
            return summary, {}
        acts = torch.cat(acts)
        members = torch.cat(memberships)
        magnitudes = torch.cat(magnitudes)
        counts = torch.stack([acts[mask].sum(0) for mask in self.task_masks]).cpu().numpy()
        selections = torch.stack([members[mask].sum(0) for mask in self.task_masks]).cpu().numpy()
        activity_mass = torch.stack([magnitudes[mask].sum(0) for mask in self.task_masks]).cpu().numpy()
        nearest, locations = placement(torch.cat(scores), module.fc1.weight, self.centroids, self.labels,
                                       self.task_for_class, task)
        summary.update(locations)
        summary["inference_utilization"] = utilization_stats(counts.sum(0), len(self.labels), self.k)
        jac, weighted = overlaps(counts)
        return summary, dict(eval_counts=counts, eval_memberships=selections, eval_activation_mass=activity_mass,
                             nearest_class=nearest.cpu().numpy(), eval_jaccard=jac, eval_weighted_overlap=weighted)
