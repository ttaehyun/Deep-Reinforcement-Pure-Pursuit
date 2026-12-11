"""Zero-PyTorch ultra-fast NumPy inference engine for exported SB3 policies.

Supports exporting deterministic MLP actors from:
  - TQC (sb3-contrib)
  - CrossQ (sb3-contrib, including BatchRenorm1d folding)
  - SAC (stable-baselines3)
  - TD3 (stable-baselines3)
along with VecNormalize running statistics into a single portable `.npz` file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from drpp.obs_builder import map_action_to_lfd


def _extract_norm_affine(mod: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract eval-mode affine transform y = s * x + t from BatchNorm1d or CrossQ BatchRenorm1d."""
    if hasattr(mod, "ra_mean") and hasattr(mod, "ra_var"):
        # sb3_contrib CrossQ BatchRenorm1d
        mean = mod.ra_mean.detach().cpu().numpy().astype(np.float32)
        var = mod.ra_var.detach().cpu().numpy().astype(np.float32)
        eps = float(getattr(mod, "eps", 1e-5))
        inv_std = 1.0 / np.sqrt(var + eps)
        if getattr(mod, "affine", True) and getattr(mod, "scale", None) is not None:
            gamma = mod.scale.detach().cpu().numpy().astype(np.float32)
            beta = mod.bias.detach().cpu().numpy().astype(np.float32)
        else:
            gamma = np.ones_like(mean)
            beta = np.zeros_like(mean)
        s = gamma * inv_std
        t = beta - s * mean
        return s.astype(np.float32), t.astype(np.float32)

    if hasattr(mod, "running_mean") and hasattr(mod, "running_var"):
        # Standard torch.nn.BatchNorm1d
        mean = mod.running_mean.detach().cpu().numpy().astype(np.float32)
        var = mod.running_var.detach().cpu().numpy().astype(np.float32)
        eps = float(getattr(mod, "eps", 1e-5))
        inv_std = 1.0 / np.sqrt(var + eps)
        gamma = (
            mod.weight.detach().cpu().numpy().astype(np.float32)
            if getattr(mod, "weight", None) is not None
            else np.ones_like(mean)
        )
        beta = (
            mod.bias.detach().cpu().numpy().astype(np.float32)
            if getattr(mod, "bias", None) is not None
            else np.zeros_like(mean)
        )
        s = gamma * inv_std
        t = beta - s * mean
        return s.astype(np.float32), t.astype(np.float32)

    return None


def _extract_sequential_layers(
    modules: List[Any],
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str]]:
    """Extract (weights, biases, activations) from a list of PyTorch nn.Modules.

    Folds BatchNorm1d / CrossQ BatchRenorm1d layers into the adjacent Linear layer
    so inference stays purely Linear + Activation with zero extra overhead.
    """
    import torch.nn as nn

    weights: List[np.ndarray] = []
    biases: List[np.ndarray] = []
    activations: List[str] = []
    pending_pre_affine: Optional[Tuple[np.ndarray, np.ndarray]] = None

    for mod in modules:
        if isinstance(mod, nn.Linear):
            w = mod.weight.detach().cpu().numpy().astype(np.float32)
            b = (
                mod.bias.detach().cpu().numpy().astype(np.float32)
                if mod.bias is not None
                else np.zeros(w.shape[0], dtype=np.float32)
            )
            if pending_pre_affine is not None:
                s, t = pending_pre_affine
                # W (s * x + t) + b = (W * s[None, :]) x + (b + W @ t)
                b = (b + w @ t).astype(np.float32)
                w = (w * s[None, :]).astype(np.float32)
                pending_pre_affine = None
            weights.append(w)
            biases.append(b)
            activations.append("identity")
        elif isinstance(mod, nn.ReLU):
            if activations:
                activations[-1] = "relu"
        elif isinstance(mod, nn.Tanh):
            if activations:
                activations[-1] = "tanh"
        elif isinstance(mod, nn.ELU):
            if activations:
                activations[-1] = "elu"
        elif isinstance(mod, nn.Flatten):
            continue
        else:
            norm_aff = _extract_norm_affine(mod)
            if norm_aff is not None:
                s, t = norm_aff
                # If immediately after a Linear with no activation yet, fold into preceding Linear;
                # otherwise hold to fold into the following Linear layer (e.g. CrossQ pre-Linear BatchRenorm).
                if weights and activations[-1] == "identity":
                    weights[-1] = (weights[-1] * s[:, None]).astype(np.float32)
                    biases[-1] = (biases[-1] * s + t).astype(np.float32)
                else:
                    if pending_pre_affine is None:
                        pending_pre_affine = (s, t)
                    else:
                        ps, pt = pending_pre_affine
                        pending_pre_affine = ((s * ps).astype(np.float32), (s * pt + t).astype(np.float32))

    if pending_pre_affine is not None:
        # Rare trailing norm with no following Linear: emit diagonal Linear layer
        s, t = pending_pre_affine
        weights.append(np.diag(s).astype(np.float32))
        biases.append(t.astype(np.float32))
        activations.append("identity")

    return weights, biases, activations


def export_sb3_to_npz(
    model: Any,
    out_path: Union[str, Path],
    vec_normalize: Optional[Any] = None,
    lfd_min: float = 1.0,
    lfd_max: float = 5.0,
    path_length_ratio: float = 0.98,
    max_rate: float = 4.0,
) -> Path:
    """Export an SB3 TQC / CrossQ / SAC / TD3 deterministic actor + VecNormalize to `.npz`."""
    import torch.nn as nn

    actor = model.policy.actor
    actor.eval()

    modules: List[Any] = []
    squash_output = False

    if hasattr(actor, "latent_pi") and hasattr(actor, "mu"):
        # SAC / TQC / CrossQ architecture: latent_pi -> mu -> tanh
        if isinstance(actor.latent_pi, nn.Sequential):
            modules.extend(list(actor.latent_pi.children()))
        else:
            modules.append(actor.latent_pi)
        if isinstance(actor.mu, nn.Sequential):
            modules.extend(list(actor.mu.children()))
        else:
            modules.append(actor.mu)
        squash_output = True
    elif hasattr(actor, "mu") and isinstance(actor.mu, nn.Sequential):
        # TD3 architecture: actor.mu is Sequential(..., Linear, Tanh)
        modules.extend(list(actor.mu.children()))
        squash_output = False
    else:
        raise ValueError(f"Unsupported SB3 actor architecture: {type(actor)}")

    weights, biases, activations = _extract_sequential_layers(modules)
    if not weights:
        raise RuntimeError("Failed to extract any Linear layers from SB3 actor.")

    if squash_output:
        activations[-1] = "tanh"

    obs_dim = int(weights[0].shape[1])
    if vec_normalize is not None and getattr(vec_normalize, "obs_rms", None) is not None:
        obs_mean = np.asarray(vec_normalize.obs_rms.mean, dtype=np.float32)
        obs_var = np.asarray(vec_normalize.obs_rms.var, dtype=np.float32)
        clip_obs = float(getattr(vec_normalize, "clip_obs", 10.0))
        norm_eps = float(getattr(vec_normalize, "epsilon", 1e-8))
        use_norm = True
    else:
        obs_mean = np.zeros(obs_dim, dtype=np.float32)
        obs_var = np.ones(obs_dim, dtype=np.float32)
        clip_obs = 10.0
        norm_eps = 1e-8
        use_norm = False

    payload: Dict[str, Any] = {
        "num_layers": np.array(len(weights), dtype=np.int32),
        "activations": np.array(activations),
        "use_norm": np.array(use_norm, dtype=np.bool_),
        "obs_mean": obs_mean,
        "obs_var": obs_var,
        "clip_obs": np.array(clip_obs, dtype=np.float32),
        "norm_eps": np.array(norm_eps, dtype=np.float32),
        "lfd_min": np.array(lfd_min, dtype=np.float32),
        "lfd_max": np.array(lfd_max, dtype=np.float32),
        "path_length_ratio": np.array(path_length_ratio, dtype=np.float32),
        "max_rate": np.array(max_rate, dtype=np.float32),
    }
    for i, (w, b) in enumerate(zip(weights, biases)):
        payload[f"W_{i}"] = w
        payload[f"b_{i}"] = b

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **payload)
    return out


class FastNumpyPolicy:
    """Pure-NumPy deterministic MLP policy (< 0.05 ms per inference, no PyTorch required)."""

    def __init__(
        self,
        weights: List[np.ndarray],
        biases: List[np.ndarray],
        activations: List[str],
        use_norm: bool = False,
        obs_mean: Optional[np.ndarray] = None,
        obs_var: Optional[np.ndarray] = None,
        clip_obs: float = 10.0,
        norm_eps: float = 1e-8,
        lfd_min: float = 1.0,
        lfd_max: float = 5.0,
        path_length_ratio: float = 0.98,
        max_rate: float = 4.0,
    ):
        self.weights_T = [np.ascontiguousarray(w.T, dtype=np.float32) for w in weights]
        self.biases = [np.ascontiguousarray(b, dtype=np.float32) for b in biases]
        self.activations = list(activations)
        self.obs_dim = int(weights[0].shape[1])

        self.use_norm = bool(use_norm)
        self.obs_mean = (
            np.asarray(obs_mean, dtype=np.float32)
            if obs_mean is not None
            else np.zeros(self.obs_dim, dtype=np.float32)
        )
        obs_var_arr = (
            np.asarray(obs_var, dtype=np.float32)
            if obs_var is not None
            else np.ones(self.obs_dim, dtype=np.float32)
        )
        # Precompute reciprocal std once so predict() avoids sqrt/div every step
        self.obs_inv_std = (1.0 / np.sqrt(obs_var_arr + float(norm_eps))).astype(np.float32)
        self.clip_obs = float(clip_obs)

        self.lfd_min = float(lfd_min)
        self.lfd_max = float(lfd_max)
        self.path_length_ratio = float(path_length_ratio)
        self.max_rate = float(max_rate)

    @classmethod
    def load(cls, npz_path: Union[str, Path]) -> "FastNumpyPolicy":
        data = np.load(npz_path, allow_pickle=False)
        n_layers = int(data["num_layers"])
        weights = [data[f"W_{i}"] for i in range(n_layers)]
        biases = [data[f"b_{i}"] for i in range(n_layers)]
        activations = [str(a) for a in data["activations"]]
        return cls(
            weights=weights,
            biases=biases,
            activations=activations,
            use_norm=bool(data["use_norm"]),
            obs_mean=data["obs_mean"],
            obs_var=data["obs_var"],
            clip_obs=float(data["clip_obs"]),
            norm_eps=float(data["norm_eps"]),
            lfd_min=float(data["lfd_min"]),
            lfd_max=float(data["lfd_max"]),
            path_length_ratio=float(data["path_length_ratio"]),
            max_rate=float(data["max_rate"]),
        )

    def predict_action(self, obs: np.ndarray) -> np.ndarray:
        """Compute deterministic normalized action in [-1, 1]."""
        x = np.asarray(obs, dtype=np.float32)
        if self.use_norm:
            x = np.clip((x - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)

        for w_t, b, act in zip(self.weights_T, self.biases, self.activations):
            x = x @ w_t + b
            if act == "relu":
                np.maximum(x, 0.0, out=x)
            elif act == "tanh":
                np.tanh(x, out=x)
            elif act == "elu":
                x = np.where(x > 0.0, x, np.expm1(x))
        return x

    def predict_lfd(
        self,
        obs: np.ndarray,
        local_path_length: float,
        prev_lfd: Optional[float] = None,
        dt: float = 0.05,
    ) -> float:
        """Predict safe physical Lookahead Distance [m] directly from observation."""
        action = self.predict_action(obs)
        return map_action_to_lfd(
            action_norm=float(action[0]),
            local_path_length=local_path_length,
            lfd_min=self.lfd_min,
            lfd_max=self.lfd_max,
            path_length_ratio=self.path_length_ratio,
            prev_lfd=prev_lfd,
            dt=dt,
            max_rate=self.max_rate,
        )
