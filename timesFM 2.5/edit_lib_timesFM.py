"""Shared utilities for TimesFM adversarial robustness, causal tracing, and model-editing experiments.

This module provides model loading, public and differentiable inference paths,
adversarial attacks, causal tracing, ROME, Sequential ROME, MEMIT, dataset
loaders, window enumeration, and evaluation metrics.
"""

import json
import os
import urllib.request
import zipfile
import gzip
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import timesfm
from timesfm.torch.util import update_running_stats, revin


# Core experiment dimensions, data paths, and device configuration.
CTX_LEN    = 1024
HORIZON    = 128
PATCH_SIZE = 32
NUM_LAYERS = 20
MODEL_DIM  = 1280
N_PATCHES  = CTX_LEN // PATCH_SIZE

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# TimesFM model loading and runtime configuration.
def _timesfm_torch_class():
    """Resolve the TimesFM 2.5 PyTorch class across supported package layouts."""
    cls = getattr(timesfm, "TimesFM_2p5_200M_torch", None)
    if cls is not None:
        return cls
    from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch
    return TimesFM_2p5_200M_torch


def load_timesfm(max_context=1024, max_horizon=256, infer_is_positive=True):
    """Load and compile TimesFM 2.5-200M using the public ForecastConfig.

    `infer_is_positive` is dataset dependent. It should be True only when the
    model-input series is known to be nonnegative.

    Returns (tfm_model, torch_model), where `tfm_model.forecast()` is the public
    configured inference path and `torch_model` is used for gradients/hooks.
    """
    torch.set_float32_matmul_precision("high")
    cls = _timesfm_torch_class()
    tfm_model = cls.from_pretrained("google/timesfm-2.5-200m-pytorch")
    tfm_model.compile(
        timesfm.ForecastConfig(
            max_context=max_context,
            max_horizon=max_horizon,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=bool(infer_is_positive),
            fix_quantile_crossing=True,
        )
    )
    return tfm_model, tfm_model.model


# Model structure helpers for resolving modules, layers, and compiled wrappers.
def get_module(model, name):
    """Resolve a dot-separated module path inside model (handles ModuleList indices)."""
    for part in name.split('.'):
        model = model[int(part)] if part.isdigit() else getattr(model, part)
    return model


def layername(layer_idx, kind=None):
    """Map (layer_idx, kind) -> hookable module path inside torch_model.
    kind=None   -> full transformer block output (residual stream)
    kind='mlp'  -> ff1 (MLP sub-layer output)
    kind='attn' -> attention sub-layer output
    """
    if kind is None:
        return f'stacked_xf.{layer_idx}'
    if kind == 'mlp':
        return f'stacked_xf.{layer_idx}.ff1'
    if kind == 'attn':
        return f'stacked_xf.{layer_idx}.attn'
    raise ValueError(f"Unknown kind: {kind}")


def _unwrap_compiled(model):
    """If model is wrapped by torch.compile(), return the original module."""
    return getattr(model, '_orig_mod', model)


# Forecasting helpers for internal, public, and differentiable inference paths.
def prepare_padded_input(context_series, device, patch_size):
    """Pad context to a multiple of patch_size. Returns (1-D input tensor, 1-D mask tensor).
    The mask marks padding positions as True (they are ignored by RevIN normalization).
    """
    t = torch.tensor(np.asarray(context_series, dtype=np.float32), device=device)
    m = torch.zeros_like(t, dtype=torch.bool)
    pad = patch_size - (t.shape[0] % patch_size)
    if pad < patch_size:
        t = torch.cat([torch.zeros(pad, device=device), t])
        m = torch.cat([torch.ones(pad, dtype=torch.bool, device=device), m])
    return t, m


def forward_and_forecast(model, context_series, horizon):
    """Internal median forecast from the differentiable/raw TimesFM decoder.

    This path intentionally bypasses public forecast postprocessing. It is kept
    for attack gradients, causal tracing, and model-edit optimization. Final
    user-facing evaluation should use `configured_forecast()`.
    """
    c, m = prepare_padded_input(context_series, model.device, model.p)
    inp = c.unsqueeze(0)
    msk = m.unsqueeze(0)
    eff_h = min(horizon, model.o)
    with torch.no_grad():
        pf, _, _ = model.decode(eff_h, inp, msk)
    return pf[0, -1, :horizon, model.aridx].detach().cpu().numpy()


def forward_and_quantile_forecast(model, context_series, horizon):
    """Internal raw-decoder point and quantile-slot forecast.

    This is retained for hook/edit internals. It does not apply the complete
    public TimesFM ForecastConfig postprocessing. Use `configured_forecast()`
    for final point and quantile evaluation.
    """
    c, m = prepare_padded_input(context_series, model.device, model.p)
    inp = c.unsqueeze(0)
    msk = m.unsqueeze(0)
    eff_h = min(horizon, model.o)
    with torch.no_grad():
        pf, _, _ = model.decode(eff_h, inp, msk)
    all_q = pf[0, -1, :horizon, :].detach().cpu().numpy()
    point = all_q[:, model.aridx]
    return point, all_q


def differentiable_forward(model, inputs, masks):
    """Differentiable forward pass (RevIN + patchify + transformer) for attack gradients."""
    raw_model = _unwrap_compiled(model)
    batch_size = inputs.shape[0]
    num_input_patches = inputs.shape[1] // raw_model.p

    patched_inputs = inputs.reshape(batch_size, -1, raw_model.p)
    patched_masks  = masks.reshape(batch_size, -1, raw_model.p)

    n = torch.zeros(batch_size, device=inputs.device)
    mu    = torch.zeros(batch_size, device=inputs.device)
    sigma = torch.zeros(batch_size, device=inputs.device)
    patch_mu, patch_sigma = [], []
    for i in range(num_input_patches):
        (n, mu, sigma), _ = update_running_stats(
            n, mu, sigma, patched_inputs[:, i], patched_masks[:, i])
        patch_mu.append(mu)
        patch_sigma.append(sigma)
    context_mu    = torch.stack(patch_mu,    dim=1)
    context_sigma = torch.stack(patch_sigma, dim=1)

    normed_inputs = revin(patched_inputs, context_mu, context_sigma, reverse=False)
    normed_inputs = torch.where(patched_masks, 0.0, normed_inputs)

    (_, _, normed_outputs, _), _ = raw_model(normed_inputs, patched_masks, decode_caches=None)

    renormed_outputs = revin(normed_outputs, context_mu, context_sigma, reverse=True)
    renormed_outputs = renormed_outputs.reshape(batch_size, -1, raw_model.o, raw_model.q)
    return renormed_outputs[:, -1, :, raw_model.aridx]


def configured_forecast(tfm, context_series, horizon):
    """Public TimesFM forecast path with the compiled ForecastConfig applied.

    Returns (point, quantiles) where point has shape [horizon] and quantiles has
    shape [horizon, 10] with [mean, q10, ..., q90].
    """
    arr = np.asarray(context_series, dtype=np.float32)
    point, quantiles = tfm.forecast(horizon=horizon, inputs=[arr])
    return (np.asarray(point[0], dtype=np.float32),
            np.asarray(quantiles[0], dtype=np.float32))


def forecast_high_level(tfm, context_series, horizon):
    """Backward-compatible point-only alias for `configured_forecast()`."""
    point, _ = configured_forecast(tfm, context_series, horizon)
    return point


# Gradient-based selection of the input region used by attacks and model editing.
def select_patch_by_gradient(model, context_series, target, horizon, patch_size):
    """Compute per-patch input-gradient mass for MSE(forecast, true future)."""
    raw_model = _unwrap_compiled(model)
    device = raw_model.device
    p = raw_model.p
    n_patches = len(context_series) // patch_size

    c_clean, m_mask = prepare_padded_input(context_series, device, p)
    pad_len = len(c_clean) - len(context_series)
    msk = m_mask.unsqueeze(0)

    inp = c_clean.unsqueeze(0).clone().detach().requires_grad_(True)
    forecast = differentiable_forward(raw_model, inp, msk)
    target_t = torch.tensor(np.asarray(target, dtype=np.float32), device=device)
    attack_h = min(int(horizon), int(forecast.shape[1]), int(target_t.numel()))
    if attack_h <= 0:
        raise ValueError("target/horizon must contain at least one forecast step")
    loss = F.mse_loss(forecast[0, :attack_h], target_t[:attack_h])
    grad = torch.autograd.grad(loss, inp, retain_graph=False, create_graph=False)[0][0].detach()
    grad_context = grad.cpu().numpy()[pad_len:]

    per_patch_sensitivity = []
    for pi in range(n_patches):
        start = pi * patch_size
        end = min((pi + 1) * patch_size, len(grad_context))
        sens = np.sum(np.abs(grad_context[start:end]))
        per_patch_sensitivity.append(float(sens))

    best_patch_idx = int(np.argmax(per_patch_sensitivity))
    return best_patch_idx, per_patch_sensitivity


def select_quarter_by_gradient(model, context_series, target, horizon=HORIZON,
                               patch_size=PATCH_SIZE, n_quarters=4):
    """Aggregate MSE-gradient sensitivity into quarters."""
    _, per_patch = select_patch_by_gradient(
        model, context_series, target, horizon, patch_size
    )
    n_patches = len(per_patch)
    per_q = n_patches // n_quarters
    scores = [float(sum(per_patch[q * per_q:(q + 1) * per_q])) for q in range(n_quarters)]
    q_star = int(np.argmax(scores))
    patch_positions = list(range(q_star * per_q, (q_star + 1) * per_q))
    quarter_len = len(context_series) // n_quarters
    subject_indices = list(range(q_star * quarter_len, (q_star + 1) * quarter_len))
    return q_star, subject_indices, patch_positions, scores


# Adversarial attack wrappers and the shared projected-gradient implementation.
def pgd_attack_context(model, context_series, subject_indices, target,
                       epsilon=0.1, alpha=0.01, num_steps=50, horizon=128,
                       clip_range=None, random_start=True, num_restarts=1,
                       seed=None):
    """PGD compatibility wrapper using an MSE-vs-truth objective and absolute L_inf budget."""
    return adv_attack_context(
        model, context_series, subject_indices, target,
        epsilon=epsilon, alpha=alpha, num_steps=num_steps, horizon=horizon,
        random_start=random_start, num_restarts=num_restarts, seed=seed,
        clip_range=clip_range,
    )


def fgsm_attack_context(model, context_series, subject_indices, target,
                        epsilon=0.1, horizon=128, clip_range=None):
    """FGSM compatibility wrapper using one full-budget MSE-ascent sign step."""
    return adv_attack_context(
        model, context_series, subject_indices, target,
        epsilon=epsilon, alpha=epsilon, num_steps=1, horizon=horizon,
        random_start=False, num_restarts=1, seed=None, clip_range=clip_range,
    )


def bim_attack_context(model, context_series, subject_indices, target,
                       epsilon=0.1, num_steps=10, horizon=128, clip_range=None):
    """BIM compatibility wrapper using the configured iterative sign-step schedule."""
    return adv_attack_context(
        model, context_series, subject_indices, target,
        epsilon=epsilon, alpha=epsilon / 4.0, num_steps=num_steps,
        horizon=horizon, random_start=False, num_restarts=1, seed=None,
        clip_range=clip_range,
    )


def _forecast_mse_loss(forecast_row, target_t, horizon):
    """MSE between the internal median forecast and the true future target."""
    attack_h = min(int(horizon), int(forecast_row.shape[0]), int(target_t.numel()))
    if attack_h <= 0:
        raise ValueError("target/horizon must contain at least one forecast step")
    return F.mse_loss(forecast_row[:attack_h], target_t[:attack_h])


def adv_attack_context(model, context_series, subject_indices, target,
                       epsilon=0.1, alpha=None, num_steps=10, horizon=128,
                       random_start=False, num_restarts=1, seed=None,
                       clip_range=None):
    """White-box L_inf attack maximizing MSE(f(x_adv), true future).

    The perturbation is restricted to `subject_indices` and projected into the
    literal absolute L_inf ball of radius `epsilon` around the clean model-input
    context. Epsilon is never multiplied or divided by a context standard
    deviation inside this function.
    """
    raw_model = _unwrap_compiled(model)
    device = raw_model.device
    p = raw_model.p
    epsilon = float(epsilon)
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    if alpha is None:
        alpha = epsilon
    alpha = float(alpha)

    c_clean, m_mask = prepare_padded_input(context_series, device, p)
    pad_len = len(c_clean) - len(context_series)
    msk = m_mask.unsqueeze(0)

    subject_mask = np.zeros(len(context_series), dtype=np.float32)
    for idx in subject_indices:
        if 0 <= idx < len(context_series):
            subject_mask[idx] = 1.0
    if not np.any(subject_mask):
        raise ValueError("subject_indices selects no valid context positions")
    padded_mask = np.concatenate([np.zeros(pad_len, dtype=np.float32), subject_mask])
    mask_t = torch.tensor(padded_mask, device=device)

    target_t = torch.tensor(np.asarray(target, dtype=np.float32), device=device)

    def _apply_data_clip(x):
        if clip_range is None:
            return x
        lo, hi = clip_range
        if lo is not None:
            x = torch.clamp_min(x, float(lo))
        if hi is not None:
            x = torch.clamp_max(x, float(hi))
        return x

    def _project(x):
        x = torch.maximum(torch.minimum(x, c_clean + epsilon), c_clean - epsilon)
        return _apply_data_clip(x)

    def _one_restart(restart_seed):
        x_adv_t = c_clean.clone()
        if random_start and epsilon > 0:
            g = None
            if restart_seed is not None:
                g = torch.Generator(device=device).manual_seed(int(restart_seed))
            noise = torch.empty_like(c_clean).uniform_(-epsilon, epsilon, generator=g)
            x_adv_t = _project(x_adv_t + noise * mask_t)

        last_grad = torch.zeros_like(c_clean)
        for _ in range(int(num_steps)):
            inp = x_adv_t.unsqueeze(0).detach().requires_grad_(True)
            forecast = differentiable_forward(raw_model, inp, msk)
            loss = _forecast_mse_loss(forecast[0], target_t, horizon)
            grad_full = torch.autograd.grad(
                loss, inp, retain_graph=False, create_graph=False
            )[0]
            last_grad = grad_full[0].detach()
            x_adv_t = _project(x_adv_t + alpha * last_grad.sign() * mask_t)

        with torch.no_grad():
            f_final = differentiable_forward(raw_model, x_adv_t.unsqueeze(0), msk)
            final_loss = _forecast_mse_loss(f_final[0], target_t, horizon).item()
        return x_adv_t.detach(), last_grad, final_loss

    best_x, best_grad, best_loss = None, None, -float("inf")
    for r in range(max(1, int(num_restarts))):
        rseed = None if seed is None else int(seed) + r
        x_r, g_r, loss_r = _one_restart(rseed)
        if loss_r > best_loss:
            best_x, best_grad, best_loss = x_r, g_r, loss_r

    delta_full = (best_x - c_clean).cpu().numpy()
    delta_context = delta_full[pad_len:]
    grad_context = best_grad.cpu().numpy()[pad_len:]
    x_adv = best_x.cpu().numpy()[pad_len:]
    return x_adv, grad_context, delta_context


def pgd_attack(model, context_series, subject_indices, target,
               epsilon=0.1, alpha=None, num_steps=50, horizon=128,
               num_restarts=5, seed=0, clip_range=None):
    """PGD: random-start iterative MSE-ascent attack, strongest restart kept.

    Default alpha preserves the current notebook/library schedule:
    alpha = 2.5 * epsilon / num_steps. Epsilon is absolute model-input units.
    """
    if alpha is None:
        alpha = 2.5 * epsilon / max(num_steps, 1)
    return adv_attack_context(
        model, context_series, subject_indices, target,
        epsilon=epsilon, alpha=alpha, num_steps=num_steps,
        horizon=horizon, random_start=True, num_restarts=num_restarts,
        seed=seed, clip_range=clip_range,
    )


def fgsm_attack(model, context_series, subject_indices, target,
                epsilon=0.1, horizon=128, clip_range=None):
    """FGSM: one deterministic full-budget sign step maximizing forecast MSE."""
    return adv_attack_context(
        model, context_series, subject_indices, target,
        epsilon=epsilon, alpha=epsilon, num_steps=1, horizon=horizon,
        random_start=False, num_restarts=1, seed=None, clip_range=clip_range,
    )


def bim_attack(model, context_series, subject_indices, target,
               epsilon=0.1, num_steps=10, horizon=128, clip_range=None):
    """BIM/I-FGSM: deterministic iterative MSE-ascent attack, no random start."""
    alpha = 1.25 * epsilon / max(num_steps, 1)
    return adv_attack_context(
        model, context_series, subject_indices, target,
        epsilon=epsilon, alpha=alpha, num_steps=num_steps,
        horizon=horizon, random_start=False, num_restarts=1, seed=None,
        clip_range=clip_range,
    )


# Normalization and reproducibility utilities used by experiment workflows.
def normalize_context(context_series, future=None, eps=1e-8):
    """Apply per-window z-score normalization when explicitly requested by a workflow."""
    x = np.asarray(context_series, dtype=np.float32)
    mu = float(np.mean(x))
    sd = float(np.std(x)) + eps
    x_norm = ((x - mu) / sd).astype(np.float32)
    if future is not None:
        f_norm = ((np.asarray(future, dtype=np.float32) - mu) / sd).astype(np.float32)
        return x_norm, f_norm, mu, sd
    return x_norm, mu, sd


def enable_determinism(seed=0):
    """Best-effort bitwise reproducibility: seed RNGs, disable TF32, deterministic algos."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


# Causal tracing utilities for activation restoration and editing-layer selection.
SITE_TYPES = ['residual', 'attn', 'mlp']


def cache_clean_activations(model, x_clean, horizon, num_layers=NUM_LAYERS):
    """One clean forward pass; cache per-layer activations at all 3 sites.
    Returns dict: (layer_idx, site) -> tensor [n_patches, model_dim]."""
    local_cache = {}

    def _make_hook(li, site):
        def hook(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            local_cache[(li, site)] = t[0].detach().clone()
        return hook

    handles = []
    for li in range(num_layers):
        for kind in [None, 'mlp', 'attn']:
            site = 'residual' if kind is None else kind
            mod  = get_module(model, layername(li, kind))
            handles.append(mod.register_forward_hook(_make_hook(li, site)))

    c, m = prepare_padded_input(x_clean, model.device, model.p)
    with torch.no_grad():
        model.decode(min(horizon, model.o), c.unsqueeze(0), m.unsqueeze(0))
    for h in handles:
        h.remove()
    return local_cache


def run_patched_forward(model, x_adv, horizon, patches_to_restore,
                        local_cache, metric_fn):
    """Forward on x_adv with specific activations patched from the clean cache.
    patches_to_restore: list of (layer_idx, site, [patch positions])."""
    c, m = prepare_padded_input(x_adv, model.device, model.p)
    inp = c.unsqueeze(0)
    msk = m.unsqueeze(0)

    patch_map = defaultdict(list)
    for (li, site, positions) in patches_to_restore:
        lname = layername(li, None if site == 'residual' else site)
        for pos in positions:
            patch_map[(lname, li, site)].append(pos)

    def make_patch_hook(lname_key, li_key, site_key):
        def hook(mod, inp_t, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            clean_act = local_cache[(li_key, site_key)]
            for pidx in patch_map[(lname_key, li_key, site_key)]:
                h[0, pidx] = clean_act[pidx]
            return (h,) + out[1:] if is_tup else h
        return hook

    handles = []
    for (lname, li, site) in patch_map:
        mod = get_module(model, lname)
        handles.append(mod.register_forward_hook(make_patch_hook(lname, li, site)))
    try:
        eff_h = min(horizon, model.o)
        with torch.no_grad():
            pf, _, _ = model.decode(eff_h, inp, msk)
        fc = pf[0, -1, :horizon, model.aridx].detach().cpu().numpy()
        return float(metric_fn(fc))
    finally:
        for h in handles:
            h.remove()


def causal_trace_window(model, x_clean, subject_indices, subject_patch_positions,
                        epsilon, num_steps=30, horizon=HORIZON,
                        num_layers=NUM_LAYERS, clip_range=None,
                        compute_quarters=False, n_quarters=4,
                        ctx_len=CTX_LEN, patch_size=PATCH_SIZE, x_adv=None,
                        target=None, attack_seed=None, attack_num_restarts=1):
    """Run a coarse causal trace for one context window.

    If `x_adv` is omitted, the function generates an MSE-vs-truth PGD attack
    and therefore requires the true-future `target`.
    """
    yhat_c = forward_and_forecast(model, x_clean, horizon)
    if x_adv is not None:
        x_a = x_adv
    else:
        if target is None:
            raise ValueError(
                "causal_trace_window requires target when x_adv is not supplied"
            )
        x_a, _, _ = pgd_attack_context(
            model, x_clean, subject_indices, target,
            epsilon=epsilon, alpha=epsilon / 10, num_steps=num_steps,
            horizon=horizon, clip_range=clip_range, random_start=True,
            num_restarts=attack_num_restarts, seed=attack_seed,
        )
    yhat_a = forward_and_forecast(model, x_a, horizon)

    dev = np.abs(yhat_a - yhat_c)
    k_star = int(np.argmax(dev))

    def metric_fn(fc):
        return float(fc[k_star] - fc[0])

    s_c, s_a = metric_fn(yhat_c), metric_fn(yhat_a)
    if abs(s_c - s_a) < 1e-4:
        return {'effective_attack': False, 'max_dev': float(dev[k_star])}

    local_cache = cache_clean_activations(model, x_clean, horizon, num_layers)
    coarse = np.full((num_layers, 3), np.nan)
    for li in range(num_layers):
        for si, site in enumerate(SITE_TYPES):
            s_p = run_patched_forward(
                model, x_a, horizon,
                [(li, site, subject_patch_positions)], local_cache, metric_fn)
            denom = s_c - s_a
            coarse[li, si] = (s_p - s_a) / denom if abs(denom) > 1e-8 else np.nan

    result = {
        'effective_attack': True,
        'coarse_restoration': coarse,
        'x_adv': x_a,
        'yhat_clean': yhat_c,
        'yhat_adv': yhat_a,
        'k_star': k_star,
        's_clean': s_c,
        's_adv': s_a,
    }

    if compute_quarters:
        patches_per_quarter = (ctx_len // n_quarters) // patch_size
        quarter = np.full((num_layers, 3, n_quarters), np.nan)
        for qi in range(n_quarters):
            q_positions = list(range(qi * patches_per_quarter,
                                     (qi + 1) * patches_per_quarter))
            for li in range(num_layers):
                for si, site in enumerate(SITE_TYPES):
                    s_p = run_patched_forward(
                        model, x_a, horizon,
                        [(li, site, q_positions)], local_cache, metric_fn)
                    denom = s_c - s_a
                    quarter[li, si, qi] = (
                        (s_p - s_a) / denom if abs(denom) > 1e-8 else np.nan
                    )
        result['quarter_restoration'] = quarter
        result['n_quarters'] = n_quarters

    return result


def vote_mlp_layer(trace_results):
    """Consensus best MLP layer across traces: mode of per-trace argmax (cell 28)."""
    best = [int(np.nanargmax(r['coarse_restoration'][:, 2]))
            for r in trace_results if r.get('effective_attack')]
    if not best:
        raise RuntimeError("no effective attacks among traces")
    counts = np.bincount(best, minlength=NUM_LAYERS)
    return int(np.argmax(counts)), counts


# Lightweight activation tracing and parameter access helpers.
class Trace:
    def __init__(self, model, name, retain_input=False, retain_output=True, edit_output=None):
        self.model, self.name = model, name
        self.retain_input, self.retain_output = retain_input, retain_output
        self.edit_output = edit_output
        self.input = self.output = None

    def __enter__(self):
        m = self.model
        for part in self.name.split('.'):
            m = m[int(part)] if part.isdigit() else getattr(m, part)
        self._module = m

        def _hook(mod, inp, out):
            if self.retain_input:
                self.input = inp[0].detach() if isinstance(inp, tuple) else inp.detach()
            if self.retain_output:
                o = out[0] if isinstance(out, tuple) else out
                self.output = o.detach()
            if self.edit_output is not None:
                return self.edit_output(out, self.name)
            return out

        self._handle = m.register_forward_hook(_hook)
        return self

    def __exit__(self, *args):
        self._handle.remove()


def get_parameter(model, name):
    """Resolve a dotted parameter path: 'stacked_xf.19.ff1.weight' -> tensor."""
    parts = name.split('.')
    m = model
    for p in parts[:-1]:
        m = m[int(p)] if p.isdigit() else getattr(m, p)
    return getattr(m, parts[-1])


# ROME and Sequential ROME editing routines.
def compute_u(model, context_adv, target_layer, subject_patch_positions,
              horizon=HORIZON):
    """Extract normalized ff1 input activation at subject patches (adversarial forward).
    Returns unit-norm tensor of shape [MODEL_DIM]."""
    ff1_module_name = f'stacked_xf.{target_layer}.ff1'

    c, m = prepare_padded_input(context_adv, model.device, model.p)
    inp  = c.unsqueeze(0)
    msk  = m.unsqueeze(0)

    with Trace(model, ff1_module_name, retain_input=True, retain_output=False) as tr:
        with torch.no_grad():
            model.decode(min(horizon, model.o), inp, msk)
        ff1_input = tr.input

    subject_acts = torch.stack([ff1_input[0, pidx] for pidx in subject_patch_positions])
    u_raw = subject_acts.mean(dim=0)
    return u_raw / u_raw.norm()


def compute_v(model, context_adv, yhat_clean_target, target_layer,
              subject_patch_positions, u_vec,
              num_steps=30, lr=0.5, weight_decay=0.1, clamp_factor=3.0,
              verbose=True):
    """Optimize delta at ff1 output to restore the clean forecast, then extract v.

    v = Delta / (k . u) where k is the ff1 input at subject patches.
    Returns (v, opt_log).
    """
    raw_model = _unwrap_compiled(model)
    device    = raw_model.device

    c, m      = prepare_padded_input(context_adv, device, raw_model.p)
    inp_adv   = c.unsqueeze(0)
    msk       = m.unsqueeze(0)

    yhat_target_t = torch.tensor(yhat_clean_target, dtype=torch.float32, device=device)

    ff1_module_name = f'stacked_xf.{target_layer}.ff1'
    ff1_module      = get_module(raw_model, ff1_module_name)

    with Trace(raw_model, ff1_module_name, retain_output=True) as tr:
        with torch.no_grad():
            raw_model.decode(min(HORIZON, raw_model.o), inp_adv.clone(), msk.clone())
        ff1_out_dim = tr.output.shape[-1]

    delta     = torch.zeros(ff1_out_dim, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=lr)

    target_init      = None
    target_init_norm = None
    opt_log          = []

    for step in range(num_steps):
        optimizer.zero_grad()

        def edit_output_fn(output):
            for pidx in subject_patch_positions:
                output[0, pidx, :] += delta
            return output

        hook_handle = ff1_module.register_forward_hook(
            lambda mod, inp, out: edit_output_fn(out)
        )
        try:
            forecast    = differentiable_forward(raw_model, inp_adv.detach(), msk)
            forecast_h  = forecast[0, :len(yhat_clean_target)]
        finally:
            hook_handle.remove()

        if target_init is None:
            with Trace(raw_model, ff1_module_name, retain_output=True) as tr:
                with torch.no_grad():
                    raw_model.decode(min(HORIZON, raw_model.o), inp_adv.clone(), msk.clone())
                cur_output = tr.output[0, subject_patch_positions[-1]].detach().clone()
            target_init      = cur_output.clone()
            target_init_norm = max(target_init.norm().item(), 1e-6)
            if verbose:
                print(f"  ff1 output baseline norm: {target_init_norm:.4f}")

        loss_mse = F.mse_loss(forecast_h, yhat_target_t)
        loss_wd  = weight_decay * delta.norm() ** 2 / (target_init_norm ** 2)
        loss     = loss_mse + loss_wd

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            max_norm = clamp_factor * target_init_norm
            if delta.norm() > max_norm:
                delta.mul_(max_norm / delta.norm())

        opt_log.append({
            'step':      step,
            'loss':      loss.item(),
            'loss_mse':  loss_mse.item(),
            'loss_wd':   loss_wd.item(),
            'delta_norm': delta.norm().item(),
        })
        if verbose and (step % 5 == 0 or step == num_steps - 1):
            print(f"  Step {step:3d}: total={loss.item():.6f}  "
                  f"mse={loss_mse.item():.6f}  wd={loss_wd.item():.6f}  "
                  f"||D||={delta.norm().item():.4f}")

    with Trace(raw_model, ff1_module_name, retain_input=True, retain_output=True) as tr:
        with torch.no_grad():
            raw_model.decode(min(HORIZON, raw_model.o), inp_adv.clone(), msk.clone())
        cur_input  = torch.stack([tr.input [0, pidx] for pidx in subject_patch_positions]).mean(0)
        cur_output = torch.stack([tr.output[0, pidx] for pidx in subject_patch_positions]).mean(0)

    target_val = cur_output + delta.detach()
    ku         = cur_input.dot(u_vec).item()
    if verbose:
        print(f"\n  k . u = {ku:.6f}")
    if abs(ku) < 1e-8 and verbose:
        print("  WARNING: k . u ~ 0 - v may be numerically unstable")

    v = (target_val - cur_output) / ku
    if verbose:
        print(f"  v: shape={v.shape}  ||v||={v.norm().item():.4f}")
    return v.detach(), opt_log


def apply_rome_edit(model, target_layer, u, v):
    """Write W <- W + v u^T into stacked_xf.{layer}.ff1.weight.
    Returns W_original (backup tensor) for later restoration."""
    raw_model = _unwrap_compiled(model)
    name = f'stacked_xf.{target_layer}.ff1.weight'
    W = get_parameter(raw_model, name)
    W_original = W.detach().clone()
    upd_matrix = v.unsqueeze(1) @ u.unsqueeze(0)
    assert upd_matrix.shape == W.shape, f"Shape mismatch: {upd_matrix.shape} vs {W.shape}"
    with torch.no_grad():
        W[...] += upd_matrix
    return W_original


def restore_weight(model, target_layer, W_original):
    """Restore a previously backed-up ff1 weight."""
    raw_model = _unwrap_compiled(model)
    name = f'stacked_xf.{target_layer}.ff1.weight'
    W = get_parameter(raw_model, name)
    with torch.no_grad():
        W[...] = W_original


def sequential_rome(model, x_adv, x_clean, yhat_clean, target_layer,
                    subject_patches, k_star, s_clean, s_adv,
                    n_iter=8, num_steps=30, lr=0.5, weight_decay=0.1,
                    clamp_factor=3.0, horizon=HORIZON, verbose=True,
                    tfm_model=None):
    """Apply iterative ROME updates and track restoration, error, specificity, and weight drift.

    When `tfm_model` is provided, the final edited state is also evaluated
    through the public TimesFM forecast path before the pristine weights are restored.
    """
    import time as _time
    raw = _unwrap_compiled(model)
    w_name = f'stacked_xf.{target_layer}.ff1.weight'
    W_pristine = get_parameter(raw, w_name).detach().clone()

    def _s(yhat):
        return float(yhat[k_star] - yhat[0])

    yhat_adv0 = forward_and_forecast(model, x_adv, horizon)
    history = {
        'iter': [0], 's': [s_adv], 'restoration': [0.0], 'r_edit': [0.0],
        'mse_vs_clean': [mse(yhat_adv0, yhat_clean)],
        'nrmse_vs_clean': [nrmse(yhat_adv0, yhat_clean)],
        'specificity': [0.0], 'upd_norm': [0.0], 'cumulative_dW': [0.0],
    }

    t_start = _time.time()
    for it in range(1, n_iter + 1):
        u_t = compute_u(model, x_adv, target_layer, subject_patches, horizon=horizon)
        v_t, _ = compute_v(model, x_adv, yhat_clean, target_layer,
                           subject_patches, u_t, num_steps=num_steps, lr=lr,
                           weight_decay=weight_decay, clamp_factor=clamp_factor,
                           verbose=False)
        upd_t = v_t.unsqueeze(1) @ u_t.unsqueeze(0)
        W_t = get_parameter(raw, w_name)
        with torch.no_grad():
            W_t.add_(upd_t)

        yhat_t = forward_and_forecast(model, x_adv, horizon)
        yhat_c = forward_and_forecast(model, x_clean, horizon)
        history['iter'].append(it)
        history['s'].append(_s(yhat_t))
        history['restoration'].append(restoration_fraction(_s(yhat_t), s_adv, s_clean))
        history['r_edit'].append(r_edit(yhat_t, yhat_adv0, yhat_clean))
        history['mse_vs_clean'].append(mse(yhat_t, yhat_clean))
        history['nrmse_vs_clean'].append(nrmse(yhat_t, yhat_clean))
        history['specificity'].append(mse(yhat_c, yhat_clean))
        history['upd_norm'].append(float(upd_t.norm().item()))
        history['cumulative_dW'].append(float((W_t - W_pristine).norm().item()))
        if verbose:
            print(f"  iter {it:2d}/{n_iter}: rest={history['restoration'][-1]:+.4f}  "
                  f"r_edit={history['r_edit'][-1]:+.4f}  "
                  f"mse={history['mse_vs_clean'][-1]:.6f}  "
                  f"spec={history['specificity'][-1]:.6f}  "
                  f"||W-W0||={history['cumulative_dW'][-1]:.4f}")

    yhat_adv_final = forward_and_forecast(model, x_adv, horizon)
    yhat_clean_final = forward_and_forecast(model, x_clean, horizon)
    _, yhat_adv_q_final = forward_and_quantile_forecast(model, x_adv, horizon)
    _, yhat_clean_q_final = forward_and_quantile_forecast(model, x_clean, horizon)
    history['yhat_adv_q_final'] = yhat_adv_q_final
    history['yhat_clean_q_final'] = yhat_clean_q_final

    if tfm_model is not None:
        cfg_adv, cfg_adv_q = configured_forecast(tfm_model, x_adv, horizon)
        cfg_clean, cfg_clean_q = configured_forecast(tfm_model, x_clean, horizon)
        history['configured_yhat_adv_final'] = cfg_adv
        history['configured_yhat_clean_final'] = cfg_clean
        history['configured_yhat_adv_q_final'] = cfg_adv_q
        history['configured_yhat_clean_q_final'] = cfg_clean_q

    with torch.no_grad():
        get_parameter(raw, w_name).copy_(W_pristine)
    if verbose:
        print(f"  done in {_time.time()-t_start:.1f}s, weights restored")
    return history, yhat_adv_final, yhat_clean_final


# MEMIT covariance estimation and multi-layer editing routines.
_MEMIT_COV_CACHE = {}


def _ff1_input_at_positions(model, layer, contexts, positions, horizon=HORIZON):
    """Stack ff1 input activations at selected patch positions over contexts."""
    raw = _unwrap_compiled(model)
    name = f'stacked_xf.{int(layer)}.ff1'
    keys_list = []
    for ctx in contexts:
        with Trace(raw, name, retain_input=True, retain_output=False) as tr:
            with torch.no_grad():
                forward_and_forecast(raw, ctx, horizon)
        keys_list.append(tr.input[0][list(positions)].detach())
    return torch.cat(keys_list, dim=0)


def _ff1_input_avg_subj(model, layer, x, subject_patches, horizon=HORIZON):
    """One request key: mean ff1 input over the selected subject patches."""
    raw = _unwrap_compiled(model)
    name = f'stacked_xf.{int(layer)}.ff1'
    with Trace(raw, name, retain_input=True, retain_output=False) as tr:
        with torch.no_grad():
            forward_and_forecast(raw, x, horizon)
    return tr.input[0][list(subject_patches)].mean(0).detach()


def _ff1_output_avg_subj(model, layer, x, subject_patches, horizon=HORIZON):
    """Mean ff1 output over selected patches, the TimesFM MEMIT value space."""
    raw = _unwrap_compiled(model)
    name = f'stacked_xf.{int(layer)}.ff1'
    with Trace(raw, name, retain_input=False, retain_output=True) as tr:
        with torch.no_grad():
            forward_and_forecast(raw, x, horizon)
    out = tr.output
    if isinstance(out, tuple):
        out = out[0]
    return out[0, list(subject_patches), :].mean(0).detach()


def sample_preserve_contexts(series_bank, n_windows, ctx_len=CTX_LEN,
                             horizon=HORIZON, stride=None, seed=0,
                             std_floor=1e-3, nonzero_frac=0.95):
    """Sample a deterministic, diverse bank of real contexts for MEMIT covariance estimation.

    Valid windows are pooled across the supplied one-dimensional series and
    sampled with the provided random seed.
    """
    bank = [np.asarray(s, dtype=np.float32) for s in series_bank]
    if not bank:
        raise ValueError('sample_preserve_contexts requires at least one series')

    rng = np.random.default_rng(int(seed))
    pool = []
    for s_idx, arr in enumerate(bank):
        starts = enumerate_windows(
            arr, ctx_len=ctx_len, horizon=horizon, stride=stride,
            std_floor=std_floor, nonzero_frac=nonzero_frac,
        )
        pool.extend((s_idx, int(st)) for st in starts)

    if len(pool) < int(n_windows):
        raise ValueError(
            f'sample_preserve_contexts requested {int(n_windows)} windows, '
            f'but only {len(pool)} valid windows are available'
        )

    chosen = rng.permutation(len(pool))[:int(n_windows)]
    return [
        bank[pool[i][0]][pool[i][1]:pool[i][1] + int(ctx_len)].copy()
        for i in chosen
    ]


def build_memit_cov(model, x_clean, layers, subject_patches,
                    n_preserve=64, horizon=HORIZON, seed=0, verbose=True,
                    preserve_contexts=None, cov_positions=None):
    """Compute the per-layer uncentered second moment C_l = E[k k^T] at ff1 inputs.

    With `preserve_contexts`, covariance is estimated from the supplied real
    contexts over all patch positions by default. Without them, the function
    builds a jitter-based preservation bank from the current clean context.
    """
    layers = sorted(set(int(L) for L in layers))
    if not layers:
        raise ValueError('MEMIT requires at least one rewrite layer')

    raw = _unwrap_compiled(model)
    use_shared_cache = preserve_contexts is not None

    if preserve_contexts is None:
        rng = np.random.default_rng(int(seed))
        sigma_pre = 0.02 * float(np.std(x_clean))
        contexts = [
            (np.asarray(x_clean, dtype=np.float32) +
             rng.normal(0.0, sigma_pre, np.asarray(x_clean).shape)).astype(np.float32)
            for _ in range(int(n_preserve))
        ]
        positions = list(subject_patches)
    else:
        contexts = [np.asarray(c, dtype=np.float32) for c in preserve_contexts]
        if not contexts:
            raise ValueError('preserve_contexts must contain at least one context')
        context_len = len(contexts[0])
        if any(len(c) != context_len for c in contexts):
            raise ValueError('all preserve_contexts must have the same length')
        if context_len % raw.p != 0:
            raise ValueError('preserve context length must be divisible by patch size')
        n_positions = context_len // raw.p
        positions = list(range(n_positions)) if cov_positions is None else list(cov_positions)

    if not positions:
        raise ValueError('MEMIT covariance requires at least one patch position')

    cache_base = None
    if use_shared_cache:
        cache_base = (
            id(raw), id(preserve_contexts), len(contexts), len(contexts[0]),
            tuple(int(p) for p in positions), int(horizon),
        )

    missing = []
    for L in layers:
        key = None if cache_base is None else cache_base + (L,)
        if key is None or key not in _MEMIT_COV_CACHE:
            missing.append(L)

    computed = {}
    if missing:
        captured = {L: [] for L in missing}
        handles = []

        def _make_pre_hook(layer):
            def _hook(module, inputs):
                vals = inputs[0][0, positions, :].detach().to(
                    device='cpu', dtype=torch.float64
                )
                captured[layer].append(vals)
            return _hook

        for L in missing:
            mod = get_module(raw, f'stacked_xf.{L}.ff1')
            handles.append(mod.register_forward_pre_hook(_make_pre_hook(L)))

        try:
            with torch.no_grad():
                for ctx in contexts:
                    forward_and_forecast(raw, ctx, horizon)
        finally:
            for h in handles:
                h.remove()

        for L in missing:
            K_pre = torch.cat(captured[L], dim=0)
            C = ((K_pre.T @ K_pre) / float(K_pre.shape[0])).contiguous().cpu()
            computed[L] = C
            if cache_base is not None:
                _MEMIT_COV_CACHE[cache_base + (L,)] = C
            if verbose:
                source = 'real preserve bank' if use_shared_cache else 'jitter preserve bank'
                print(
                    f'  layer {L:2d}: |K_pre|={K_pre.shape[0]:4d}  '
                    f'||C||_F={C.norm().item():8.2f}  [{source}]'
                )

    return {
        L: (_MEMIT_COV_CACHE[cache_base + (L,)] if cache_base is not None
            else computed[L])
        for L in layers
    }


def _memit_compute_z_star(model, x_adv, yhat_clean_target, z_layer,
                          subject_patches, num_steps=30, lr=0.5,
                          weight_decay=0.1, clamp_factor=3.0,
                          horizon=HORIZON, verbose=False):
    """TimesFM analogue of MEMIT compute_z in directly writable ff1 space."""
    raw = _unwrap_compiled(model)
    device = raw.device

    c, m = prepare_padded_input(x_adv, device, raw.p)
    inp = c.unsqueeze(0)
    msk = m.unsqueeze(0)
    target_t = torch.tensor(
        np.asarray(yhat_clean_target, dtype=np.float32), device=device
    )

    module_name = f'stacked_xf.{int(z_layer)}.ff1'
    module = get_module(raw, module_name)
    z0 = _ff1_output_avg_subj(
        raw, z_layer, x_adv, subject_patches, horizon=horizon
    ).to(device)
    base_norm = max(float(z0.norm().item()), 1e-6)

    delta = torch.zeros_like(z0, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=float(lr))
    opt_log = []

    for step in range(int(num_steps)):
        optimizer.zero_grad()

        def _inject(out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            h = h.clone()
            idx = list(subject_patches)
            h[0, idx, :] = h[0, idx, :] + delta
            return (h,) + tuple(out[1:]) if is_tuple else h

        handle = module.register_forward_hook(
            lambda mod, inputs, out: _inject(out)
        )
        try:
            forecast = differentiable_forward(raw, inp.detach(), msk)
            attack_h = min(int(forecast.shape[1]), int(target_t.numel()))
            forecast_h = forecast[0, :attack_h]
            target_h = target_t[:attack_h]
        finally:
            handle.remove()

        loss_rewrite = F.mse_loss(forecast_h, target_h)

        loss_reg = float(weight_decay) * delta.norm() / (base_norm ** 2)
        loss = loss_rewrite + loss_reg
        loss.backward()
        optimizer.step()


        with torch.no_grad():
            max_norm = float(clamp_factor) * base_norm
            dn = float(delta.norm().item())
            if dn > max_norm:
                delta.mul_(max_norm / max(dn, 1e-12))

        opt_log.append({
            'step': int(step),
            'loss': float(loss.item()),
            'loss_rewrite': float(loss_rewrite.item()),
            'loss_reg': float(loss_reg.item()),
            'delta_norm': float(delta.norm().item()),
        })

    z_star = (z0 + delta.detach()).detach()
    if verbose:
        print(
            f'  MEMIT z*: ff1 layer={z_layer}, ||z0||={base_norm:.4f}, '
            f'||delta_z||={delta.detach().norm().item():.4f}, '
            f'final rewrite loss={opt_log[-1]["loss_rewrite"]:.6f}'
        )
    return z_star, z0.detach(), opt_log


def memit_round(model, x_adv, x_clean, yhat_clean, layers, subject_patches,
                C_per_layer, k_star, s_clean, s_adv,
                lam=15000.0, num_steps=30, lr=0.5, weight_decay=0.1,
                clamp_factor=3.0, horizon=HORIZON, verbose=True,
                tfm_model=None, yhat_adv_pre=None):
    """Apply one MEMIT pass in TimesFM's ff1 value space.

    The desired z* is optimized at the deepest selected ff1 output. After each
    layer write, that deepest ff1 representation is recollected and only the
    remaining z* residual is distributed over the remaining layers. The MEMIT
    linear solve is performed in float64 and cast back only for the weight write.

    `yhat_adv_pre` is the attacked forecast under pristine weights. Rounds are
    applied cumulatively, so after round 1 this can no longer be recovered from
    the model; pass it in to get 'r_edit' (NaN otherwise).
    """
    layers = sorted(set(int(L) for L in layers))
    if not layers:
        raise ValueError('MEMIT requires at least one editing layer')

    z_layer = max(layers)
    n_layers = len(layers)
    raw = _unwrap_compiled(model)

    z_star, z_initial, z_opt_log = _memit_compute_z_star(
        model=model,
        x_adv=x_adv,
        yhat_clean_target=yhat_clean,
        z_layer=z_layer,
        subject_patches=subject_patches,
        num_steps=num_steps,
        lr=lr,
        weight_decay=weight_decay,
        clamp_factor=clamp_factor,
        horizon=horizon,
        verbose=verbose,
    )


    round_base_weights = {
        L: get_parameter(raw, f'stacked_xf.{L}.ff1.weight').detach().clone()
        for L in layers
    }

    diag = []
    for i, L in enumerate(layers):
        remaining_layers = n_layers - i

        current_z = _ff1_output_avg_subj(
            model, z_layer, x_adv, subject_patches, horizon=horizon
        )
        targets = (z_star - current_z).detach()
        resid = targets / float(remaining_layers)

        key = _ff1_input_avg_subj(
            model, L, x_adv, subject_patches, horizon=horizon
        )

        K = key.detach().to(dtype=torch.float64).reshape(-1, 1)
        D = resid.detach().to(dtype=torch.float64).reshape(-1, 1)
        C = C_per_layer[L].to(device=K.device, dtype=torch.float64)

        adj_k = torch.linalg.solve(
            float(lam) * C + K @ K.T,
            K,
        )
        update64 = D @ adj_k.T

        W = get_parameter(raw, f'stacked_xf.{L}.ff1.weight')
        if update64.shape != W.shape:
            raise RuntimeError(
                f'Layer {L}: MEMIT update shape {tuple(update64.shape)} '
                f'does not equal ff1.weight shape {tuple(W.shape)}'
            )

        with torch.no_grad():
            W.copy_(
                round_base_weights[L].to(device=W.device, dtype=W.dtype)
                + update64.to(device=W.device, dtype=W.dtype)
            )

        z_after = _ff1_output_avg_subj(
            model, z_layer, x_adv, subject_patches, horizon=horizon
        )
        diag.append({
            'layer': int(L),
            'remaining_layers': int(remaining_layers),
            'target_error_before': float(targets.norm().item()),
            'allocated_residual_norm': float(resid.norm().item()),
            'target_error_after': float((z_star - z_after).norm().item()),
            'key_norm': float(key.norm().item()),
            'dW_norm': float(update64.norm().item()),
        })
        if verbose:
            d = diag[-1]
            print(
                f'    layer {L:2d}: zerr {d["target_error_before"]:.4f} -> '
                f'{d["target_error_after"]:.4f}, remaining={remaining_layers}, '
                f'||dW||={d["dW_norm"]:.4f}'
            )

    yhat_after = forward_and_forecast(model, x_adv, horizon)
    yhat_clean_after = forward_and_forecast(model, x_clean, horizon)
    s_after = float(yhat_after[k_star] - yhat_after[0])
    final_z = _ff1_output_avg_subj(
        model, z_layer, x_adv, subject_patches, horizon=horizon
    )

    result = {
        'diag': diag,
        'restoration': restoration_fraction(s_after, s_adv, s_clean),
        'r_edit': (r_edit(yhat_after, yhat_adv_pre, yhat_clean)
                   if yhat_adv_pre is not None else float('nan')),
        'mse_vs_clean': mse(yhat_after, yhat_clean),
        'nrmse_vs_clean': nrmse(yhat_after, yhat_clean),
        'specificity': mse(yhat_clean_after, yhat_clean),
        'delta_z_norm': float((z_star - z_initial).norm().item()),
        'final_z_error_norm': float((z_star - final_z).norm().item()),
        'z_opt_log': z_opt_log,
        'memit_core': 'source_aligned_timesfm_ff1_v3_diverse_C',
        'source_faithful_memit_core': False,
        'yhat_after': yhat_after,
        'yhat_clean_after': yhat_clean_after,
    }
    if tfm_model is not None:
        cfg_adv, cfg_adv_q = configured_forecast(tfm_model, x_adv, horizon)
        cfg_clean, cfg_clean_q = configured_forecast(tfm_model, x_clean, horizon)
        result['configured_yhat_after'] = cfg_adv
        result['configured_yhat_clean_after'] = cfg_clean
        result['configured_yhat_q_after'] = cfg_adv_q
        result['configured_yhat_clean_q_after'] = cfg_clean_q
    return result


def snapshot_band(model, layers):
    """Snapshot ff1 weights for a layer band. Returns dict layer -> tensor."""
    raw = _unwrap_compiled(model)
    return {L: get_parameter(raw, f'stacked_xf.{L}.ff1.weight').detach().clone()
            for L in layers}


def restore_band(model, snapshots):
    """Restore ff1 weights from snapshot_band output."""
    raw = _unwrap_compiled(model)
    with torch.no_grad():
        for L, W_snap in snapshots.items():
            get_parameter(raw, f'stacked_xf.{L}.ff1.weight').copy_(W_snap)


ECL_URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
TRAFFIC_URL = ("https://raw.githubusercontent.com/laiguokun/"
               "multivariate-time-series-data/master/traffic/traffic.txt.gz")


# Dataset loading and channel-selection utilities.
def load_electricity_full():
    """Return the full hourly-resampled Electricity dataframe (cached parquet)."""
    raw_path   = DATA_DIR / "LD2011_2014.txt"
    cache_path = DATA_DIR / "ECL_hourly.parquet"
    if not cache_path.exists():
        if not raw_path.exists():
            print("Downloading Electricity (LD2011_2014)...")
            zip_path = DATA_DIR / "ECL.zip"
            urllib.request.urlretrieve(ECL_URL, zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(DATA_DIR)
            zip_path.unlink()
        print("Resampling Electricity to hourly (one-time)...")
        df = pd.read_csv(raw_path, sep=";", decimal=",", index_col=0,
                         parse_dates=True, low_memory=False)
        df = df.astype(np.float32).resample("1h").sum()
        df.to_parquet(cache_path)
    return pd.read_parquet(cache_path)


def filter_electricity_channels(df, start_idx, ctx_len=CTX_LEN, horizon=HORIZON,
                                n_clients=7, mean_floor=50.0, cv_cap=0.8,
                                median_band=10.0):
    """Filter Electricity channels using configurable activity and variability criteria."""
    window   = df.iloc[start_idx : start_idx + ctx_len + horizon]
    col_mean = window.mean()
    col_std  = window.std()
    cv       = col_std / (col_mean + 1e-6)
    median_mean = col_mean[col_mean > mean_floor].median()
    good = col_mean.index[
        (col_mean > mean_floor) & (cv < cv_cap) &
        (col_mean < median_mean * median_band) & (col_mean > median_mean / median_band)
    ]
    if len(good) < n_clients:
        good = col_mean.index[(col_mean > 10) & (cv < 1.2)]
    idxs = np.linspace(0, len(good) - 1, n_clients).astype(int)
    return [good[i] for i in idxs]


def load_etth1():
    """ETTh1 (7 channels, hourly, 17420 rows). Raw values (may be negative): no log1p."""
    path = DATA_DIR / "ETTh1.csv"
    if not path.exists():
        print("Downloading ETTh1...")
        urllib.request.urlretrieve(ETT_URL, path)
    df = pd.read_csv(path, index_col=0, parse_dates=True).astype(np.float32)
    return df


def load_traffic():
    """SF Bay Area road occupancy (862 channels, hourly, 17544 rows). Values in [0,1]."""
    gz_path = DATA_DIR / "traffic.txt.gz"
    txt_path = DATA_DIR / "traffic.txt"
    if not txt_path.exists():
        if not gz_path.exists():
            print("Downloading Traffic (~130 MB uncompressed)...")
            urllib.request.urlretrieve(TRAFFIC_URL, gz_path)
        with gzip.open(gz_path, "rb") as fin, open(txt_path, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    arr = np.loadtxt(txt_path, delimiter=",", dtype=np.float32)
    cols = [f"sensor_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


# Window enumeration and deterministic point-forecast metrics.
def enumerate_windows(series, ctx_len=CTX_LEN, horizon=HORIZON,
                      start=0, stride=None, max_windows=None,
                      std_floor=1e-3, nonzero_frac=0.95):
    """Yield valid window start indices along `series` (1-D numpy).

    A window is valid if its context has std above `std_floor` and at least
    `nonzero_frac` non-zero readings.
    """
    if stride is None:
        stride = ctx_len + horizon
    starts = []
    s = start
    while s + ctx_len + horizon <= len(series):
        ctx = series[s : s + ctx_len]
        if ctx.std() > std_floor and (ctx != 0).mean() >= nonzero_frac:
            starts.append(s)
            if max_windows is not None and len(starts) >= max_windows:
                break
        s += stride
    return starts


def mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def nrmse(yhat, ytrue):
    """Range-normalized RMSE: RMSE / (max - min) of the reference."""
    rng = float(np.max(ytrue) - np.min(ytrue))
    return float(np.sqrt(np.mean((np.asarray(yhat) - np.asarray(ytrue)) ** 2)) / max(rng, 1e-9))


def restoration_fraction(s_after, s_adv, s_clean):
    denom = (s_clean - s_adv)
    return float((s_after - s_adv) / denom) if abs(denom) > 1e-12 else float('nan')


def r_edit(yhat_edit, yhat_adv, yhat_clean):
    """Full-horizon restoration: 1 - ||edit - clean|| / ||adv - clean||.

    Same form as restoration_fraction (1 - residual error / initial error), but
    measured over the whole forecast vector instead of the single traced
    contrast s = yhat[k_star] - yhat[0]. Identically equal to
    1 - nrmse(yhat_edit, yhat_clean) / nrmse(yhat_adv, yhat_clean), because both
    NRMSEs share the yhat_clean range normalizer and it cancels.

      1.0  forecast fully recovered
      0.0  no improvement over the attacked forecast
      < 0  the edit made the forecast worse

    Bounded above by 1, so overshoot past clean cannot be reported as extra
    restoration (unlike restoration_fraction, which is unbounded).
    """
    yhat_edit  = np.asarray(yhat_edit)
    yhat_adv   = np.asarray(yhat_adv)
    yhat_clean = np.asarray(yhat_clean)
    denom = float(np.linalg.norm(yhat_adv - yhat_clean))
    if denom < 1e-12:
        return float('nan')
    return float(1.0 - np.linalg.norm(yhat_edit - yhat_clean) / denom)


def r_edit_from_nrmse(nrmse_edit, nrmse_attack):
    """r_edit from already-logged NRMSEs taken against the same clean reference.

    Exact, not an approximation: the shared range normalizer cancels.
    """
    return (float(1.0 - nrmse_edit / nrmse_attack)
            if abs(nrmse_attack) > 1e-12 else float('nan'))


QUANTILE_SLOTS  = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
QUANTILE_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


# Probabilistic forecast metrics based on pinball loss and weighted quantiles.
def pinball_loss(y_true, y_q, q):
    """Pinball (quantile) loss at level q: mean(max(q*d, (q-1)*d)), d = y_true - y_q."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_q    = np.asarray(y_q,    dtype=np.float64)
    diff   = y_true - y_q
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def weighted_quantile_loss(y_true, y_quantiles,
                           levels=QUANTILE_LEVELS, slots=QUANTILE_SLOTS,
                           normalize=False):
    """Mean pinball loss across quantile levels.

    y_quantiles: [horizon, 10] full quantile matrix from forward_and_quantile_forecast.
    normalize:   divide by mean(|y_true|) for the scaled WQL (Chronos/GluonTS style).
    Returns {'wql': float, 'per_q': {level: pinball}}.
    """
    y_quantiles = np.asarray(y_quantiles)
    per_q = {float(q): pinball_loss(y_true, y_quantiles[:, int(s)], float(q))
             for s, q in zip(slots, levels)}
    wql = float(np.mean(list(per_q.values())))
    if normalize:
        denom = float(np.mean(np.abs(np.asarray(y_true)))) + 1e-12
        wql   = wql / denom
        per_q = {q: v / denom for q, v in per_q.items()}
    return {"wql": wql, "per_q": per_q}
