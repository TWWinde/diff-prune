"""
GRAIL (GRAm-Integrated Linear compensation) post-hoc compensation module.

Reference
---------
Tang et al., "GRAIL: Post-hoc Compensation by Linear Reconstruction for
Compressed Networks", arXiv:2602.23795 (CPAL 2026).

Goal
----
Provide a **pruner-agnostic** post-hoc compensator that can be plugged next
to any structured pruning method (Wanda / OBS-Diff / Magnitude / ...).
The selector keeps doing what it already does (choose which channels or
heads to drop); GRAIL only changes what gets written back into the
*consumer* layer's weights.

Math (one-liner)
----------------
    B = G[:, keep_idx] @ (G[keep_idx, keep_idx] + λ I)^(-1)
    W_new = W_orig @ B          # consumer weight [O, K_keep]

where G is the uncentered second-moment (Gram) of the consumer-input
activations accumulated on a small calibration set.

Typical integration inside a structured-pruning pipeline:

    comp = GRAILCompensator(consumer_layer)
    hook = register_grail_hook(module=consumer_layer,
                               compensator=comp,
                               timestep_weight=timestep_weight,
                               step_getter=lambda: step_info["current"])
    ...  # existing pruner hooks + diffusion forward passes ...
    hook.remove()

    pruned_idx = pruner.struct_prune(...)
    comp.apply_compensation(pruned_idx, alpha=1e-3)
    # Now torch_pruning.prune_linear_in_channels(consumer_layer, pruned_idx)
    # will slice away the zero columns and leave the GRAIL-compensated weight.

This module does NOT modify the selector, does NOT change torch_pruning's
downstream shape reduction, and does NOT require gradients.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
#  Core compensator                                                           #
# --------------------------------------------------------------------------- #


class GRAILCompensator:
    """Per-consumer Gram accumulator + closed-form B solver + weight write-back.

    Parameters
    ----------
    consumer_layer : nn.Linear
        The layer whose input channels are about to be structurally reduced
        (e.g. ``ff.net.2`` / ``ff_context.net.2`` / ``attn.to_out.0`` /
        ``attn.to_add_out`` for an SD3 MMDiT block).
    accum_dtype : torch.dtype
        Dtype used when accumulating the Gram matrix and solving the ridge
        system. ``torch.float32`` is usually enough; switch to
        ``torch.float64`` for very small λ or ill-conditioned inputs.
    label : str, optional
        Human-readable identifier, only used for logging.
    """

    def __init__(
        self,
        consumer_layer: nn.Linear,
        accum_dtype: torch.dtype = torch.float32,
        label: Optional[str] = None,
    ):
        if not isinstance(consumer_layer, nn.Linear):
            raise TypeError(
                "GRAILCompensator currently supports only nn.Linear consumers; "
                f"got {type(consumer_layer).__name__}"
            )

        self.layer = consumer_layer
        self.dev = consumer_layer.weight.device
        self.accum_dtype = accum_dtype
        self.label = label or ""

        # Snapshot original weight BEFORE the selector zeros out pruned columns.
        # This is the matrix used on the left side of W_new = W_orig @ B.
        self.W_orig = consumer_layer.weight.data.detach().clone().to(accum_dtype)
        self.O, self.H = self.W_orig.shape

        # Uncentered second moment of consumer-input activations, time-aggregated.
        self.G = torch.zeros((self.H, self.H), device=self.dev, dtype=accum_dtype)
        self.nsamples: float = 0.0
        self.sum_weight: float = 0.0

    # ------------------------------------------------------------------ #
    #  Calibration-time accumulation                                      #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def add_batch(self, inp: torch.Tensor, weight: Optional[float] = None):
        """Accumulate ``G += w * (inp^T @ inp)`` for a single forward batch.

        Notes
        -----
        If ``inp`` has already been rescaled by ``sqrt(w)`` upstream (as
        Wanda's hook does), pass ``weight=None`` so GRAIL does not apply the
        weight a second time. When GRAIL is driven by a dedicated hook
        (``register_grail_hook`` below) the caller supplies the *raw* input
        and the per-timestep ``weight`` explicitly.
        """
        if inp.dim() == 1:
            inp = inp.unsqueeze(0)
        elif inp.dim() >= 3:
            inp = inp.reshape(-1, inp.shape[-1])
        inp = inp.detach().to(device=self.dev, dtype=self.accum_dtype)

        w = 1.0 if weight is None else float(weight)
        if w <= 0.0:
            return
        # G <- G + w * inp^T @ inp
        self.G.addmm_(inp.t(), inp, alpha=w, beta=1.0)
        self.nsamples += inp.shape[0] * w
        self.sum_weight += w

    # ------------------------------------------------------------------ #
    #  Closed-form ridge solve                                            #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _keep_indices(self, pruned_idx) -> torch.LongTensor:
        pruned = torch.as_tensor(pruned_idx, device=self.dev, dtype=torch.long).view(-1)
        keep_mask = torch.ones(self.H, dtype=torch.bool, device=self.dev)
        keep_mask[pruned] = False
        return torch.arange(self.H, device=self.dev, dtype=torch.long)[keep_mask]

    @torch.no_grad()
    def compute_B(self, pruned_idx, alpha: float = 1e-3):
        """Solve the ridge system and return (B, keep_idx).

        Shapes
        ------
        B        : [H, K_keep]
        keep_idx : [K_keep] (sorted ascending)
        """
        keep_idx = self._keep_indices(pruned_idx)
        K_keep = keep_idx.numel()
        if K_keep == 0:
            raise RuntimeError("GRAILCompensator: all channels pruned; B is undefined.")
        if self.sum_weight <= 0.0:
            raise RuntimeError(
                f"GRAILCompensator[{self.label or 'unnamed'}]: "
                "no calibration batches collected; did the hook fire?"
            )

        # Normalize to an average second moment so λ scaling is size-independent.
        G_avg = self.G / max(self.sum_weight, 1e-12)
        G_PP = G_avg.index_select(0, keep_idx).index_select(1, keep_idx)
        G_HP = G_avg.index_select(1, keep_idx)  # shape [H, K_keep]

        diag_mean = G_PP.diagonal().mean().clamp_min(1e-12)
        lam = float(alpha) * float(diag_mean.item())
        reg = torch.eye(K_keep, device=self.dev, dtype=self.accum_dtype) * lam

        # Solve (G_PP + λI) X = G_HP^T  =>  B = X^T   (shape [H, K_keep])
        try:
            B_t = torch.linalg.solve(G_PP + reg, G_HP.t())
        except RuntimeError:
            # Fallback: pseudo-inverse if the system is still singular.
            B_t = torch.linalg.pinv(G_PP + reg) @ G_HP.t()
        B = B_t.t().contiguous()
        return B, keep_idx

    # ------------------------------------------------------------------ #
    #  Weight write-back                                                   #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def apply_compensation(self, pruned_idx, alpha: float = 1e-3):
        """Compute B and overwrite ``self.layer.weight.data`` in place.

        The layer is left at its original [O, H] shape with zero columns on
        ``pruned_idx``; the kept columns already carry ``W_orig @ B``. A
        subsequent ``torch_pruning.prune_linear_in_channels(layer, pruned_idx)``
        slices away the zero columns and yields the compensated [O, K_keep]
        matrix without any extra bookkeeping.

        Returns
        -------
        keep_idx : LongTensor [K_keep]
        B        : Tensor [H, K_keep]
        """
        B, keep_idx = self.compute_B(pruned_idx, alpha=alpha)
        W_new = self.W_orig @ B  # [O, K_keep]

        compensated_full = torch.zeros_like(self.W_orig)
        compensated_full.index_copy_(1, keep_idx, W_new)

        self.layer.weight.data.copy_(
            compensated_full.to(self.layer.weight.data.dtype)
        )

        if self.label:
            n_pruned = self.H - keep_idx.numel()
            print(
                f"[GRAIL] {self.label}: compensated consumer weight "
                f"({self.O}x{self.H} -> effective {self.O}x{keep_idx.numel()}) "
                f"| pruned_in_channels={n_pruned} | α={alpha:.2e} | "
                f"sum_weight={self.sum_weight:.2f} | nsamples={self.nsamples:.0f}"
            )
        return keep_idx, B

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                          #
    # ------------------------------------------------------------------ #

    def free(self):
        self.G = None
        self.W_orig = None
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
#  Hook factory (per-layer / per-timestep driver)                             #
# --------------------------------------------------------------------------- #


@dataclass
class GRAILHookSpec:
    """Specification used by ``register_grail_hooks`` to attach compensators.

    Attributes
    ----------
    module : nn.Linear
        The consumer layer to attach the hook to.
    compensator : GRAILCompensator
        The compensator that will consume this layer's input activations.
    """

    module: nn.Linear
    compensator: GRAILCompensator


def _make_grail_hook(
    compensator: GRAILCompensator,
    timestep_weight,
    step_getter: Callable[[], int],
):
    """Build a forward_hook that accumulates Gram once per layer per timestep.

    The returned hook reads ``input[0]`` (the raw consumer input, unmodified
    by any other pruner hook) and calls ``compensator.add_batch`` with the
    timestep-aware weight ``timestep_weight[step]``.
    """
    has_weight = timestep_weight is not None

    def hook(module, inp, out):
        step = step_getter()
        w = 1.0
        if has_weight:
            if step < 0:
                step = 0
            if step >= len(timestep_weight):
                step = len(timestep_weight) - 1
            w = float(timestep_weight[step])
        compensator.add_batch(inp[0].data, weight=w)

    return hook


def register_grail_hooks(
    specs: Iterable[GRAILHookSpec],
    timestep_weight,
    step_getter: Callable[[], int],
) -> List:
    """Register GRAIL forward_hooks for each ``(module, compensator)`` pair.

    Parameters
    ----------
    specs : iterable of GRAILHookSpec
    timestep_weight : array-like or None
        Per-step scalar weights (same convention as the Wanda timestep
        weighting). ``None`` means uniform weight = 1.
    step_getter : callable
        Zero-arg function returning the current diffusion step index (e.g.
        a lambda that reads ``step_info["current"]``).

    Returns
    -------
    hooks : list of RemovableHandle
    """
    hooks = []
    for spec in specs:
        h = spec.module.register_forward_hook(
            _make_grail_hook(spec.compensator, timestep_weight, step_getter)
        )
        hooks.append(h)
    return hooks


# --------------------------------------------------------------------------- #
#  Higher-level orchestrator                                                   #
# --------------------------------------------------------------------------- #


@dataclass
class GRAILBinding:
    """One producer/selector target -> one or more consumer compensators.

    Used by pruning orchestrators (see ``prune.py``) to decouple the mapping
    between "what the selector scores" and "what GRAIL compensates".
    For most SD3 MMDiT target modules the producer and consumer are the
    same nn.Linear (we're scoring the in-channels of the consumer and then
    absorbing B into that consumer's weights). The exception is the joint
    attention case where a single pruned_idx is applied to two consumers
    (``attn.to_out.0`` and ``attn.to_add_out``).
    """

    consumer_compensators: List[GRAILCompensator] = field(default_factory=list)

    def add_consumer(self, consumer_layer: nn.Linear, label: Optional[str] = None,
                     accum_dtype: torch.dtype = torch.float32) -> GRAILCompensator:
        comp = GRAILCompensator(consumer_layer, accum_dtype=accum_dtype, label=label)
        self.consumer_compensators.append(comp)
        return comp

    def apply(self, pruned_idx, alpha: float = 1e-3):
        for comp in self.consumer_compensators:
            comp.apply_compensation(pruned_idx, alpha=alpha)

    def free(self):
        for comp in self.consumer_compensators:
            comp.free()
        self.consumer_compensators = []


# Default consumer mapping for SD3 MMDiT structured pruning targets.
# Maps a selector target (module name) to the consumer module names that
# GRAIL should compensate. The producer/selector target itself IS the main
# consumer in all cases here; for the joint-attention target we additionally
# compensate the paired text-stream projection.
DEFAULT_MMDIT_CONSUMERS = {
    "ff.net.2": ["ff.net.2"],
    "ff_context.net.2": ["ff_context.net.2"],
    "attn.to_out.0": ["attn.to_out.0", "attn.to_add_out"],
    # Unstructured / per-module targets that happen to also be "consumers" in
    # the GRAIL sense. The structured pipeline does not touch these directly,
    # but listing them keeps the mapping self-contained.
    "attn.to_add_out": ["attn.to_add_out"],
}


def build_grail_binding_for_target(
    block: nn.Module,
    target_module_name: str,
    label_prefix: str = "",
    consumer_map: Optional[dict] = None,
    accum_dtype: torch.dtype = torch.float32,
) -> GRAILBinding:
    """Create a GRAILBinding given a transformer block and the selector's
    target module name.

    The returned binding contains one GRAILCompensator per consumer layer
    (typically one, two for the joint-attention case). Use
    ``binding.consumer_compensators`` to retrieve the compensators and
    register hooks via :func:`register_grail_hooks`.
    """
    consumer_map = consumer_map or DEFAULT_MMDIT_CONSUMERS
    consumer_names = consumer_map.get(target_module_name, [target_module_name])

    binding = GRAILBinding()
    for cname in consumer_names:
        consumer = _resolve_module(block, cname)
        if consumer is None:
            # Silently skip missing consumers; makes the mapping safe across
            # slightly different block variants.
            continue
        label = f"{label_prefix}{cname}" if label_prefix else cname
        binding.add_consumer(consumer, label=label, accum_dtype=accum_dtype)
    return binding


def _resolve_module(root: nn.Module, dotted_name: str) -> Optional[nn.Module]:
    m = root
    for attr in dotted_name.split("."):
        if not hasattr(m, attr):
            return None
        m = getattr(m, attr)
    return m
