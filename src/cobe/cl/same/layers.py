"""SAME's adapted projection: LoRA experts with a router, spectral routing, curvature scaling, adaptive freezing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor, nn

from cobe.train.checkpointing import inside_checkpoint_recompute

TARGETS = ("gate_proj", "up_proj", "down_proj")
CARRY_MARKERS = ("cov_U_prev", "cov_S_prev", "importance", "cov_prev_valid")
COUNTERS = ("router_hook", "router_projected", "curvature_hook", "curvature_scaled", "covariance_refresh")


def expert_sum(
    x: Float[Tensor, "*batch d_in"], w: Float[Tensor, " experts"], a_weights: list[Tensor], b_weights: list[Tensor]
) -> tuple[Float[Tensor, "*batch d_out"], Float[Tensor, "*batch rank"]]:
    """PRISM's SAMELinearA then SAMELinearB, in their order: ``a = sum_i w_i A_i x``; ``out = sum_j w_j B_j a``."""
    a_out = F.linear(x, a_weights[0]) * w[0]
    for i in range(1, len(a_weights)):
        a_out = a_out + F.linear(x, a_weights[i]) * w[i]
    b_out = F.linear(a_out, b_weights[0]) * w[0]
    for j in range(1, len(b_weights)):
        b_out = b_out + F.linear(a_out, b_weights[j]) * w[j]
    return b_out, a_out


class MaskedRenorm(torch.autograd.Function):
    """PRISM ``_get_masked_routing``'s renormalisation ``y = (p * mask) / sum(p * mask)`` with an exact fp32 backward.
    """

    @staticmethod
    def forward(ctx: Any, p: Tensor, mask: Tensor, current: int | None = None) -> Tensor:
        """Masked renormalisation."""
        m = p * mask
        s = m.sum(dim=-1, keepdim=True)
        ctx.fallback = None
        if current is not None and bool((s == 0).any()):
            m = m.clone()
            m[..., current] = 1.0
            s = m.sum(dim=-1, keepdim=True)
            ctx.fallback = int(current)
        y = m / s
        ctx.save_for_backward(y, s, mask)
        return y

    @staticmethod
    def backward(ctx: Any, *grads: Tensor) -> tuple[Tensor, None, None]:
        """Exact gradient, 0 on the masked experts (and on the fallback expert, a constant in PRISM)."""
        (g,) = grads
        y, s, mask = ctx.saved_tensors
        gf, yf = g.float(), y.float()
        inner = gf - (gf * yf).sum(dim=-1, keepdim=True)
        gp = torch.where(mask.bool(), inner / s.float(), torch.zeros_like(inner))
        if ctx.fallback is not None:
            gp[..., ctx.fallback] = 0.0
        return gp.to(g.dtype), None, None


class SameExperts(torch.autograd.Function):
    """:func:`expert_sum` with a lean backward (the same forward values, operation for operation)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, w: Tensor, *weights: Tensor) -> Tensor:
        """Expert sum; ``weights`` = the A weights then the B weights."""
        n = w.shape[0]
        b_out, a_out = expert_sum(x, w, list(weights[:n]), list(weights[n:]))
        ctx.save_for_backward(x, a_out, w, *weights)
        ctx.n = n
        return b_out

    @staticmethod
    def backward(ctx: Any, *grads: Tensor) -> tuple[Tensor, ...]:
        """Gradients of x, w and every A / B weight."""
        (gb,) = grads
        x, a_out, w, *weights = ctx.saved_tensors
        n = ctx.n
        a_weights, b_weights = weights[:n], weights[n:]
        gb2, a2, x2 = gb.reshape(-1, gb.shape[-1]), a_out.reshape(-1, a_out.shape[-1]), x.reshape(-1, x.shape[-1])
        gw = torch.zeros(n, dtype=torch.float32, device=w.device)
        m_ba = gb2.t() @ a2
        m_baf = m_ba.float()
        g_a = torch.zeros_like(a_out)
        g_b_list = []
        for j in range(n):
            g_b_list.append(m_ba * w[j])
            g_a = g_a + (gb @ b_weights[j]) * w[j]
            gw[j] += (m_baf * b_weights[j].float()).sum()
        ga2 = g_a.reshape(-1, g_a.shape[-1])
        n_ax = ga2.t() @ x2
        n_axf = n_ax.float()
        g_a_list = []
        gx = torch.zeros_like(x)
        for i in range(n):
            g_a_list.append(n_ax * w[i])
            gx = gx + (g_a @ a_weights[i]) * w[i]
            gw[i] += (n_axf * a_weights[i].float()).sum()
        return (gx, gw.to(w.dtype), *g_a_list, *g_b_list)


class SameLinear(nn.Module):
    """One FFN projection with SAME's experts and router (PRISM's SAMELinear + SAMELinearA/B + SAMEExpert)."""

    def __init__(
        self,
        base: nn.Linear,
        layer_id: int,
        *,
        r: int,
        alpha: float,
        expert_num: int,
        cur_task: int,
        tau_score: float,
        curvature_mu: float,
        window_size: int,
        max_components: int,
        cumulative_energy_ratio: float,
    ) -> None:
        super().__init__()
        if r % expert_num:
            msg = f"rank {r} is not divisible by {expert_num} experts"
            raise ValueError(msg)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features, self.out_features = base.in_features, base.out_features
        self.layer_id, self.r, self.expert_num = int(layer_id), int(r), int(expert_num)
        self.scaling = float(alpha) / int(r)
        self.cur_task = int(cur_task)
        self.tau_score, self.curvature_mu, self.window_size = float(tau_score), float(curvature_mu), int(window_size)
        self.max_components, self.cumulative_energy_ratio = int(max_components), float(cumulative_energy_ratio)
        dev = base.weight.device
        sub = self.r // self.expert_num
        self.lora_A = nn.ParameterList(
            [nn.Parameter(torch.empty(sub, self.in_features, device=dev)) for _ in range(self.expert_num)]
        )
        self.lora_B = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.out_features, sub, device=dev)) for _ in range(self.expert_num)]
        )
        router = nn.Linear(self.in_features, self.expert_num, bias=False, device=dev)
        self.lora_router = nn.Parameter(router.weight.detach().clone().float())
        for a in self.lora_A:
            nn.init.normal_(a, mean=0.0, std=0.01)
        k = self.max_components
        self.cov_U: Tensor
        self.cov_S: Tensor
        self.cov_alpha: Tensor
        self.cov_U_prev: Tensor
        self.cov_S_prev: Tensor
        self.cov_prev_valid: Tensor
        self.utilization: Tensor
        self.importance: Tensor
        self.expert_masks: Tensor
        self.register_buffer("cov_U", torch.zeros(self.in_features, k, device=dev))
        self.register_buffer("cov_S", torch.zeros(k, device=dev))
        self.register_buffer("cov_alpha", torch.tensor(0.0, device=dev))
        self.register_buffer("cov_U_prev", torch.zeros(self.in_features, k, device=dev))
        self.register_buffer("cov_S_prev", torch.zeros(k, device=dev))
        self.register_buffer("cov_prev_valid", torch.tensor(False, device=dev))
        self.register_buffer("utilization", torch.ones(self.expert_num, device=dev) / self.expert_num)
        self.register_buffer("importance", torch.ones(self.expert_num, device=dev) / self.expert_num)
        self.register_buffer("expert_masks", torch.ones(self.expert_num, device=dev))
        self.router: Tensor | None = torch.ones(self.expert_num)
        self.current_step, self.start_step, self.all_frozen, self.router_scaling_factor = 0, 10, False, 0.2
        self.active = True
        self.counts: dict[str, int] = dict.fromkeys(COUNTERS, 0)
        self._last_final_routing: Tensor | None = None
        self._register_hooks()

    def forward(self, x: Float[Tensor, "*batch d_in"]) -> Float[Tensor, "*batch d_out"]:
        """Base projection plus the routed expert sum (training: masked mean routing; eval: prior-weighted top-2)."""
        if not self.active:
            out: Tensor = self.base(x)
            return out
        base_result = self.base(x)
        previous_dtype = x.dtype
        if self.training:
            cdt = torch.bfloat16 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype
        else:
            cdt = self.lora_router.dtype
        x = x.to(cdt)
        recompute = inside_checkpoint_recompute()
        x_flat = x.reshape(-1, x.size(-1))
        router_w = self.lora_router.to(cdt)
        if self.training:
            if not recompute:
                self._update_router_covariance(x_flat)
            g_phi = F.softmax(F.linear(x_flat, router_w), dim=-1).to(dtype=cdt)
            g_phi_mean = g_phi.mean(dim=0).to(dtype=cdt)
            final_routing = self._get_masked_routing(g_phi_mean).to(dtype=cdt)
            if not recompute:
                self._last_final_routing = final_routing.detach()
        else:
            g_phi = F.softmax(F.linear(x_flat, router_w) / self.expert_num, dim=-1)
            g_phi_mean = g_phi.mean(dim=0)
            if self.router is None:
                msg = "SAME: no task prior for this call (the model's generate must run its generate hooks)"
                raise RuntimeError(msg)
            final_routing = self._apply_topk_sparsification(g_phi_mean, self.router, k=2).to(dtype=cdt)
        weights = [a.to(cdt) for a in self.lora_A] + [b.to(cdt) for b in self.lora_B]
        if torch.is_grad_enabled():
            expert_out = SameExperts.apply(x, final_routing.to(cdt), *weights)
        else:
            expert_out = expert_sum(x, final_routing.to(cdt), weights[: self.expert_num], weights[self.expert_num :])[0]
        result: Tensor = (base_result + expert_out * self.scaling).to(previous_dtype)
        if self.training and not recompute:
            self.current_step += 1
            with torch.no_grad():
                self._update_activation_metrics(g_phi, x_flat)
                if not self.all_frozen:
                    self._apply_adaptive_freezing()
        return result

    def _register_hooks(self) -> None:
        self.lora_router.register_hook(self._spectral_aware_router_hook)
        for expert_id, a in enumerate(self.lora_A):
            a.register_hook(self._make_curvature_hook(expert_id))

    def _spectral_aware_router_hook(self, grad: Tensor) -> Tensor:
        """PRISM ``_spectral_aware_router_hook`` on the router's weight gradient ``[E, d_in]``."""
        self.counts["router_hook"] += 1
        if not self.training or self.current_step < self.start_step:
            return grad
        self.counts["router_projected"] += 1
        u, s = self.cov_U.to(grad.device), self.cov_S.to(grad.device)
        energy = s**2
        total_energy = energy.sum()
        if total_energy == 0:
            msg = "SAME: spectral router hook with an empty covariance (PRISM assert(0))"
            raise AssertionError(msg)
        ratio = torch.cumsum(energy, dim=0) / total_energy
        k = min(int((ratio <= self.cumulative_energy_ratio).sum().item()) + 1, len(s))
        v = u[:, :k].to(grad.dtype)
        grad_parallel = grad @ v @ v.t()
        s_smooth = torch.zeros_like(s[:k])
        for i in range(k):
            start = max(0, i - self.window_size + 1)
            s_smooth[i] = s[start : i + 1].mean()
        scaling = 1.0 / (s_smooth + 1e-6)
        scaling = torch.clamp(
            scaling / scaling.max(), min=1.0 - self.router_scaling_factor, max=1.0 + self.router_scaling_factor
        ).to(grad.dtype)
        grad_parallel_scaled = ((grad_parallel @ v) * scaling.unsqueeze(0)) @ v.t()
        out: Tensor = grad_parallel_scaled + (grad - grad_parallel)
        return out

    def _make_curvature_hook(self, expert_id: int) -> Callable[[Tensor], Tensor]:
        def hook(grad: Tensor) -> Tensor:
            """PRISM ``_make_curvature_hook`` on an A expert's weight gradient ``[r/E, d_in]``."""
            self.counts["curvature_hook"] += 1
            if not self.training or self.cur_task == 0:
                return grad
            if not bool(self.cov_prev_valid.item()):
                e = (self.cov_S_prev.float() ** 2).sum()
                if bool((e > 1e-12).item()) or bool((self.cov_U_prev.abs().sum() > 1e-6).item()):
                    msg = (
                        f"SAME: cov_prev_valid False but cov_*_prev carry data (layer {self.layer_id}, expert "
                        f"{expert_id}); checkpoint state inconsistent"
                    )
                    raise AssertionError(msg)
                return grad
            s_prev = self.cov_S_prev.to(grad.device)
            energy = s_prev**2
            total_energy = energy.sum()
            if total_energy < 1e-10:
                msg = "SAME: curvature hook with an empty previous covariance (PRISM assert(0))"
                raise AssertionError(msg)
            ratio = torch.cumsum(energy, dim=0) / (total_energy + 1e-10)
            k = max(1, min(int((ratio <= self.cumulative_energy_ratio).sum().item()) + 1, len(s_prev)))
            mu = self.curvature_mu
            inv_s = (1.0 / (s_prev[:k] + mu)).to(grad.dtype)
            u_prev = self.cov_U_prev.to(grad.device).to(grad.dtype)
            self.counts["curvature_scaled"] += 1
            grad_t = grad.t()
            u_k = u_prev[:, :k]
            proj_parallel = u_k @ (torch.diag(inv_s) @ (u_k.t() @ grad_t))
            proj_perp = grad_t - u_k @ (u_k.t() @ grad_t)
            out: Tensor = (proj_parallel + proj_perp * (1.0 / mu)).t()
            return out

        return hook

    def _apply_topk_sparsification(self, router_probs: Tensor, router: Tensor, k: int = 2) -> Tensor:
        probs = router_probs * router.to(router_probs.device)
        probs = probs / (probs.sum() + 1e-8)
        if k < self.expert_num:
            _, topk_idx = torch.topk(probs, k)
            final = torch.zeros_like(probs)
            final[topk_idx] = probs[topk_idx]
            return final / (final.sum() + 1e-8)
        return probs

    def _get_masked_routing(self, routing_probs: Tensor) -> Tensor:
        masks = self.expert_masks.to(device=routing_probs.device, dtype=routing_probs.dtype)
        out: Tensor = MaskedRenorm.apply(routing_probs, masks, min(self.cur_task, self.expert_num - 1))
        return out

    @torch.no_grad()
    def _update_router_covariance(self, x_flat: Tensor) -> None:
        """PRISM ``_update_router_covariance``: a randomised range finder of the call's centred tokens."""
        batch_size = x_flat.size(0)
        if self.cov_alpha == 0 or self.current_step % 20 == 0:
            d = x_flat.size(-1)
            k = min(self.max_components, d)
            x_centered = x_flat - x_flat.mean(dim=0, keepdim=True)
            original_dtype = x_flat.dtype
            comp = torch.float32 if original_dtype in (torch.bfloat16, torch.float16) else original_dtype
            self.counts["covariance_refresh"] += 1
            q = torch.randn(d, k, device=x_flat.device, dtype=comp)
            xc = x_centered.to(comp)
            y = xc.t() @ (xc @ q)
            u_approx, _ = torch.linalg.qr(y, mode="reduced")
            u_approx = u_approx.to(original_dtype)
            proj_x = x_centered @ u_approx
            s_approx = torch.sqrt(torch.sum(proj_x**2, dim=0) / (batch_size - 1 + 1e-8)).to(original_dtype)
            self.cov_U = u_approx
            self.cov_S = s_approx
        self.cov_alpha = self.cov_alpha + batch_size

    @torch.no_grad()
    def _update_activation_metrics(self, routing_probs: Tensor, x_flat: Tensor) -> None:
        util = self.utilization.to(x_flat.device)
        udt = util.dtype
        new_util = 0.95 * util + 0.05 * routing_probs.mean(dim=0).to(device=x_flat.device, dtype=udt)
        self.utilization = new_util.detach()
        input_energy = torch.norm(x_flat, dim=1, keepdim=True) ** 2
        weighted = routing_probs.to(dtype=udt) * input_energy.to(dtype=udt)
        importance = self.importance.to(device=x_flat.device, dtype=udt)
        self.importance = (0.95 * importance + 0.05 * weighted.mean(dim=0)).detach()

    @torch.no_grad()
    def _apply_adaptive_freezing(self) -> None:
        scores = self._compute_activation_scores()
        current = min(self.cur_task, self.expert_num - 1)
        masks = torch.ones(self.expert_num, device=scores.device, dtype=scores.dtype)
        low = scores < self.tau_score
        low[current] = False
        masks[low] = 0.0
        others = torch.ones(self.expert_num, dtype=torch.bool, device=scores.device)
        others[current] = False
        if low[others].all():
            self.all_frozen = True
        self.expert_masks = masks.detach()

    def _compute_activation_scores(self) -> Tensor:
        def normalize(t: Tensor) -> Tensor:
            if t.max() == t.min():
                return torch.zeros_like(t)
            return (t - t.min()) / (t.max() - t.min() + 1e-8)

        return normalize(self.utilization) - normalize(self.importance.to(self.utilization.device))

    @torch.no_grad()
    def save_task_covariance_snapshot(self) -> None:
        """End of a task: copy the current covariance (its non-zero components) into the "previous" slot."""
        u_curr, s_curr = self.cov_U.clone(), self.cov_S.clone()
        k = int((s_curr > 1e-10).sum().item())
        if k > 0:
            u_prev = torch.zeros_like(self.cov_U_prev)
            s_prev = torch.zeros_like(self.cov_S_prev)
            u_prev[:, :k] = u_curr[:, :k].to(u_prev.dtype)
            s_prev[:k] = s_curr[:k].to(s_prev.dtype)
            self.cov_U_prev, self.cov_S_prev = u_prev, s_prev
            self.cov_prev_valid = torch.tensor(True, device=self.cov_prev_valid.device)
        else:
            self.cov_prev_valid = torch.tensor(False, device=self.cov_prev_valid.device)

    def trainable(self) -> list[nn.Parameter]:
        """The trained parameters: every A, every B, then the router."""
        return [*self.lora_A, *self.lora_B, self.lora_router]

    @property
    def last_routing(self) -> Tensor | None:
        """The last training forward's routing vector (diagnostics)."""
        return self._last_final_routing
