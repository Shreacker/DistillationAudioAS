import numpy as np
import math
import torch
from torch import nn
from torch.nn import functional as F

def _importance_weight(
        teacher_logits: torch.Tensor,
        gamma: float=1.,
        T: float=1.,
        eps: float=1e-8
):
    p = F.softmax(teacher_logits.detach() / T, dim=-1)
    entropy = -(p * torch.log(p.clamp_min(eps))).sum(dim=-1)
    confidence = 1.0 - entropy/math.log(p.size(-1))

    return confidence.clamp(0.0, 1.0) ** gamma

class ClassroomLoss(nn.Module):
    def __init__(
            self,
            weight: torch.Tensor | None = None,
            label_smoothing: float=0.0,
            eps: float=1e-8,
            ce_floor: float=0.3
    ):
        super().__init__()
        self.register_buffer('weight', weight)
        self.label_smoothing = label_smoothing
        self.eps = eps
        self.ce_floor = ce_floor

    def forward(
            self,
            student_logits: torch.Tensor,
            target: torch.Tensor,
            teacher_logits: torch.Tensor,
            classroom_probs: torch.Tensor | None = None,
            T: float=1.0,
            T_c: float | None = None,
            alpha: float=0.0,
            beta: float=0.0,
            lambda_: float=0.0,
            gamma: float=1.0,
    ) -> torch.Tensor:

        w = _importance_weight(teacher_logits, gamma, T)
        T_c = T if T_c is None else T_c
        w = w * (teacher_logits.argmax(dim=-1) == target).float() # w = 0 whenever teacher disagrees with the label

        if self.weight is not None:
            cw = self.weight[target]
            cw = cw / cw.mean()
        else:
            cw = torch.ones_like(w)

        # Base CE
        ce = F.cross_entropy(
            student_logits, target,
            weight=self.weight,
            reduction='none',
            label_smoothing=self.label_smoothing
        )
        loss = ((1.0 - w).clamp_min(self.ce_floor) * ce).mean()
        parts = [loss.detach(), loss.new_zeros(()), loss.new_zeros(()), loss.new_zeros(())]

        # Teacher KD
        if alpha > 0:
            log_ps = F.log_softmax(student_logits / T, dim=-1)
            p_t = F.softmax(teacher_logits.detach() / T, dim=-1)
            rco = F.kl_div(log_ps, p_t, reduction='none').sum(dim=-1)
            term = alpha * T**2 * (cw * w * rco).mean()
            parts[1] = term.detach()
            loss = loss + term

        # Student KL
        if beta > 0 and classroom_probs is not None:
            log_ps_c = F.log_softmax(student_logits / T_c, dim=-1)
            p_c = F.softmax(torch.log(classroom_probs.clamp_min(self.eps)) / T_c, dim=-1)
            kl = F.kl_div(log_ps_c, p_c, reduction='none').sum(dim=-1)
            p_true = classroom_probs.gather(1, target.view(-1, 1)).squeeze(1)
            gate = (classroom_probs.argmax(dim=-1) == target).float() * p_true
            term = beta * T_c**2 * (cw * gate * kl).mean()
            parts[2] = term.detach()
            loss = loss + term

        # Penalty
        if lambda_ > 0 and classroom_probs is not None:
            p_i = F.softmax(student_logits, dim=-1)[:, 1]
            p_bar = classroom_probs[:, 1].detach()
            ens_err = p_bar - target.float()
            term = lambda_ * (cw * (p_i - p_bar) * ens_err).mean()
            parts[3] = term.detach()
            loss = loss + term

        self.last_parts = torch.stack(parts)
        return loss

class ClassroomCache:
    def __init__(self, n_students: int, n_samples: int, n_classes: int=2):
        self.n = n_students
        self.probs = torch.zeros(n_students, n_samples, n_classes)
        self.filled = [False] * n_students

    @torch.no_grad()
    def update(self, s: int, idx: torch.Tensor, student_logits: torch.Tensor):
        self.probs[s, idx.cpu()] = F.softmax(student_logits.detach(), dim=-1).cpu()

    def mark_filled(self, s: int):
        self.filled[s] = True

    def get(self, s: int, idx: torch.Tensor, device, ens_weight=None):
        others = [j for j in range(self.n) if j != s and self.filled[j]]
        if not others:
            return None

        if ens_weight is None:
            w = torch.ones(len(others))
        else:
            w = torch.as_tensor([ens_weight[j] for j in others], dtype=torch.float32)

        w = w / w.sum()
        classroom = torch.tensordot(w, self.probs[others][:, idx.cpu()], dims=1)

        return classroom.to(device)
