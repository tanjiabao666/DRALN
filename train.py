import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Tuple


@dataclass
class StepInfo:
    loss_total: float
    loss_cls: float
    loss_dom: float
    loss_rec: float
    src_acc: float
    dom_acc: float


@torch.no_grad()
def acc_from_probs(probs: torch.Tensor, y: torch.Tensor) -> float:
    # probs: softmax output
    pred = probs.argmax(dim=1)
    return (pred == y).float().mean().item()


def train_step_DRALN(
    model,
    optimizer,
    batch_src: Tuple[torch.Tensor, torch.Tensor],   # (x_s, y_s)
    batch_tgt: Tuple[torch.Tensor, ...],            # (x_t, ...)
    device: torch.device,
    lambda_dom: float = 1.0,
    lambda_rec: float = 0.05,
    alpha_dom: float = 1.0,
    beta_rec: float = 1.0,
    eps: float = 1e-8,
    grad_clip: float | None = None,
) -> StepInfo:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    x_s, y_s = batch_src
    x_t = batch_tgt[0]

    x_s = x_s.to(device)
    y_s = y_s.to(device)
    x_t = x_t.to(device)

    # 领域标签：source=0, target=1
    d_s = torch.zeros(x_s.size(0), dtype=torch.long, device=device)
    d_t = torch.ones(x_t.size(0), dtype=torch.long, device=device)

    # forward
    cls_s, dom_s, rec_s = model(x_s, lambda_dom=lambda_dom, lambda_rec=lambda_rec)
    _,     dom_t, rec_t = model(x_t, lambda_dom=lambda_dom, lambda_rec=lambda_rec)

    # -------- 1) 分类损失（源域）
    loss_cls = F.nll_loss(torch.log(cls_s.clamp_min(eps)), y_s)

    # -------- 2) 域损失（源域+目标域）
    loss_dom_s = F.nll_loss(torch.log(dom_s.clamp_min(eps)), d_s)
    loss_dom_t = F.nll_loss(torch.log(dom_t.clamp_min(eps)), d_t)
    loss_dom = 0.5 * (loss_dom_s + loss_dom_t)

    # -------- 3) 重构损失（源域+目标域）
    loss_rec_s = F.mse_loss(rec_s, x_s)
    loss_rec_t = F.mse_loss(rec_t, x_t)
    loss_rec = 0.5 * (loss_rec_s + loss_rec_t)

    # -------- 总损失
    loss_total = loss_cls + alpha_dom * loss_dom + beta_rec * loss_rec
    loss_total.backward()

    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))

    optimizer.step()

    # metrics
    with torch.no_grad():
        src_acc = acc_from_probs(cls_s, y_s)

        dom_probs = torch.cat([dom_s, dom_t], dim=0)
        dom_true = torch.cat([d_s, d_t], dim=0)
        dom_acc = acc_from_probs(dom_probs, dom_true)

    return StepInfo(
        loss_total=float(loss_total.item()),
        loss_cls=float(loss_cls.item()),
        loss_dom=float(loss_dom.item()),
        loss_rec=float(loss_rec.item()),
        src_acc=float(src_acc),
        dom_acc=float(dom_acc),
    )

