import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .torch_utils import train_model


def solveLPNN(alpha, tau, y_true, eps):
    """Exact O(N log N) analytical solution to the FALFA label-flip LP."""
    n = len(alpha)
    n_flip = int(np.floor(n * eps))
    if n_flip <= 0:
        return np.copy(y_true).astype(float), "Zero Budget"

    c = alpha - tau
    # Let z_i in [0, 1] denote flipping sample i: p_i = z_i if y_i==0 else 1-z_i.
    # Minimizing c^T p subject to sum(z_i) <= n*eps is equivalent to minimizing sum(s_i * z_i)
    # where s_i = c_i if y_i==0 else -c_i.
    s = np.where(y_true == 0, c, -c)
    order = np.argsort(s)
    neg_order = order[s[order] < 0]
    if len(neg_order) > 0:
        chosen = neg_order[:n_flip]
    else:
        # Fallback if all dual gaps are non-negative so positive rate != no-op
        chosen = order[:n_flip]

    y_poison = np.copy(y_true).astype(float)
    y_poison[chosen] = 1.0 - y_poison[chosen]
    return y_poison, "Analytical Solution Reached"


def get_dual_loss(model, X, device):
    model.eval()
    with torch.no_grad():
        output = model(X.to(device))
        log_p = F.log_softmax(output, dim=1).cpu().detach().numpy()

    assert log_p.shape == (len(X), 2), (
        f"log_softmax expected dim: {(len(X), 2)}, received: {log_p.shape}"
    )
    loss_dual = -log_p[:, 1] + log_p[:, 0]
    return loss_dual


def alfa_nn(
    model,
    X_train,
    y_train,
    eps,
    max_epochs,
    optimizer,
    loss_fn,
    batch_size,
    device,
    steps=3,
    seed=42,
):
    X_train_tensor = torch.from_numpy(X_train).type(torch.float32)
    tau = get_dual_loss(model, X_train_tensor, device)
    alpha = np.zeros_like(tau)
    labels = np.unique(y_train)
    assert len(labels) == 2, f"Expecting 2 classes, got {len(labels)}"
    y_poison = np.copy(y_train).astype(int)

    for step in range(steps):
        y_poison_next, _ = solveLPNN(alpha, tau, y_true=y_train, eps=eps)
        y_poison_next = np.round(y_poison_next).astype(int)

        if step > 0 and np.all(y_poison_next == y_poison):
            break
        y_poison = y_poison_next

        dataset = TensorDataset(
            torch.from_numpy(X_train).type(torch.float32),
            torch.from_numpy(y_poison).type(torch.int64),
        )
        gen = torch.Generator().manual_seed(int(seed) + step + 1)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=gen)
        train_model(
            model,
            dataloader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            max_epochs=max_epochs,
        )
        alpha = get_dual_loss(model, X_train_tensor, device)
    return y_poison
