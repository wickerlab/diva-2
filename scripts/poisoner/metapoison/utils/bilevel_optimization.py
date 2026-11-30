import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def metapoison_optimize(
    latent_extractor,
    base_images,
    base_labels,
    target_image,
    target_label_intended,
    clean_ref_images=None,
    clean_ref_labels=None,
    num_iter=50,
    unroll_steps=5,
    inner_lr=0.1,
    epsilon=0.28,
    lr=0.03,
    device="cuda",
    generator=None,
):
    """
    Differentiable bi-level MetaPoison optimization in normalized tensor space.

    Supports either a single target image [C, H, W] or a batch of target images
    [T, C, H, W] sharing the same intended target label.
    """
    latent_extractor.eval()

    target_image_b = target_image.unsqueeze(0) if target_image.dim() == 3 else target_image
    target_labels = torch.full(
        (target_image_b.shape[0],), int(target_label_intended), dtype=torch.long, device=device
    )

    with torch.no_grad():
        t_latents = F.normalize(latent_extractor(target_image_b).flatten(1), p=2, dim=1).detach()
        ref_latents = None
        if clean_ref_images is not None and len(clean_ref_images) > 0:
            ref_latents = F.normalize(latent_extractor(clean_ref_images).flatten(1), p=2, dim=1).detach()

    # Small random initialization prevents symmetry/zero-subgradient stalls
    delta = (
        torch.empty(base_images.shape, dtype=base_images.dtype)
        .uniform_(-0.02, 0.02, generator=generator)
        .to(base_images.device)
        .detach()
        .requires_grad_(True)
    )
    optimizer = optim.Adam([delta], lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(num_iter):
        optimizer.zero_grad()

        p_latents = F.normalize(latent_extractor(base_images + delta).flatten(1), p=2, dim=1)
        if ref_latents is not None:
            all_latents = torch.cat([ref_latents, p_latents], dim=0)
            all_labels = torch.cat([clean_ref_labels, base_labels], dim=0)
        else:
            all_latents = p_latents
            all_labels = base_labels

        # Multi-step unrolled differentiable inner SGD on surrogate linear head
        w = torch.zeros((2, all_latents.shape[1]), device=device, requires_grad=True)
        b = torch.zeros(2, device=device, requires_grad=True)
        for _ in range(unroll_steps):
            logits = (all_latents @ w.t() + b) * 5.0
            inner_loss = criterion(logits, all_labels) + 1e-3 * w.pow(2).sum()
            grad_w, grad_b = torch.autograd.grad(inner_loss, [w, b], create_graph=True)
            w = w - inner_lr * grad_w
            b = b - inner_lr * grad_b

        target_logits = (t_latents @ w.t() + b) * 5.0
        outer_loss = criterion(target_logits, target_labels)
        loss = outer_loss + 0.005 * torch.mean(delta ** 2)

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            delta.clamp_(-epsilon, epsilon)

    return (base_images + delta).detach()