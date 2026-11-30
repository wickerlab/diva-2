import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def witches_brew_optimize(
    victim_model,
    clean_images,
    clean_labels,
    target_image,
    target_label,
    epsilon=0.28,
    steps=90,
    lr=0.04,
    head_module=None,
):
    """
    Optimizes base images so their gradients match the gradient of target image(s).
    Uses Signed-PGD with cosine LR decay bounded by an L-infinity epsilon norm.
    """
    device = next(victim_model.parameters()).device
    clean_images = clean_images.to(device)
    clean_labels = clean_labels.to(device)

    victim_model.eval()
    criterion = nn.CrossEntropyLoss()
    grad_params = list(head_module.parameters() if head_module is not None else victim_model.parameters())

    # 1. Compute the Target Gradient (supports single [C,H,W] or batch [T,C,H,W])
    if target_image.dim() == 3:
        target_batch = target_image.unsqueeze(0).to(device)
    else:
        target_batch = target_image.to(device)
    if target_label.dim() == 0:
        target_labels = target_label.repeat(target_batch.shape[0]).to(device)
    else:
        target_labels = target_label.to(device)

    target_loss = criterion(victim_model(target_batch), target_labels)
    target_grad = torch.autograd.grad(target_loss, grad_params)
    target_grad_vec = torch.cat([g.flatten() for g in target_grad]).detach()

    # Initialize poison images as a copy of clean base images
    poison_images = clean_images.clone().detach().to(device)
    min_lr = min(0.004, lr * 0.1)

    for step in range(steps):
        poison_images.requires_grad_()

        # 2. Compute the Poison Gradient (Requires create_graph=True for 2nd order derivative)
        poison_loss = criterion(victim_model(poison_images), clean_labels)
        poison_grad = torch.autograd.grad(poison_loss, grad_params, create_graph=True)
        poison_grad_vec = torch.cat([g.flatten() for g in poison_grad])

        # 3. Compute Cosine Similarity between the two gradients
        cos_sim = F.cosine_similarity(target_grad_vec, poison_grad_vec, dim=0)
        match_loss = 1.0 - cos_sim

        # 4. Backpropagate matching loss to image pixels
        victim_model.zero_grad()
        match_loss.backward()

        lr_cur = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps))) + min_lr
        with torch.no_grad():
            poison_images.data = poison_images.data - lr_cur * poison_images.grad.sign()
            delta = torch.clamp(poison_images.data - clean_images, min=-epsilon, max=epsilon)
            poison_images.data = clean_images + delta
            poison_images.grad.zero_()

    return poison_images.detach()