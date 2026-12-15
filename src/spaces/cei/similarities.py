"""Functional-representation similarities (chamfer variants).

Ported from DiffuCE (diffuce/cei/similarities.py).
"""

import torch


def chamfer_distance(x, y):
    """Vanilla Chamfer Distance. x: [B, N, D], y: [B, M, D]."""
    x = x[:, :, None, :].repeat(1, 1, y.size(1), 1)  # [B, N, M, D]
    y = y[:, None, :, :].repeat(1, x.size(1), 1, 1)  # [B, N, M, D]
    dis = torch.norm(torch.add(x, -y), 2, dim=3)     # [B, N, M]
    dis_xy = torch.mean(torch.min(dis, dim=2)[0], dim=-1)
    dis_yx = torch.mean(torch.min(dis, dim=1)[0], dim=-1)
    return dis_xy + dis_yx


def directional_chamfer_distance(x, y, dir_wts=0.1):
    """Directional Chamfer Distance over (pos[:3], normal[3:]). x: [B,N,6], y: [B,M,6]."""
    x_pos, y_pos = x[:, :, :3], y[:, :, :3]
    x_normal, y_normal = x[:, :, 3:], y[:, :, 3:]

    x_pos = x_pos[:, :, None, :].repeat(1, 1, y_pos.size(1), 1)
    y_pos = y_pos[:, None, :, :].repeat(1, x_pos.size(1), 1, 1)
    dis_pos = torch.norm(torch.add(x_pos, -y_pos), 2, dim=3)

    x_normal = x_normal[:, :, None, :].repeat(1, 1, y_normal.size(1), 1)
    y_normal = y_normal[:, None, :, :].repeat(1, x_normal.size(1), 1, 1)
    cos = torch.sum(x_normal * y_normal, dim=3)

    dis = dis_pos - dir_wts * cos
    dis_xy = torch.mean(torch.min(dis, dim=2)[0], dim=-1)
    dis_yx = torch.mean(torch.min(dis, dim=1)[0], dim=-1)
    return dis_xy + dis_yx


def grouped_directional_chamfer_distance(x, y, x_groups, y_groups, dir_wts=0.1,
                                         return_assignment=False, fixed=False):
    """Directional chamfer computed WITHIN matched contact groups.

    The pooled :func:`directional_chamfer_distance` minimises every target
    point's distance to the *whole* source cloud, which is ambiguous whenever the
    two embodiments have different numbers of contact regions. Retargeting a
    2-jaw gripper onto a 4-finger hand is the case that matters here: the source
    is two small opposed pads, so all four fingertips are pulled into two
    patches, and nothing in the cost says which finger belongs to which pad. The
    optimiser then picks whatever is geometrically cheapest -- on the LEAP hand
    the index is the finger nearest the thumb, so index+thumb take the two pads
    and the middle and ring fingers trail, measured 102 mm from the index while
    the index sat 49 mm from the thumb.

    Declaring groups removes the ambiguity: ``{thumb} <-> one pad`` and
    ``{index, middle, ring} <-> the other pad`` means the three fingers can only
    ever be scored against a single pad, so they converge together and the index
    cannot be recruited to the thumb's side.

    ``x_groups`` / ``y_groups`` are lists of index tensors selecting each group's
    points out of ``x`` / ``y``. The two lists must be the same length: the group
    match is a **bijection**, resolved by trying every permutation and keeping
    the cheapest. Which pad each group takes is therefore chosen by the data, not
    hardcoded, so the result cannot come out mirrored -- and the decision is made
    on the cost summed over the whole batch, so every frame in a slice uses the
    same assignment instead of flip-flopping frame to frame.

    ``fixed=True`` skips the search: target group j is matched to source group j.
    That is for a correspondence stated by the caller (``configs/cei/pairs/``),
    e.g. thumb to thumb between two hands, where the cheapest pairing is not
    necessarily the intended one.

    x: [B, N, 6]   y: [B, M, 6]   ->  [B]  (plus the chosen permutation if
    ``return_assignment``).
    """
    import itertools

    if len(x_groups) != len(y_groups):
        raise ValueError(
            f"contact groups must correspond one-to-one: source has {len(x_groups)} "
            f"group(s), target has {len(y_groups)}. Declare the same number in each "
            f"embodiment's contact_groups.json.")

    best, best_perm = None, None
    perms = ([tuple(range(len(x_groups)))] if fixed
             else itertools.permutations(range(len(x_groups))))
    for perm in perms:
        # perm[j] = which SOURCE group target group j is matched to.
        total = None
        for j, i in enumerate(perm):
            d = directional_chamfer_distance(x[:, x_groups[i], :], y[:, y_groups[j], :],
                                             dir_wts=dir_wts)
            total = d if total is None else total + d
        if best is None or float(total.sum()) < float(best.sum()):
            best, best_perm = total, perm
    return (best, best_perm) if return_assignment else best


def link_group_indices(model, groups: dict) -> "tuple[list, list[str]]":
    """Map declared link groups to point indices into a model's functional rep.

    ``get_contact_candidates`` concatenates each link's points in ``model.mesh``
    iteration order, so the index of a link's block is the running total of the
    contact points of the links before it. Returns ``(index_tensors, names)`` in
    a stable (sorted-by-name) group order.

    A link named in ``groups`` that carries no contact points is an error rather
    than an empty group: it means the group file and the contact-point file
    disagree, which would silently drop a finger from the matching.
    """
    import torch

    spans, off = {}, 0
    for link_name in model.mesh:
        n = int(model.mesh[link_name]["contact_candidates"].shape[0])
        if n:
            spans[link_name] = (off, off + n)
            off += n

    names, out = sorted(groups), []
    for g in names:
        idx = []
        for link in groups[g]:
            if link not in spans:
                raise ValueError(
                    f"contact group {g!r} names link {link!r}, which has no contact "
                    f"points in this model (links with points: {sorted(spans)}).")
            a, b = spans[link]
            idx.extend(range(a, b))
        if not idx:
            raise ValueError(f"contact group {g!r} is empty.")
        out.append(torch.as_tensor(idx, dtype=torch.long, device=model.device))
    return out, names


def directional_emd(x, y, dir_wts=0.1, eps=0.01, n_iters=50, n_iters_warm=None,
                    log_u_init=None, log_v_init=None, return_potentials=False):
    """Directional Earth Mover's Distance over (pos[:3], normal[3:]).

    Same directional cost as ``directional_chamfer_distance`` (``dis_pos -
    dir_wts * cos(n_x, n_y)``), but the assignment between source and target
    points is the **optimal-transport plan** (bijective / one-to-one at the
    limit ε → 0), not nearest-neighbor. Solved via a log-space Sinkhorn
    iteration so gradients flow through the transport plan.

    * ``eps`` — entropic regularization strength. Smaller → closer to exact
      EMD but slower convergence and stiffer gradients. Typical values
      ``0.005 – 0.05`` for point clouds in metres.
    * ``n_iters`` — Sinkhorn iterations for a COLD start.
    * ``n_iters_warm`` — Sinkhorn iterations when warm-started from provided
      potentials (defaults to ``n_iters`` if None). Between consecutive SGD
      steps the clouds barely move, so the previous fixed-point potentials
      are a near-optimal init and far fewer iterations converge.
    * ``log_u_init`` / ``log_v_init`` — cached log-potentials from a previous
      call. Used (detached) as the Sinkhorn init when their shapes match the
      current problem; otherwise a cold start is used automatically (e.g. when
      the batch size changes between CEM sampling and SGD).
    * ``return_potentials`` — also return the (detached) final ``log_u``,
      ``log_v`` so the caller can warm-start the next call.

    Handles unequal cardinalities via uniform marginals (each of the ``N``
    source pts gets mass ``1/N``, each of the ``M`` target pts gets ``1/M``).

    x: [B, N, 6]   y: [B, M, 6]      returns [B] EMD per batch (plus potentials
    if ``return_potentials``).
    """
    x_pos, x_normal = x[:, :, :3], x[:, :, 3:]
    y_pos, y_normal = y[:, :, :3], y[:, :, 3:]
    # (B, N, M) cost matrix — same formula as directional_chamfer.
    dis_pos = torch.cdist(x_pos, y_pos, p=2.0)
    cos = torch.einsum("bni,bmi->bnm", x_normal, y_normal)
    C = dis_pos - dir_wts * cos

    B, N, M = C.shape
    dev, dtype = C.device, C.dtype
    log_a = torch.full((B, N), -torch.tensor(float(N)).log(), device=dev, dtype=dtype)
    log_b = torch.full((B, M), -torch.tensor(float(M)).log(), device=dev, dtype=dtype)
    # Sinkhorn in log-space: iteratively project log-transport onto the two
    # marginal simplices. -C/eps is the log-kernel.
    K = -C / eps
    warm = (log_u_init is not None and log_v_init is not None
            and tuple(log_u_init.shape) == (B, N)
            and tuple(log_v_init.shape) == (B, M))
    if warm:
        log_u = log_u_init.detach()
        log_v = log_v_init.detach()
        iters = n_iters_warm if n_iters_warm is not None else n_iters
    else:
        log_u = torch.zeros_like(log_a)
        log_v = torch.zeros_like(log_b)
        iters = n_iters
    for _ in range(iters):
        log_v = log_b - torch.logsumexp(K + log_u.unsqueeze(-1), dim=-2)
        log_u = log_a - torch.logsumexp(K + log_v.unsqueeze(-2), dim=-1)
    log_pi = K + log_u.unsqueeze(-1) + log_v.unsqueeze(-2)      # (B, N, M)
    pi = log_pi.exp()
    emd = (pi * C).sum(dim=(-1, -2))                            # (B,)
    if return_potentials:
        return emd, log_u.detach(), log_v.detach()
    return emd
