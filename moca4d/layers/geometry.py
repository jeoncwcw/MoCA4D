import torch


def valid_rectangle(valid_mask, *, allow_irregular=False):
    if valid_mask.ndim != 3 or valid_mask.dtype != torch.bool:
        raise ValueError(
            f"valid_mask must be bool [B,H,W], True=image content; got {valid_mask.shape}, {valid_mask.dtype}"
        )
    b, h, w = valid_mask.shape
    if b == 0 or h == 0 or w == 0 or not valid_mask.flatten(1).any(1).all():
        raise ValueError("valid_mask contains an empty sample or dimension")
    x = torch.arange(w, device=valid_mask.device)[None]
    y = torch.arange(h, device=valid_mask.device)[None]
    columns, rows = valid_mask.any(1), valid_mask.any(2)
    left = torch.where(columns, x, w).min(1).values
    right = torch.where(columns, x, -1).max(1).values + 1
    top = torch.where(rows, y, h).min(1).values
    bottom = torch.where(rows, y, -1).max(1).values + 1
    rectangle = ((x >= left[:, None]) & (x < right[:, None]))[:, None, :]
    rectangle = rectangle & ((y >= top[:, None]) & (y < bottom[:, None]))[:, :, None]
    if not allow_irregular and not torch.equal(valid_mask, rectangle):
        raise ValueError(
            "v1 valid_mask must describe one rectangular image region per sample; holes are unsupported"
        )
    return torch.stack((left, top, right, bottom), -1).float()


def grid_and_mask(valid_mask, grid_hw, *, allow_irregular=False):
    """Return pixel grid [h,w,2], valid centers [B,h,w], content bounds [B,4]."""
    rectangle = valid_rectangle(valid_mask, allow_irregular=allow_irregular)
    h, w = grid_hw
    if h <= 0 or w <= 0:
        raise ValueError(f"grid_hw must be positive, got {grid_hw}")
    image_h, image_w = valid_mask.shape[-2:]
    y, x = torch.meshgrid(
        (torch.arange(h, device=valid_mask.device, dtype=torch.float32) + 0.5) * image_h / h,
        (torch.arange(w, device=valid_mask.device, dtype=torch.float32) + 0.5) * image_w / w,
        indexing="ij",
    )
    valid = valid_mask[:, y.long(), x.long()]
    if not valid.flatten(1).any(1).all():
        raise ValueError(
            f"No valid grid centers for grid {grid_hw}, content bounds {rectangle.tolist()}"
        )
    return torch.stack((x, y), -1), valid, rectangle


def rotation_6d_to_matrix(rotation, epsilon):
    """First two columns, Gram-Schmidt; no identity repair for degenerate 6D."""
    if rotation.ndim < 1 or rotation.shape[-1] != 6 or not torch.isfinite(rotation).all():
        raise ValueError(f"rotation-6D must be finite [...,6]; got {rotation.shape}")
    with torch.autocast(device_type=rotation.device.type, enabled=False):
        first, second = rotation.float().split(3, dim=-1)
        first_norm = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
        if (first_norm <= epsilon).any():
            raise ValueError("Degenerate rotation-6D: first column norm <= numerics.epsilon")
        first = first / first_norm
        second = second - (first * second).sum(-1, keepdim=True) * first
        second_norm = torch.linalg.vector_norm(second, dim=-1, keepdim=True)
        if (second_norm <= epsilon).any():
            raise ValueError(
                "Degenerate rotation-6D: second column is zero or collinear with the first"
            )
        second = second / second_norm
        third = torch.cross(first, second, dim=-1)
        return torch.stack((first, second, third), dim=-1)


def motion_transform(raw_motion, epsilon):
    """[...,9] = two rotation columns followed by translation in meters."""
    if raw_motion.ndim < 1 or raw_motion.shape[-1] != 9 or not torch.isfinite(raw_motion).all():
        raise ValueError(f"Motion head must produce finite [...,9]; got {raw_motion.shape}")
    rotation = rotation_6d_to_matrix(raw_motion[..., :6], epsilon)
    transform = torch.zeros(
        (*raw_motion.shape[:-1], 4, 4), device=raw_motion.device, dtype=torch.float32
    )
    transform[..., :3, :3] = rotation
    transform[..., :3, 3] = raw_motion[..., 6:].float()
    transform[..., 3, 3] = 1
    return transform


def _validate_motion_center(center, batch_shape, device):
    if (
        not isinstance(center, torch.Tensor)
        or center.shape != (*batch_shape, 3)
        or not center.is_floating_point()
        or center.device != device
        or not torch.isfinite(center).all()
    ):
        raise ValueError(
            "Motion center must be finite floating [...,3] on the motion device with matching batch shape"
        )


def centered_motion_transform(raw_motion, center, epsilon):
    """Decode [rotation6D, pivot displacement] into the usual homogeneous B.

    B(x) = R(x-center) + center+d, so t=(I-R)center+d. Center and d use
    the existing scene length units in the previous-camera frame. The center
    may be predicted; this forward function never detaches it.
    """
    if (
        not isinstance(raw_motion, torch.Tensor)
        or raw_motion.ndim < 1
        or raw_motion.shape[-1] != 9
        or not raw_motion.is_floating_point()
        or not torch.isfinite(raw_motion).all()
    ):
        raise ValueError("Centered motion must be finite floating [...,9]")
    _validate_motion_center(center, raw_motion.shape[:-1], raw_motion.device)
    with torch.autocast(device_type=raw_motion.device.type, enabled=False):
        rotation = rotation_6d_to_matrix(raw_motion[..., :6], epsilon)
        eye = torch.eye(3, device=raw_motion.device, dtype=torch.float32)
        translation = ((eye - rotation) @ center.float()[..., None]).squeeze(-1) + raw_motion[
            ..., 6:
        ].float()
        top = torch.cat((rotation, translation[..., None]), -1)
        bottom = torch.zeros(
            (*raw_motion.shape[:-1], 1, 4), device=raw_motion.device, dtype=torch.float32
        )
        bottom[..., 0, 3] = 1
        return torch.cat((top, bottom), -2)


def displacement_at_pivot(transform, center):
    """Return B(center)-center; callers own any target-side stop-gradient.

    For a true object center this is its physical displacement. For a
    predicted pivot it is the same rigid field evaluated at that pivot.
    """
    if (
        not isinstance(transform, torch.Tensor)
        or transform.ndim < 2
        or transform.shape[-2:] != (4, 4)
        or not transform.is_floating_point()
        or not torch.isfinite(transform).all()
    ):
        raise ValueError("Motion transform must be finite floating [...,4,4]")
    _validate_motion_center(center, transform.shape[:-2], transform.device)
    with torch.autocast(device_type=transform.device.type, enabled=False):
        transform = transform.float()
        eye = torch.eye(3, device=transform.device, dtype=torch.float32)
        return ((transform[..., :3, :3] - eye) @ center.float()[..., None]).squeeze(
            -1
        ) + transform[..., :3, 3]
