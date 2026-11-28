import torch


@torch.inference_mode()
def correct_pd(
    pd: torch.Tensor, shrink_factor: int = 3, *, device=None
) -> torch.Tensor:
    """Correct a 2D or 3D relative PD map with N4, preserving median foreground gain."""
    if pd.ndim not in (2, 3) or not pd.is_floating_point():
        raise ValueError("Expected a floating-point 2D or 3D relative PD map")
    if not isinstance(shrink_factor, int) or shrink_factor < 1:
        raise ValueError("shrink_factor must be a positive integer")
    image = pd.to(device=device, dtype=torch.float32)
    if not torch.isfinite(image).all() or (image < 0).any():
        raise ValueError("Relative PD must be finite and nonnegative")
    foreground = image > 0.05
    if not foreground.any():
        return pd.clone()
    if min(image.shape) // shrink_factor < 2:
        raise ValueError("The shrunk PD map needs at least two samples along each axis")

    try:
        from antstorch.bspline_flows import n4_bias_field_correction_tensor
    except ModuleNotFoundError as exc:
        if exc.name != "antstorch":
            raise
        raise ImportError("Install MRFit's pd extra to enable N4 correction") from exc

    bias = n4_bias_field_correction_tensor(
        image[None, None],
        mask=foreground[None, None],
        shrink_factor=shrink_factor,
        convergence={"iters": [100, 70, 40], "tol": 0.001},
        spline_param=(2,) * pd.ndim,
        return_bias_field=True,
    )[0, 0]
    return (image * (bias[foreground].median() / bias)).to(pd)
