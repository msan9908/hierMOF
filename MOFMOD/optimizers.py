"""Optimizer construction for MOFMOD without autoencoder training imports."""

import optax


def create_optimizer(
    lr=1e-4,
    warmup_steps=1000,
    decay_steps=30000,
    end_lr_scale=0.05,
    clip_norm=1.0,
    weight_decay=0.0,
    b1=0.9,
    b2=0.999,
    eps=1e-8,
    type="ADAMW",
    schedule_type="cosine",
    power=1.0,
    nesterov=True,
    parameter_block_norm=False,
):
    """Preserve the saved runs' optimizer and warmup/decay conventions."""
    opt_type = type.upper()
    end_value = lr * end_lr_scale
    if schedule_type == "cosine":
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=lr,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            end_value=end_value,
        )
    elif schedule_type == "polynomial":
        if warmup_steps > 0:
            warmup = optax.linear_schedule(
                init_value=0.0,
                end_value=lr,
                transition_steps=warmup_steps,
            )
            poly = optax.polynomial_schedule(
                init_value=lr,
                end_value=end_value,
                power=power,
                transition_steps=max(decay_steps - warmup_steps, 1),
            )
            schedule = optax.join_schedules(
                schedules=[warmup, poly],
                boundaries=[warmup_steps],
            )
        else:
            schedule = optax.polynomial_schedule(
                init_value=lr,
                end_value=end_value,
                power=power,
                transition_steps=max(decay_steps, 1),
            )
    else:
        raise ValueError(
            f"Unknown schedule_type={schedule_type!r}. "
            "Expected 'cosine' or 'polynomial'."
        )

    transforms = []
    if clip_norm is not None and clip_norm > 0:
        transforms.append(optax.clip_by_global_norm(clip_norm))
    if parameter_block_norm:
        transforms.append(optax.scale_by_param_block_norm())

    if opt_type == "ADAMW":
        transforms.append(
            optax.adamw(
                learning_rate=schedule,
                weight_decay=weight_decay,
                b1=b1,
                b2=b2,
                eps=eps,
            )
        )
    elif opt_type == "ADAM":
        transforms.append(
            optax.scale_by_adam(
                b1=b1,
                b2=b2,
                eps=eps,
                nesterov=nesterov,
            )
        )
        if weight_decay and weight_decay > 0:
            transforms.append(optax.add_decayed_weights(weight_decay))
        transforms.append(optax.scale_by_schedule(schedule))
        transforms.append(optax.scale(-1.0))
    else:
        raise ValueError(
            f"Unknown optimizer type={type!r}. Expected 'ADAMW' or 'ADAM'."
        )
    return optax.chain(*transforms)
