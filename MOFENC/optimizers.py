import jax
import optax
import jax.numpy as jnp


import optax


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
    # schedule
    schedule_type="cosine",   # "cosine" or "polynomial"
    power=1.0,                # polynomial power
    # extras
    nesterov=True,
    parameter_block_norm=False,
):
    """
    Build optimizer with warmup + decay.

    Supports:
      - AdamW
      - Adam via optax.scale_by_adam(..., nesterov=True)

    Args:
        lr: Peak learning rate.
        warmup_steps: Number of warmup steps.
        decay_steps: Total schedule length including warmup.
        end_lr_scale: Final LR as a fraction of lr.
        clip_norm: Global gradient clipping norm. Set to None/0 to disable.
        weight_decay: Optional decoupled weight decay. Applied only if > 0.
        b1: Adam beta1.
        b2: Adam beta2.
        eps: Adam epsilon.
        type: "ADAMW" or "ADAM".
        schedule_type: "cosine" or "polynomial".
        power: Power for polynomial decay.
        nesterov: Passed to optax.scale_by_adam for ADAM mode.
        parameter_block_norm: If True, apply block RMS normalization to updates.
    """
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
        # Normalizes each parameter/update block independently by RMS.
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
            # Decoupled weight decay, matching the "optional weight decay" behavior.
            transforms.append(optax.add_decayed_weights(weight_decay))

        transforms.append(optax.scale_by_schedule(schedule))
        transforms.append(optax.scale(-1.0))
    else:
        raise ValueError(
            f"Unknown optimizer type={type!r}. Expected 'ADAMW' or 'ADAM'."
        )

    return optax.chain(*transforms)
    
@jax.jit
def train_step(model, params, opt_state, batch, optimizer):

    def loss_fn(p):

        outputs = model.apply(
            p,
            batch,
            method=model.loss
        )

        return outputs["loss_total"], outputs

    (loss, metrics), grads = jax.value_and_grad(
        loss_fn,
        has_aux=True
    )(params)

    grad_norm = optax.global_norm(grads)

    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)

    # explicitly return all losses
    metrics = {
        "loss_total": metrics["loss_total"],
        "loss_recon": metrics["loss_recon"],
        "loss_type": metrics["loss_type"],
        "loss_pair": metrics["loss_pair"],
        "loss_charge": metrics["loss_charge"],
        "grad_norm": grad_norm,
    }

    return params, opt_state, metrics



def collate(batch_list):
    """
    Stack dictionary of tensors into batch dimension.
    """

    batch = {}

    for key in batch_list[0]:

        batch[key] = jnp.stack(
            [item[key] for item in batch_list],
            axis=0
        )

    return batch
