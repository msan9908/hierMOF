import glob
import json
import os
import cProfile
import pstats
import smtplib
import socket
import threading
import time
from contextlib import contextmanager
from email.message import EmailMessage

import jax
import numpy as np


# ============================================================================
# Profiler helpers (cProfile).
# ============================================================================


def make_profiler(enabled=False):
    """Return a cProfile profiler when enabled, else None."""
    return cProfile.Profile() if enabled else None


def get_profile_settings_from_env():
    """Read profiling controls from environment variables.

    Returns keys:
      enabled: bool
      top_n: int
      epoch_limit: Optional[int]
    """
    enabled = os.getenv("LEO_ENABLE_CPROFILE", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }

    try:
        top_n = int(os.getenv("LEO_CPROFILE_TOP_N", "40"))
    except ValueError:
        top_n = 40

    raw_limit = os.getenv("LEO_CPROFILE_EPOCH_LIMIT", "").strip()
    if not raw_limit:
        epoch_limit = None
    else:
        try:
            epoch_limit = int(raw_limit)
        except ValueError:
            epoch_limit = None

    return {"enabled": enabled, "top_n": top_n, "epoch_limit": epoch_limit}


def dump_profile(profiler, output_path, top_n=40):
    """Persist raw cProfile stats and a readable top-functions summary."""
    if profiler is None or not output_path:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    profiler.dump_stats(output_path)

    txt_path = os.path.splitext(output_path)[0] + "_top.txt"
    with open(txt_path, "w") as f:
        stats = pstats.Stats(profiler, stream=f)
        stats.sort_stats("cumulative")
        stats.print_stats(top_n)
        f.write("\n\n=== Sorted by tottime ===\n")
        stats.sort_stats("tottime")
        stats.print_stats(top_n)


# ============================================================================
# Timing utilities (non-training logic).
# ============================================================================


def perf_now():
    """Monotonic high-resolution timer for instrumentation."""
    return time.perf_counter()


def sum_tree_nbytes(tree):
    """Approximate bytes held by leaves of a JAX pytree."""
    total = 0
    for leaf in jax.tree_util.tree_leaves(tree):
        total += int(getattr(leaf, "nbytes", 0))
    return total


def write_timing_summary(save_dir, label, timings, setup_stats=None):
    """Build and persist timing_summary.json from per-epoch timings.

    `timings` is the dict accumulated by EpochTimer.append_history (one list per
    timing key); `setup_stats` is the optional setup breakdown (from
    prepare_training_data / objective setup). Writes <save_dir>/timing_summary.json.
    Kept out of helper_model so the training loop stays free of timing bookkeeping.
    """

    def _mean(key):
        vals = timings.get(key, [])
        return float(np.mean(vals)) if vals else 0.0

    timing_summary = {
        "label": label,
        "setup": setup_stats or {},
        "train": {
            "epochs": len(timings.get("epoch_seconds", [])),
            "mean_epoch_seconds": _mean("epoch_seconds"),
            "mean_train_step_seconds": _mean("train_step_seconds"),
            "mean_train_host_batch_seconds": _mean("train_host_batch_seconds"),
            "mean_train_device_put_seconds": _mean("train_device_put_seconds"),
            "mean_train_compute_wait_seconds": _mean("train_compute_wait_seconds"),
            "mean_train_loop_overhead_seconds": _mean("train_loop_overhead_seconds"),
            "mean_val_eval_seconds": _mean("val_eval_seconds"),
            "mean_post_epoch_io_seconds": _mean("post_epoch_io_seconds"),
            "mean_epoch_other_seconds": _mean("epoch_other_seconds"),
            "mean_batch_mb": _mean("mean_batch_mb"),
        },
    }

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "timing_summary.json"), "w") as f:
        json.dump(timing_summary, f, indent=2)


def iter_timed_batches(dataset, batch_size, collate_fn, indices=None, drop_last=True, device=None):
    """Yield batches with host/device timing metadata.

    This helper is intentionally generic: callers provide collate_fn so the
    instrumentation stays centralized without coupling to training modules.
    """
    n = len(dataset)

    if indices is None:
        indices = np.arange(n)
    else:
        indices = np.asarray(indices)

    n_indices = len(indices)
    end = n_indices - batch_size + 1 if drop_last else n_indices

    for start in range(0, end, batch_size):
        stop = min(start + batch_size, n_indices)

        if drop_last and stop - start < batch_size:
            continue

        fetch_t0 = perf_now()
        batch_list = [dataset[int(indices[j])] for j in range(start, stop)]
        batch = collate_fn(batch_list)
        fetch_seconds = perf_now() - fetch_t0

        device_put_seconds = 0.0
        if device is not None:
            put_t0 = perf_now()
            batch = jax.device_put(batch, device=device)
            # device_put may return before the transfer completes. Synchronise
            # here so this category measures the transfer rather than dispatch.
            jax.block_until_ready(batch)
            device_put_seconds = perf_now() - put_t0

        yield batch, {
            "host_batch_seconds": fetch_seconds,
            "device_put_seconds": device_put_seconds,
            "batch_bytes": sum_tree_nbytes(batch),
            "batch_items": stop - start,
        }


class EpochTimer:
    """Accumulates one training epoch's wall-clock breakdown.

    Tracks where the epoch's time goes (host batching, host->device copy, device
    compute, validation, I/O) so the input pipeline can be profiled without the
    bookkeeping cluttering the training loop. Typical use:

        timer = EpochTimer()
        timer.start_train_loop()
        for batch, meta in iter_timed_batches(...):
            timer.record_batch(meta)
            with timer.time_step():
                params, opt_state, m, rng = train_step(...)
                m = jax.device_get(m)
        timer.end_train_loop()
        with timer.time_eval():
            val = evaluate(...)
        with timer.time_io():
            json.dump(history, ...)
        timer.finalize()
        timer.append_history(history)       # appends every timing key
        print(f"[{label}] {timer.format(epoch)} | ...metrics...")
    """

    def __init__(self):
        self.epoch_t0 = perf_now()
        self.train_step_seconds = 0.0
        self.host_batch_seconds = 0.0
        self.device_put_seconds = 0.0
        self.val_eval_seconds = 0.0
        self.io_seconds = 0.0
        self.train_loop_seconds = 0.0
        self.batch_bytes = []
        self.batch_count = 0
        self.example_count = 0
        self._loop_t0 = None
        self.stats = {}

    def start_train_loop(self):
        self._loop_t0 = perf_now()

    def record_batch(self, meta):
        self.host_batch_seconds += meta["host_batch_seconds"]
        self.device_put_seconds += meta["device_put_seconds"]
        self.batch_bytes.append(meta["batch_bytes"])
        self.batch_count += 1
        self.example_count += meta["batch_items"]

    @contextmanager
    def time_step(self):
        t0 = perf_now()
        try:
            yield
        finally:
            self.train_step_seconds += perf_now() - t0

    def end_train_loop(self):
        self.train_loop_seconds = perf_now() - self._loop_t0

    @contextmanager
    def time_eval(self):
        t0 = perf_now()
        try:
            yield
        finally:
            self.val_eval_seconds += perf_now() - t0

    @contextmanager
    def time_io(self):
        t0 = perf_now()
        try:
            yield
        finally:
            self.io_seconds += perf_now() - t0

    def finalize(self):
        """Compute the derived per-phase seconds. Call once after I/O."""
        epoch_seconds = perf_now() - self.epoch_t0
        # Host batching and device_put are measured by iter_timed_batches before
        # control enters time_step().  The caller synchronises the JAX metrics
        # inside time_step(), so this duration contains dispatch + device compute.
        # Keep the existing persisted key name for compatibility with old runs.
        compute_wait = self.train_step_seconds
        loop_overhead = max(
            self.train_loop_seconds
            - self.host_batch_seconds
            - self.device_put_seconds
            - self.train_step_seconds,
            0.0,
        )
        other = max(
            epoch_seconds - self.train_loop_seconds - self.val_eval_seconds - self.io_seconds, 0.0
        )
        mean_batch_mb = float(np.mean(self.batch_bytes) / (1024 ** 2)) if self.batch_bytes else 0.0
        self.stats = {
            "epoch_seconds": epoch_seconds,
            "train_step_seconds": self.train_step_seconds,
            "train_host_batch_seconds": self.host_batch_seconds,
            "train_device_put_seconds": self.device_put_seconds,
            "train_compute_wait_seconds": compute_wait,
            "train_loop_overhead_seconds": loop_overhead,
            "val_eval_seconds": self.val_eval_seconds,
            "post_epoch_io_seconds": self.io_seconds,
            "epoch_other_seconds": other,
            "train_batches": self.batch_count,
            "train_examples": self.example_count,
            "mean_batch_mb": mean_batch_mb,
        }
        return self.stats

    def append_history(self, history):
        """Append every timing stat to its list in `history` (creating it if new)."""
        for key, value in self.stats.items():
            history.setdefault(key, []).append(value)

    def format(self, epoch):
        """Render the timing portion of an epoch's progress line."""
        s = self.stats
        epoch_total = max(s["epoch_seconds"], 1e-9)
        train_total = max(self.train_loop_seconds, 1e-9)

        def share_epoch(seconds):
            return 100.0 * seconds / epoch_total

        def share_train(seconds):
            return 100.0 * seconds / train_total

        return (
            f"epoch {epoch:03d} | {s['epoch_seconds']:5.1f}s "
            f"(epoch% train_loop {self.train_loop_seconds:5.1f}s/{share_epoch(self.train_loop_seconds):4.1f}%, "
            f"val {s['val_eval_seconds']:4.1f}s/{share_epoch(s['val_eval_seconds']):4.1f}%, "
            f"io {s['post_epoch_io_seconds']:4.1f}s/{share_epoch(s['post_epoch_io_seconds']):4.1f}%, "
            f"other {s['epoch_other_seconds']:4.1f}s/{share_epoch(s['epoch_other_seconds']):4.1f}% | "
            f"train% host_batch {s['train_host_batch_seconds']:5.1f}s/{share_train(s['train_host_batch_seconds']):4.1f}%, "
            f"device_put {s['train_device_put_seconds']:4.1f}s/{share_train(s['train_device_put_seconds']):4.1f}%, "
            f"compute {s['train_compute_wait_seconds']:4.1f}s/{share_train(s['train_compute_wait_seconds']):4.1f}%, "
            f"overhead {s['train_loop_overhead_seconds']:4.1f}s/{share_train(s['train_loop_overhead_seconds']):4.1f}%) | "
            f"batches {s['train_batches']:3d} | batch_mb {s['mean_batch_mb']:5.1f}"
        )


# ============================================================================
# Runtime ETA + email helpers.
# ============================================================================


def _count_completed_epochs(save_dir, run_tag=None):
    total = 0
    for p in glob.glob(os.path.join(save_dir, "**", "loss_history.json"), recursive=True):
        if run_tag and run_tag not in p.replace("\\", "/"):
            continue
        try:
            with open(p) as f:
                hist = json.load(f)
            # works for both history schemas (train_recon or train_total)
            key = "train_recon" if "train_recon" in hist else "train_total"
            total += len(hist.get(key, []))
        except Exception:
            pass
    return total


def _eta_message(done, total_epochs, start_time):
    elapsed = time.time() - start_time
    per_epoch = elapsed / max(done, 1)
    est_total = per_epoch * total_epochs
    remaining = max(est_total - elapsed, 0)
    return (
        f"{done}/{total_epochs} epochs done in {elapsed / 60:.1f} min "
        f"(~{per_epoch / 60:.2f} min/epoch). "
        f"Estimated TOTAL runtime ~{est_total / 60:.1f} min (~{est_total / 3600:.2f} h); "
        f"~{remaining / 60:.1f} min left."
    ), remaining


def start_progress_watcher(save_dir, total_epochs, start_time, stop_event,
                           email_to=None, email_after_epochs=10, calib_epochs=2,
                           subject="Training progress (ETA)", run_tag=None):
    """Background thread that watches epoch progress (via loss_history.json files).

    * Prints a one-off ETA once `calib_epochs` epochs are done.
    * Sends a one-off email once `email_after_epochs` epochs are done, containing
      the estimated completion time. Measuring the ETA over the first 10 epochs
      (rather than at a fixed % of the run) keeps the estimate from being skewed
      by the one-off slow XLA compile in epoch 0.
    * run_tag: if given, only count epochs from trial dirs whose path contains
      this tag (avoids counting epochs from previous runs in the same save_dir).
    The thread stops itself once both the print and the email have fired.
    """
    email_threshold = max(1, min(int(email_after_epochs), total_epochs))
    state = {"printed": False, "emailed": False}

    def run():
        while not stop_event.is_set():
            done = _count_completed_epochs(save_dir, run_tag=run_tag)
            if done > 0:
                msg, remaining = _eta_message(done, total_epochs, start_time)

                if not state["printed"] and done >= calib_epochs:
                    print(f"\n[ETA] {msg}\n", flush=True)
                    state["printed"] = True

                if not state["emailed"] and done >= email_threshold:
                    pct = 100.0 * done / max(total_epochs, 1)
                    send_email(
                        email_to,
                        f"Training {pct:.0f}% complete (ETA)",
                        f"{msg}\n\nEstimated time to completion: ~{remaining / 60:.1f} min "
                        f"(~{remaining / 3600:.2f} h).",
                    )
                    state["emailed"] = True

                if state["printed"] and (state["emailed"] or email_to is None):
                    return
            stop_event.wait(5)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t

def send_email(emailaddress, subject, body, plot_path=None):
    sender = "ba_training@leoduck.de"
    smtp_server = "mail.leoduck.de"
    smtp_port = 465
    smtp_password = "aE$!}c.IggEU"

    if emailaddress is None:
        print("(No email sent, as no address provided)")
        return

    msg = EmailMessage()
    msg["Subject"] = subject + " on " + socket.gethostname()
    msg["From"] = sender
    msg["To"] = emailaddress

    if plot_path is not None and os.path.exists(plot_path):
        msg.set_content(body)
        with open(plot_path, "rb") as f:
            img_data = f.read()
        msg.add_attachment(img_data, maintype="image", subtype="png",
                           filename="results_plot.png")
    else:
        msg.set_content(f"{body}\n\nNo plot was attached to this email.")

    try:
        with smtplib.SMTP_SSL(smtp_server, smtp_port) as smtp:
            smtp.login(sender, smtp_password)
            smtp.send_message(msg)
        print("Email sent")
    except Exception as e:
        print(f"Failed to send email: {e}")

