"""Windowed optimizer-step timing, excluding evaluation and checkpoint pauses."""


def synchronize(device):
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


class PerformanceReport:
    def __init__(self, device, effective_batch):
        self.device = device
        self.effective_batch = effective_batch
        self.origin = None
        self.seconds = 0.0
        self.tokens = 0
        self.steps = 0

    def begin(self, now, tokens):
        if self.origin is None:
            self.origin = now
        self.started = now
        self.start_tokens = tokens

    def end(self, now, tokens):
        self.seconds += now - self.started
        self.tokens += tokens - self.start_tokens
        self.steps += 1

    def record(self, step, maximum, now):
        import torch

        tensor = driver = None
        if self.device == "mps":
            tensor = torch.mps.current_allocated_memory() / 2**30
            driver = torch.mps.driver_allocated_memory() / 2**30
        elif self.device == "cuda":
            tensor = torch.cuda.memory_allocated() / 2**30
        record = {
            "step": step, "perf_max_steps": maximum,
            "perf_step_seconds": self.seconds / self.steps,
            "perf_train_tokens_per_second": self.tokens / self.seconds if self.seconds else 0.0,
            "perf_elapsed_seconds": now - self.origin,
            "perf_effective_batch": self.effective_batch, "perf_device": self.device,
            "perf_gpu_tensor_gib": tensor, "perf_metal_allocated_gib": driver,
        }
        self.seconds, self.tokens, self.steps = 0.0, 0, 0
        return record

    @staticmethod
    def format(record):
        seconds = int(record["perf_elapsed_seconds"])
        tensor = record["perf_gpu_tensor_gib"]
        driver = record["perf_metal_allocated_gib"]
        tensor_text = "N/A" if tensor is None else f"{tensor:.1f} GiB"
        driver_text = "N/A" if driver is None else f"{driver:.1f} GiB"
        return (
            f"[perf] step={record['step']}/{record['perf_max_steps']} | "
            f"step={record['perf_step_seconds']:.1f}s | train={record['perf_train_tokens_per_second']:.0f} tok/s\n"
            f"       elapsed={seconds // 60}m{seconds % 60:02d}s | "
            f"effective_batch={record['perf_effective_batch']} | device={record['perf_device']}\n"
            f"       GPU tensors={tensor_text} | Metal allocated={driver_text}"
        )
