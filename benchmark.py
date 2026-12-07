"""Сравнение последовательного и пакетного инференса учебной модели."""
import json
import platform
import statistics
import time
from pathlib import Path

import torch


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    examples = torch.rand(131072, 16)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(),
                                torch.nn.Linear(64, 8)).eval()
    result = {"cpu": platform.processor(), "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
              "rows": []}
    with torch.inference_mode():
        for size in (1024, 16384, 131072):
            batch = examples[:size]
            reference = model(batch)
            modes = {
                "CPU batches of 32": lambda: torch.cat([model(x) for x in batch.split(32)]),
                "CPU full batch": lambda: model(batch),
            }
            if result["gpu"]:
                gpu_model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(),
                                                torch.nn.Linear(64, 8)).cuda().eval()
                gpu_model.load_state_dict(model.state_dict())
                resident = batch.cuda()
                modes["CUDA batches of 32"] = lambda: torch.cat([gpu_model(x) for x in resident.split(32)])
                modes["CUDA resident"] = lambda: gpu_model(resident)
                modes["CUDA round trip"] = lambda: gpu_model(batch.cuda()).cpu()
            for label, run in modes.items():
                cuda = label.startswith("CUDA")
                for _ in range(4):
                    run()
                timings = []
                peak = None
                for _ in range(11):
                    if cuda:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    output = run()
                    if cuda:
                        torch.cuda.synchronize()
                    timings.append((time.perf_counter() - start) * 1000)
                    if cuda:
                        peak = max(peak or 0, torch.cuda.max_memory_allocated())
                actual = output.cpu()
                torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
                result["rows"].append({"n": size, "mode": label,
                    "median_ms": statistics.median(timings),
                    "min_ms": min(timings), "max_ms": max(timings),
                    "max_abs_error": (actual - reference).abs().max().item(),
                    "peak_vram_bytes": peak})
    Path(__file__).with_name("benchmark_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


