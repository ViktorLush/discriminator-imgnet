"""Independent per-GPU generation workers, sampler comparison and real benchmark.

Run from the notebook through this script: CUDA models never enter the notebook
process. Child failures terminate peers; already committed shards remain reusable.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from .common import atomic_write, generation_fingerprint, read_json, write_json
from .fake_cache import load_shard, prepare_cache, sample_plan, save_shard, shard_plan, validate_cache
from .uvit_adapter import (QUALITY_CLASS_IDS, load_uvit, precision_config, quantize,
                          sample, validate_sampler_config)


def configure_device(gpu):
    torch.cuda.set_device(gpu)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch.device(f"cuda:{gpu}")


def worker(args):
    config = read_json(args.config)
    if "project" in config:
        from .provenance import project_provenance
        if project_provenance() != config["project"]:
            raise ValueError("Generation project revision differs from resolved configuration")
    validate_sampler_config(config["sampler"])
    if args.action == "generate" and config["sampler"]["precision"] != precision_config(args.precision):
        raise ValueError("Worker precision differs from cache provenance")
    device = configure_device(args.gpu)
    model, score, sde, solver, provenance = load_uvit(
        config["uvit_repo"], config["uvit_checkpoint"], device, config.get("checkpoint_sha256"))
    out = Path(args.session)
    write_json(out / f"provenance_{args.rank}.json", provenance)
    sampler = config["sampler"]

    def draw(rows, algorithm="euler_maruyama_sde", steps=None, precision=None):
        return sample(score, sde, solver, [r["class_id"] for r in rows],
                      [r["seed"] for r in rows], device,
                      steps=steps or sampler["steps"], algorithm=algorithm,
                      precision=precision or args.precision)

    if args.action == "preview":
        # Preview/benchmark streams never overlap with the train/validation seed range.
        ids = config.get("quality_class_ids", QUALITY_CLASS_IDS)
        if len(set(ids)) != len(ids) or not 32 <= len(ids) <= 64:
            raise ValueError("Quality preview requires 32..64 fixed original class IDs")
        rows = [{"class_id": c, "seed": 7_000_000_000 + i} for i, c in enumerate(ids)]
        arrays, raw_stats = {}, {}
        variants = [("dpm50_fp32", "dpm_solver", 50, "fp32"),
                    ("em50_fp32", "euler_maruyama_sde", 50, "fp32"),
                    ("em50_fp16", "euler_maruyama_sde", 50, "fp16")]
        if config.get("preview_em100", False) or sampler["steps"] == 100:
            variants += [(f"em100_{p}", "euler_maruyama_sde", 100, p) for p in ("fp32", "fp16")]
        for name, algorithm, steps, precision in variants:
            pieces = []
            try:
                for offset in range(0, len(rows), args.batch_size):
                    pieces.append(draw(rows[offset:offset + args.batch_size], algorithm, steps, precision).cpu())
                images = torch.cat(pieces)
                arrays[name] = quantize(images)
                raw_stats[name] = {"status": "finite", "precision": precision_config(precision),
                                   "min": float(images.min()), "max": float(images.max()),
                                   "std": float(images.std()),
                                   "clipped_fraction": float((images.abs() > 1).float().mean())}
                if precision == "fp32":
                    arrays["raw_" + name] = images.numpy()
                else:
                    baseline = arrays.get("raw_" + name.replace("fp16", "fp32"))
                    if baseline is not None:
                        raw_stats[name]["fp32_raw_rmse"] = float(np.sqrt(np.mean((images.numpy() - baseline)**2)))
                        raw_stats[name]["fp32_uint8_mae"] = float(np.abs(
                            arrays[name].astype(float) - quantize(torch.from_numpy(baseline)).astype(float)).mean())
            except (ValueError, RuntimeError) as error:
                raw_stats[name] = {"status": "failed", "error": str(error)}
                if precision == "fp32":
                    raise
                torch.cuda.empty_cache()
        atomic_write(out / "sampler_preview.npz", lambda f: np.savez_compressed(
            f, **arrays, classes=np.asarray(ids), seeds=np.asarray([r["seed"] for r in rows])))
        write_json(out / "preview_statistics.json", raw_stats)
        return

    if args.action == "benchmark":
        rows = [{"class_id": config["class_ids"][i % len(config["class_ids"])],
                 "seed": 8_000_000_000 + args.rank * 1_000_000 + i}
                for i in range(args.batch_size)]
        draw(rows)  # untimed warmup, including lazy CUDA initialization
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        write_json(out / f"ready_{args.rank}.json", {"ready": True})
        deadline = time.monotonic() + 600
        while not (out / "go.json").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Benchmark peer did not become ready")
            time.sleep(0.1)
        batch_seconds = []
        start = time.perf_counter()
        for repeat in range(config.get("benchmark_repeats", 3)):
            for i, row in enumerate(rows):
                row["seed"] = 8_000_000_000 + args.rank * 1_000_000 + (repeat + 1) * 10_000 + i
            t = time.perf_counter()
            images = draw(rows)
            torch.cuda.synchronize(device)
            batch_seconds.append(time.perf_counter() - t)
            del images
        seconds = time.perf_counter() - start
        count = args.batch_size * len(batch_seconds)
        write_json(out / f"benchmark_{args.rank}.json", {
            "gpu": args.gpu, "gpu_name": torch.cuda.get_device_name(device),
            "batch_size": args.batch_size, "batches": len(batch_seconds), "images": count,
            "precision": precision_config(args.precision), "finite_outputs": True,
            "batch_seconds": batch_seconds, "seconds": seconds, "images_per_second": count / seconds,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30})
        return

    header = config["cache_header"]
    if provenance != header["uvit"]:
        raise ValueError("Worker U-ViT provenance differs from cache")
    for ordinal, (name, rows) in enumerate(shard_plan(header["plan"], header["shard_size"])):
        if ordinal % args.world_size != args.rank:
            continue
        path = Path(config["fake_cache"]) / name
        if path.exists():
            load_shard(path, rows, header)
            print(f"GPU {args.gpu}: verified existing {name}", flush=True)
            continue
        pieces = []
        start = time.perf_counter()
        for offset in range(0, len(rows), args.batch_size):
            pieces.append(quantize(draw(rows[offset:offset + args.batch_size])))
        save_shard(path, rows, np.concatenate(pieces), header)
        print(f"GPU {args.gpu}: saved {name}, {len(rows)} images, "
              f"{time.perf_counter() - start:.1f}s", flush=True)


def run_workers(config_path, action, gpus, batch_size, session, precision="fp32"):
    """Use exec'd interpreters so CUDA contexts and model memory are released."""
    session = Path(session)
    session.mkdir(parents=True, exist_ok=True)
    processes = []
    logs = []
    start = time.perf_counter()
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    try:
        for rank, gpu in enumerate(gpus):
            command = [sys.executable, "-m", "discriminator_imgnet.generate_fake", "--config", str(config_path),
                       "--action", action, "--worker", "--gpu", str(gpu), "--rank", str(rank),
                       "--world-size", str(len(gpus)), "--batch-size", str(batch_size),
                       "--session", str(session)]
            command += ["--precision", precision]
            log = open(session / f"worker_{rank}.log", "w")
            logs.append(log)
            processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        barrier_start = None
        last_report = time.monotonic()
        last_export = time.monotonic()
        generation_config = None
        while any(p.poll() is None for p in processes):
            failures = [p.returncode for p in processes if p.poll() not in (None, 0)]
            if failures:
                details = "\n".join(p.read_text()[-2500:] for p in session.glob("worker_*.log"))
                raise RuntimeError(f"{action} worker failed with status {failures}\n{details}")
            if action == "benchmark" and barrier_start is None:
                if all((session / f"ready_{i}.json").exists() for i in range(len(gpus))):
                    barrier_start = time.perf_counter()
                    write_json(session / "go.json", {"go": True})
                elif time.perf_counter() - start > 900:
                    raise TimeoutError("GPU benchmark warmup timed out")
            if time.monotonic() - last_report > 30:
                print(f"{action}: {time.perf_counter() - start:.0f}s elapsed", flush=True)
                last_report = time.monotonic()
            if action == "generate" and time.monotonic() - last_export >= 5:
                if generation_config is None:
                    generation_config = read_json(config_path)
                interval = generation_config.get("cache_export_seconds", 600)
                if time.monotonic() - last_export >= interval:
                    export_fake_snapshot(generation_config)
                    last_export = time.monotonic()
            time.sleep(0.2)
        if any(p.returncode != 0 for p in processes):
            details = "\n".join(p.read_text()[-2500:] for p in session.glob("worker_*.log"))
            raise RuntimeError(f"{action} worker failed\n{details}")
        if action == "benchmark":
            measurements = [read_json(session / f"benchmark_{i}.json") for i in range(len(gpus))]
            # Max worker interval estimates concurrent steady-state sampling throughput.
            # GO-to-process-exit adds interpreter teardown; save it separately.
            count = sum(r["images"] for r in measurements)
            return {"gpus": gpus, "batch_size": batch_size, "precision": precision_config(precision),
                    "workers": measurements, "finite_outputs": True,
                    "images_per_second": count / max(r["seconds"] for r in measurements),
                    "go_to_exit_seconds": time.perf_counter() - barrier_start,
                    "end_to_end_seconds": time.perf_counter() - start,
                    "peak_allocated_gib": max(r["peak_allocated_gib"] for r in measurements),
                    "peak_reserved_gib": max(r["peak_reserved_gib"] for r in measurements)}
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for log in logs:
            log.close()


def export_fake_snapshot(config):
    from .artifacts import export_snapshot
    if "export_dir" in config:
        root = Path(config["project_root"])
        cache = Path(config["fake_cache"])
        archive = export_snapshot(root, config["export_dir"],
                                  "fake_" + cache.name, [cache.relative_to(root)])
        print(f"Fake cache snapshot (download/Save Version): {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--action", choices=["preview", "benchmark", "generate"], required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--session", default=None)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.worker:
        worker(args)
        return
    config = read_json(args.config)
    if "project" in config:
        from .provenance import project_provenance
        if project_provenance() != config["project"]:
            raise ValueError("Generation project revision differs from resolved configuration")
    validate_sampler_config(config["sampler"])
    output = Path(config["output"])
    session = output / "generation_runs" / f"{args.action}_{uuid.uuid4().hex[:12]}"
    gpus = config["generation_gpus"]
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0 or max(gpus) >= torch.cuda.device_count():
        raise ValueError("Requested CUDA devices are unavailable")
    selected_precision = config.get("generation_precision", "fp32")
    if args.action == "preview":
        run_workers(args.config, "preview", gpus[:1], args.batch_size, session)
        write_json(output / "preview.json", {"session": str(session),
                   "config_fingerprint": generation_fingerprint(config),
                   "uvit": read_json(session / "provenance_0.json")})
    elif args.action == "benchmark":
        if config["mode"] not in ("SMOKE", "SMOKE TEST") and len(gpus) != 2:
            raise ValueError("Pilot/full benchmark requires both Kaggle GPUs")
        results = []
        import itertools
        for precision, batch, devices in itertools.product(
                ("fp32", "fp16"), config["benchmark_batch_sizes"],
                [gpus[:1], gpus] if len(gpus) > 1 else [gpus]):
                location = session / f"{precision}_gpu{len(devices)}_batch{batch}"
                try:
                    row = run_workers(args.config, "benchmark", devices, batch, location, precision)
                    row["status"] = "ok"
                    row["estimated_full_sampling_hours"] = 20_000 / row["images_per_second"] / 3600
                    results.append(row)
                except RuntimeError as error:
                    # Preserve successful settings; failed settings are never given made-up timings.
                    results.append({"gpus": devices, "batch_size": batch, "precision": precision_config(precision),
                                    "status": "failed", "error": str(error)})
                write_json(output / "metrics" / "generation_benchmark.json", {
                    "config_fingerprint": generation_fingerprint(config), "results": results,
                    "session": str(session), "estimate_excludes": "model loading, cache I/O, scheduling"})
        if not any(r["status"] == "ok" and r["gpus"] == gpus for r in results):
            raise RuntimeError("No batch size passed the requested multi-GPU benchmark; inspect saved worker logs")
    else:
        preview = read_json(output / "preview.json")
        if preview["config_fingerprint"] != generation_fingerprint(config):
            raise ValueError("Run preview again for this configuration")
        quality = read_json(output / "quality_review.json")
        if (quality.get("preview_session") != preview["session"] or not quality.get("acceptable")):
            raise ValueError("Review the EM vs DPM preview before generation")
        variant = f"em{config['sampler']['steps']}_{selected_precision}"
        stats = read_json(Path(preview["session"]) / "preview_statistics.json")
        if quality.get("variant") != variant or stats.get(variant, {}).get("status") != "finite":
            raise ValueError("Selected steps/precision must have a finite, visually reviewed preview")
        if config["mode"] not in ("SMOKE", "SMOKE TEST"):
            benchmark = read_json(output / "metrics" / "generation_benchmark.json")
            if benchmark["config_fingerprint"] != generation_fingerprint(config):
                raise ValueError("Benchmark configuration is stale")
            passed = [r for r in benchmark["results"] if r["status"] == "ok"
                      and r["gpus"] == gpus and r["batch_size"] == args.batch_size
                      and r["precision"] == precision_config(selected_precision)]
            if len(gpus) != 2 or not passed:
                raise ValueError("Selected batch size must pass the two-GPU benchmark")
        header = config["cache_header"]
        if header["uvit"] != preview["uvit"]:
            raise ValueError("Preview/cache U-ViT provenance mismatch")
        if (header["sampler"] != config["sampler"] or header["plan"] != sample_plan(
                config["class_ids"], *config["fake_counts"], seed=config["seed"])):
            raise ValueError("Cache plan/sampler differs from generation configuration")
        prepare_cache(config["fake_cache"], header)
        print(validate_cache(config["fake_cache"], header, require_complete=False), flush=True)
        try:
            run_workers(args.config, "generate", gpus, args.batch_size, session, selected_precision)
        finally:
            export_fake_snapshot(config)
        write_json(output / "metrics" / "fake_cache_integrity.json",
                   validate_cache(config["fake_cache"], header))


if __name__ == "__main__":
    main()
