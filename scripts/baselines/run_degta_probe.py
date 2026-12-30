#!/usr/bin/env python3
"""Full-graph memory scalability probe for DeGTA (2025, https://github.com/wangxiaotang0906/DeGTA).

Tests whether unmodified DeGTA fits in single-GPU HBM on a synthetic graph and
on snap-patents.
"""
import argparse
import contextlib
import io
import os
import sys
import time

import torch


def probe_real_dataset(degta_cls, dataset_dir: str, dataset_name: str, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    droot = os.path.join(dataset_dir, dataset_name)
    x_cpu = torch.load(os.path.join(droot, "x.pt"), map_location="cpu").float()
    edge_index_cpu = torch.load(os.path.join(droot, "edge_index.pt"), map_location="cpu")
    y_cpu = torch.load(os.path.join(droot, "y.pt"), map_location="cpu")
    n, f_in = int(x_cpu.shape[0]), int(x_cpu.shape[1])
    e = int(edge_index_cpu.shape[1])
    num_classes = int(y_cpu.max().item()) + 1
    del y_cpu

    k = 4
    model = degta_cls(
        ae_channel=f_in, K=k, ae_dim=64, pe_dim=8, se_dim=8, out_dim=num_classes, num_layers=2
    ).to(device)
    t0 = time.perf_counter()
    try:
        ae = x_cpu.to(device)
        pe = torch.randn(n, k, device=device)
        se = torch.randn(n, k, device=device)
        edge_index = edge_index_cpu.to(device)
        with contextlib.redirect_stdout(io.StringIO()):
            out = model(ae, pe, se, edge_index, K=k)
            out.sum().backward()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        print(
            f"[DeGTA-PROBE] {dataset_name:22s} N={n:8d} E={e:10d} F={f_in:3d} C={num_classes:2d} -> OK   "
            f"step={dt:.3f}s peak_alloc={alloc:.1f} MiB peak_res={res:.1f} MiB",
            flush=True,
        )
        return True
    except torch.cuda.OutOfMemoryError as exc:
        print(
            f"[DeGTA-PROBE] {dataset_name:22s} N={n:8d} E={e:10d} F={f_in:3d} C={num_classes:2d} -> OOM  "
            f"({str(exc).splitlines()[0]})",
            flush=True,
        )
        return False
    finally:
        del model
        torch.cuda.empty_cache()


def probe_synth(degta_cls, n: int, avg_deg: int, f_in: int, num_classes: int, device, label: str):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    k = 4
    model = degta_cls(
        ae_channel=f_in, K=k, ae_dim=64, pe_dim=8, se_dim=8, out_dim=num_classes, num_layers=2
    ).to(device)
    e = n * avg_deg
    t0 = time.perf_counter()
    try:
        ae = torch.randn(n, f_in, device=device)
        pe = torch.randn(n, k, device=device)
        se = torch.randn(n, k, device=device)
        edge_index = torch.stack(
            [torch.randint(0, n, (e,), device=device), torch.randint(0, n, (e,), device=device)],
            dim=0,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            out = model(ae, pe, se, edge_index, K=k)
            out.sum().backward()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        print(
            f"[DeGTA-PROBE] {label:22s} N={n:8d} E={e:10d} -> OK   "
            f"step={dt:.3f}s peak_alloc={alloc:.1f} MiB peak_res={res:.1f} MiB",
            flush=True,
        )
        return True
    except torch.cuda.OutOfMemoryError as exc:
        print(f"[DeGTA-PROBE] {label:22s} N={n:8d} E={e:10d} -> OOM  ({str(exc).splitlines()[0]})", flush=True)
        return False
    finally:
        del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="DeGTA single-GPU full-graph memory scalability probe.")
    parser.add_argument("--repo_dir", type=str, default="./baselines/DeGTA", help="Path to DeGTA repo.")
    parser.add_argument("--dataset_dir", type=str, default="./dataset", help="Preprocessed dataset root.")
    parser.add_argument("--dataset", type=str, default="snap-patents", help="Target dataset name.")
    args = parser.parse_args()

    sys.path.insert(0, os.path.join(os.path.abspath(args.repo_dir), "DeGTA", "models"))
    from model import DeGTA

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(
            f"[DeGTA-PROBE] GPU={torch.cuda.get_device_name(device)} "
            f"total={torch.cuda.get_device_properties(device).total_memory / (1024 ** 3):.2f} GiB",
            flush=True,
        )
    probe_synth(DeGTA, 2000, avg_deg=14, f_in=128, num_classes=40, device=device, label="synth_N2000")
    probe_real_dataset(DeGTA, args.dataset_dir, args.dataset, device)


if __name__ == "__main__":
    main()
