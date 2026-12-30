#!/usr/bin/env python3
"""Benchmark harness for Polynormer (ICLR 2024, https://github.com/cornell-zhang/Polynormer).

Imports the unmodified Polynormer class from --repo_dir/large_graph_exp/lg_model.py
and runs the two-stage local-then-global training protocol.
"""
import argparse
import copy
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.utils import add_self_loops, remove_self_loops, subgraph, to_undirected


def fix_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_local_dataset(dataset_dir: str, name: str):
    droot = os.path.join(dataset_dir, name)
    x = torch.load(os.path.join(droot, "x.pt"), map_location="cpu").float()
    edge_index = torch.load(os.path.join(droot, "edge_index.pt"), map_location="cpu").long()
    y = torch.load(os.path.join(droot, "y.pt"), map_location="cpu").reshape(-1).long()
    split_idx = torch.load(os.path.join(droot, "split_idx.pt"), map_location="cpu")
    if isinstance(split_idx, (list, tuple)):
        split_idx = split_idx[0]

    def _to_idx(v):
        t = v.detach().cpu().view(-1) if isinstance(v, torch.Tensor) else torch.tensor(v).view(-1)
        return torch.nonzero(t, as_tuple=False).view(-1).long() if t.dtype == torch.bool else t.long()

    return (
        x,
        edge_index,
        y,
        _to_idx(split_idx["train"]),
        _to_idx(split_idx.get("valid", split_idx.get("val"))),
        _to_idx(split_idx["test"]),
    )


@torch.no_grad()
def evaluate_full(model, x, edge_index, y, train_idx, valid_idx, test_idx, is_rocauc: bool, eval_on_cpu: bool, device):
    model.eval()
    if eval_on_cpu:
        model.cpu()
        out = model(x, edge_index)
        model.to(device)
    else:
        out = model(x, edge_index)

    def _score(idx):
        logits = out[idx]
        target = y[idx]
        if is_rocauc:
            probs = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            return float(roc_auc_score(target.detach().cpu().numpy(), probs))
        return float((logits.argmax(dim=1) == target).float().mean().item())

    return _score(train_idx), _score(valid_idx), _score(test_idx)


def probe_fullgraph_oom(model_ctor, x, edge_index, y, train_idx, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = model_ctor().to(device)
    try:
        out = model(x.to(device), edge_index.to(device))
        loss = F.cross_entropy(out[train_idx.to(device)], y.to(device)[train_idx.to(device)])
        loss.backward()
        torch.cuda.synchronize(device)
        alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        print(
            f"[FULLGRAPH-PROBE] FITS! peak_alloc={alloc:.1f} MiB ({alloc / 1024:.2f} GiB) "
            f"peak_res={res:.1f} MiB ({res / 1024:.2f} GiB)",
            flush=True,
        )
        return True
    except torch.cuda.OutOfMemoryError as exc:
        print(f"[FULLGRAPH-PROBE] OOM! ({str(exc).splitlines()[0]})", flush=True)
        return False
    finally:
        del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Polynormer single-GPU benchmark wrapper.")
    parser.add_argument("--repo_dir", type=str, default="./baselines/Polynormer", help="Path to Polynormer repo.")
    parser.add_argument("--dataset_dir", type=str, default="./dataset", help="Preprocessed dataset root.")
    parser.add_argument("--dataset", type=str, required=True, choices=["genius", "snap-patents", "ogbn-arxiv", "ogbn-products"])
    parser.add_argument("--tag", type=str, default="default")
    parser.add_argument("--mode", type=str, default="full", choices=["full", "minibatch", "auto"])
    parser.add_argument("--batch_size", type=int, default=550000)
    parser.add_argument("--hidden_channels", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=1)
    parser.add_argument("--local_layers", type=int, default=7)
    parser.add_argument("--global_layers", type=int, default=2)
    parser.add_argument("--local_epochs", type=int, default=500)
    parser.add_argument("--global_epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--in_dropout", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--global_dropout", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--pre_ln", action="store_true")
    parser.add_argument("--post_bn", action="store_true")
    parser.add_argument("--local_attn", action="store_true")
    parser.add_argument("--eval_step", type=int, default=10)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep_directed", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, os.path.join(os.path.abspath(args.repo_dir), "large_graph_exp"))
    from lg_model import Polynormer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)

    print("========================", flush=True)
    print(f"[CONFIG] {args}", flush=True)

    t0 = time.perf_counter()
    x, edge_index, y, train_idx, valid_idx, test_idx = load_local_dataset(args.dataset_dir, args.dataset)
    n, d = x.shape
    c = int(y.max().item()) + 1
    is_rocauc = args.dataset == "genius"

    if not args.keep_directed:
        edge_index = to_undirected(edge_index, num_nodes=n)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=n)
    print(
        f"[DATA] {args.dataset} N={n} E_proc={edge_index.shape[1]} F={d} C={c} "
        f"train={len(train_idx)} val={len(valid_idx)} test={len(test_idx)} load={time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    def make_model():
        return Polynormer(
            d,
            args.hidden_channels,
            c,
            local_layers=args.local_layers,
            global_layers=args.global_layers,
            in_dropout=args.in_dropout,
            dropout=args.dropout,
            global_dropout=args.global_dropout,
            heads=args.num_heads,
            beta=args.beta,
            pre_ln=args.pre_ln,
            post_bn=args.post_bn,
            local_attn=args.local_attn,
        )

    use_minibatch = args.mode == "minibatch"
    if args.mode == "auto":
        use_minibatch = not probe_fullgraph_oom(make_model, x, edge_index, y, train_idx, device)
        print(f"[MODE] Selected mode={'minibatch' if use_minibatch else 'full'}", flush=True)

    local_test_list, final_test_list, final_val_list, wall_list, alloc_list, res_list = [], [], [], [], [], []
    train_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[train_idx] = True

    if not use_minibatch:
        x_dev, ei_dev, y_dev = x.to(device), edge_index.to(device), y.to(device)
        tr_dev, va_dev, te_dev = train_idx.to(device), valid_idx.to(device), test_idx.to(device)

    total_epochs = args.local_epochs + args.global_epochs
    for run_idx in range(args.runs):
        fix_seed(args.seed + run_idx)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        model = make_model().to(device)
        model._global = False
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        best_val_local, best_test_local, best_state_local = -1.0, -1.0, None
        best_val, best_test, best_ep = -1.0, -1.0, 0

        torch.cuda.synchronize(device)
        t_run0 = time.perf_counter()
        num_batch = n // args.batch_size + 1

        for epoch in range(total_epochs):
            if epoch == args.local_epochs and args.global_epochs > 0:
                print(
                    f"[run={run_idx}] Switching to GLOBAL attention at ep={epoch} "
                    f"(best_local_val={best_val_local * 100:.2f}%, best_local_test={best_test_local * 100:.2f}%)",
                    flush=True,
                )
                if best_state_local is not None:
                    model.load_state_dict(best_state_local)
                model._global = True
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

            model.train()
            if not use_minibatch:
                optimizer.zero_grad()
                out = model(x_dev, ei_dev)
                loss = F.cross_entropy(out[tr_dev], y_dev[tr_dev])
                loss.backward()
                optimizer.step()
                loss_val = float(loss.item())
            else:
                loss_sum = 0.0
                idx = torch.randperm(n)
                for bi in range(num_batch):
                    idx_i = idx[bi * args.batch_size : (bi + 1) * args.batch_size]
                    if idx_i.numel() == 0:
                        continue
                    tmask_i = train_mask[idx_i]
                    if not tmask_i.any():
                        continue
                    x_i = x[idx_i].to(device)
                    ei_i, _ = subgraph(idx_i, edge_index, num_nodes=n, relabel_nodes=True)
                    optimizer.zero_grad()
                    out_i = model(x_i, ei_i.to(device))
                    loss = F.cross_entropy(out_i[tmask_i.to(device)], y[idx_i].to(device)[tmask_i.to(device)])
                    loss.backward()
                    optimizer.step()
                    loss_sum += float(loss.item())
                loss_val = loss_sum / max(1, num_batch)

            if (epoch + 1) % args.eval_step == 0 or epoch == args.local_epochs - 1 or epoch == total_epochs - 1:
                if use_minibatch:
                    tr_s, va_s, te_s = evaluate_full(
                        model, x, edge_index, y, train_idx, valid_idx, test_idx, is_rocauc, True, device
                    )
                else:
                    tr_s, va_s, te_s = evaluate_full(
                        model, x_dev, ei_dev, y_dev, tr_dev, va_dev, te_dev, is_rocauc, False, device
                    )
                if epoch < args.local_epochs and va_s > best_val_local:
                    best_val_local, best_test_local = va_s, te_s
                    best_state_local = copy.deepcopy(model.state_dict())
                if va_s > best_val:
                    best_val, best_test, best_ep = va_s, te_s, epoch + 1
                if (epoch + 1) % max(50, args.eval_step) == 0 or epoch == args.local_epochs - 1 or epoch == total_epochs - 1:
                    phase = "GLOBAL" if model._global else "LOCAL"
                    print(
                        f"[run={run_idx} ep={epoch + 1:04d} {phase:6s}] loss={loss_val:.4f} "
                        f"tr={tr_s * 100:.2f}% val={va_s * 100:.2f}% test={te_s * 100:.2f}% "
                        f"| best_val={best_val * 100:.2f}% best_test={best_test * 100:.2f}% (ep={best_ep}) "
                        f"elapsed={time.perf_counter() - t_run0:.1f}s",
                        flush=True,
                    )

        torch.cuda.synchronize(device)
        wall = time.perf_counter() - t_run0
        alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        local_test_list.append(best_test_local * 100.0)
        final_test_list.append(best_test * 100.0)
        final_val_list.append(best_val * 100.0)
        wall_list.append(wall)
        alloc_list.append(alloc)
        res_list.append(res)
        del model, optimizer, best_state_local
        torch.cuda.empty_cache()

    print("========================================", flush=True)
    print(
        f"[SUMMARY] dataset={args.dataset} tag={args.tag} mode={'mb' if use_minibatch else 'full'} runs={args.runs} "
        f"local_test={np.mean(local_test_list):.2f}±{np.std(local_test_list):.2f}% "
        f"overall_test={np.mean(final_test_list):.2f}±{np.std(final_test_list):.2f}% "
        f"overall_val={np.mean(final_val_list):.2f}±{np.std(final_val_list):.2f}% "
        f"wall={np.mean(wall_list):.2f}s ({np.mean(wall_list) / 3600:.4f}h) "
        f"peak_alloc={np.max(alloc_list):.1f} MiB peak_res={np.max(res_list):.1f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
