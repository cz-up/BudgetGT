#!/usr/bin/env python3
"""Benchmark harness for SGFormer (NeurIPS 2023, https://github.com/qitianwu/SGFormer).

Imports the unmodified SGFormer implementation from --repo_dir/large/ours.py
and evaluates full-graph or mini-batch training on preprocessed local datasets.
"""
import argparse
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
    parser = argparse.ArgumentParser(description="SGFormer single-GPU benchmark wrapper.")
    parser.add_argument("--repo_dir", type=str, default="./baselines/SGFormer", help="Path to SGFormer repo.")
    parser.add_argument("--dataset_dir", type=str, default="./dataset", help="Preprocessed dataset root.")
    parser.add_argument("--dataset", type=str, required=True, choices=["genius", "snap-patents", "ogbn-arxiv", "ogbn-products"])
    parser.add_argument("--tag", type=str, default="default")
    parser.add_argument("--mode", type=str, default="auto", choices=["full", "minibatch", "auto"])
    parser.add_argument("--batch_size", type=int, default=100000)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--gnn_num_layers", type=int, default=2)
    parser.add_argument("--gnn_dropout", type=float, default=0.0)
    parser.add_argument("--gnn_weight_decay", type=float, default=0.0)
    parser.add_argument("--gnn_use_init", action="store_true")
    parser.add_argument("--trans_num_layers", type=int, default=1)
    parser.add_argument("--trans_num_heads", type=int, default=1)
    parser.add_argument("--trans_dropout", type=float, default=0.0)
    parser.add_argument("--trans_weight_decay", type=float, default=0.0)
    parser.add_argument("--graph_weight", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--mb_epochs", type=int, default=500)
    parser.add_argument("--eval_step", type=int, default=10)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seeds", type=str, default="0,1,42")
    parser.add_argument("--keep_directed", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, os.path.join(os.path.abspath(args.repo_dir), "large"))
    from ours import SGFormer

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
        return SGFormer(
            in_channels=d,
            hidden_channels=args.hidden_channels,
            out_channels=c,
            trans_num_layers=args.trans_num_layers,
            trans_num_heads=args.trans_num_heads,
            trans_dropout=args.trans_dropout,
            trans_use_bn=True,
            trans_use_residual=True,
            trans_use_weight=True,
            trans_use_act=False,
            gnn_num_layers=args.gnn_num_layers,
            gnn_dropout=args.gnn_dropout,
            gnn_use_weight=True,
            gnn_use_init=args.gnn_use_init,
            gnn_use_bn=True,
            gnn_use_residual=True,
            gnn_use_act=True,
            use_graph=True,
            graph_weight=args.graph_weight,
            aggregate="add",
        )

    use_full = args.mode == "full"
    if args.mode == "auto":
        use_full = probe_fullgraph_oom(make_model, x, edge_index, y, train_idx, device)

    mode_str = "full" if use_full else "mb"
    total_epochs = args.epochs if use_full else args.mb_epochs
    print(f"[MODE] selected={mode_str} epochs={total_epochs}", flush=True)

    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()][: args.runs]
    while len(seed_list) < args.runs:
        seed_list.append(seed_list[-1] + 1)

    if use_full:
        x_dev, ei_dev, y_dev = x.to(device), edge_index.to(device), y.to(device)
        tr_dev, va_dev, te_dev = train_idx.to(device), valid_idx.to(device), test_idx.to(device)
    else:
        train_mask_cpu = torch.zeros(n, dtype=torch.bool)
        train_mask_cpu[train_idx] = True

    val_scores, test_scores, walls, peak_allocs, peak_ress = [], [], [], [], []
    for r_idx, seed in enumerate(seed_list):
        fix_seed(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        model = make_model().to(device)
        optimizer = torch.optim.Adam(
            [
                {"params": model.params1, "weight_decay": args.trans_weight_decay},
                {"params": model.params2, "weight_decay": args.gnn_weight_decay},
            ],
            lr=args.lr,
        )

        best_val, best_test, best_ep = -1.0, -1.0, 0
        t_start = time.perf_counter()

        for epoch in range(1, total_epochs + 1):
            model.train()
            if use_full:
                optimizer.zero_grad()
                out = model(x_dev, ei_dev)
                loss = F.cross_entropy(out[tr_dev], y_dev[tr_dev])
                loss.backward()
                optimizer.step()
                ep_loss = float(loss.item())
            else:
                perm = torch.randperm(n)
                num_batch = (n + args.batch_size - 1) // args.batch_size
                loss_sum, steps = 0.0, 0
                for bi in range(num_batch):
                    idx_i = perm[bi * args.batch_size : (bi + 1) * args.batch_size]
                    tm_i = train_mask_cpu[idx_i]
                    if not bool(tm_i.any()):
                        continue
                    x_i = x[idx_i].to(device)
                    ei_i, _ = subgraph(idx_i, edge_index, num_nodes=n, relabel_nodes=True)
                    optimizer.zero_grad()
                    out_i = model(x_i, ei_i.to(device))
                    loss_i = F.cross_entropy(out_i[tm_i.to(device)], y[idx_i].to(device)[tm_i.to(device)])
                    loss_i.backward()
                    optimizer.step()
                    loss_sum += float(loss_i.item())
                    steps += 1
                ep_loss = loss_sum / max(steps, 1)

            if epoch % args.eval_step == 0 or epoch == total_epochs:
                if use_full:
                    tr_s, va_s, te_s = evaluate_full(
                        model, x_dev, ei_dev, y_dev, tr_dev, va_dev, te_dev, is_rocauc, False, device
                    )
                else:
                    tr_s, va_s, te_s = evaluate_full(
                        model, x, edge_index, y, train_idx, valid_idx, test_idx, is_rocauc, True, device
                    )
                if va_s > best_val:
                    best_val, best_test, best_ep = va_s, te_s, epoch
                if epoch % (args.eval_step * 5) == 0 or epoch == total_epochs:
                    print(
                        f"[run={r_idx} seed={seed} ep={epoch:04d}] loss={ep_loss:.4f} "
                        f"tr={tr_s * 100:.2f}% val={va_s * 100:.2f}% test={te_s * 100:.2f}% | "
                        f"best_val={best_val * 100:.2f}% best_test={best_test * 100:.2f}% (ep={best_ep}) "
                        f"elapsed={time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )

        torch.cuda.synchronize(device)
        wall = time.perf_counter() - t_start
        alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        val_scores.append(best_val * 100.0)
        test_scores.append(best_test * 100.0)
        walls.append(wall)
        peak_allocs.append(alloc)
        peak_ress.append(res)
        print(
            f"[RUN {r_idx} seed={seed}] best_val={best_val * 100:.2f}% best_test={best_test * 100:.2f}% "
            f"(ep={best_ep}) wall={wall:.2f}s peak_alloc={alloc:.1f} MiB peak_res={res:.1f} MiB",
            flush=True,
        )

    print("========================================", flush=True)
    print(
        f"[SUMMARY] dataset={args.dataset} tag={args.tag} mode={mode_str} runs={len(seed_list)} "
        f"test={np.mean(test_scores):.2f}±{np.std(test_scores):.2f}% "
        f"val={np.mean(val_scores):.2f}±{np.std(val_scores):.2f}% "
        f"wall={np.mean(walls):.2f}s ({np.mean(walls) / 60:.2f}m) "
        f"peak_alloc={np.mean(peak_allocs):.1f} MiB peak_res={np.mean(peak_ress):.1f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
