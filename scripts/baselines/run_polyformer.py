#!/usr/bin/env python3
"""Benchmark harness for PolyFormer (2024, https://github.com/air029/PolyFormer).

Imports the unmodified PolyFormer model from
--repo_dir/node_classification_large_graph/mymodels_large.py and runs
K-step normalized-adjacency preprocessing followed by mini-batch training.
"""
import argparse
import os
import random
import resource
import sys
import time
import uuid

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.utils import to_undirected


def sys_normalized_adjacency_i(adj):
    adj = sp.coo_matrix(adj)
    adj = adj + sp.eye(adj.shape[0])
    row_sum = np.array(adj.sum(1))
    row_sum = (row_sum == 0) * 1 + row_sum
    d_inv_sqrt = np.power(row_sum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt).tocoo()


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    return torch.sparse_coo_tensor(indices, values, torch.Size(sparse_mx.shape), dtype=torch.float32).coalesce()


def load_raw_dataset(dataset_dir: str, name: str):
    droot = os.path.join(dataset_dir, name)
    if os.path.exists(os.path.join(droot, "x.pt")):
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
    if name in ("ogbn-arxiv", "ogbn-products"):
        from ogb.nodeproppred.dataset_pyg import PygNodePropPredDataset

        dataset = PygNodePropPredDataset(name=name, root=dataset_dir)
        data = dataset[0]
        split_idx = dataset.get_idx_split()
        return (
            data.x.float(),
            data.edge_index.long(),
            data.y.reshape(-1).long(),
            split_idx["train"],
            split_idx["valid"],
            split_idx["test"],
        )
    raise ValueError(f"Dataset files not found under {droot}")


def cache_paths(cache_dir: str, dataset: str, k_steps: int, base: str):
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"{dataset}_K{k_steps}_{base}"
    return (
        os.path.join(cache_dir, f"prep_{tag}.pt"),
        os.path.join(cache_dir, f"prep_{tag}_meta.txt"),
    )


def prepare_polynomial_features(dataset_dir: str, dataset: str, k_steps: int, base: str, cache_dir: str, force: bool = False):
    pt_path, meta_path = cache_paths(cache_dir, dataset, k_steps, base)
    if (not force) and os.path.exists(pt_path) and os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            prep_wall = float(f.read().strip())
        print(f"[PREP-CACHE] Loaded cached {pt_path} (recorded prep_wall={prep_wall:.2f}s)", flush=True)
        return torch.load(pt_path, map_location="cpu"), prep_wall

    t0 = time.perf_counter()
    x, edge_index, y, train_idx, valid_idx, test_idx = load_raw_dataset(dataset_dir, dataset)
    n = x.shape[0]
    print(f"[PREP] {dataset}: loaded N={n} E={edge_index.shape[1]} F={x.shape[1]} in {time.perf_counter() - t0:.2f}s", flush=True)

    t_prop0 = time.perf_counter()
    edge_index = to_undirected(edge_index, num_nodes=n)
    row, col = edge_index[0].numpy(), edge_index[1].numpy()
    adj_mat = sp.csr_matrix((np.ones(row.shape[0], dtype=np.float32), (row, col)), shape=(n, n))
    del row, col, edge_index

    adj_t = sparse_mx_to_torch_sparse_tensor(sys_normalized_adjacency_i(adj_mat))
    del adj_mat

    list_train, list_valid, list_test = [x[train_idx].clone()], [x[valid_idx].clone()], [x[test_idx].clone()]
    t_cur = x
    for k in range(1, k_steps + 1):
        t_next = torch.spmm(adj_t, t_cur)
        list_train.append(t_next[train_idx].clone())
        list_valid.append(t_next[valid_idx].clone())
        list_test.append(t_next[test_idx].clone())
        t_cur = t_next
        print(f"[PREP] {dataset}: hop {k}/{k_steps} done ({time.perf_counter() - t_prop0:.2f}s)", flush=True)

    prep_wall = time.perf_counter() - t_prop0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    blob = {
        "train_data": list_train,
        "valid_data": list_valid,
        "test_data": list_test,
        "train_labels": y[train_idx].clone(),
        "valid_labels": y[valid_idx].clone(),
        "test_labels": y[test_idx].clone(),
        "num_features": int(x.shape[1]),
        "num_classes": int(y.max().item()) + 1,
    }
    torch.save(blob, pt_path)
    with open(meta_path, "w") as f:
        f.write(f"{prep_wall:.4f}\n")
    print(f"[PREP-DONE] {dataset} K={k_steps} prep_wall={prep_wall:.2f}s peak_cpu_rss={rss_mib:.1f} MiB", flush=True)
    return blob, prep_wall


def reset_random_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_batches(num_sample: int, batch_size: int):
    return [(i, min(i + batch_size, num_sample)) for i in range(0, num_sample, batch_size)]


def eval_split(model, data_list, labels, batches, is_genius: bool):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    probs_all, labels_all = [], []
    with torch.no_grad():
        for st, end in batches:
            out = model(data_list, st, end)
            y_b = labels[st:end]
            if is_genius:
                loss = F.cross_entropy(out, y_b)
                probs_all.append(F.softmax(out, dim=1)[:, 1].detach().cpu().numpy())
                labels_all.append(y_b.detach().cpu().numpy())
            else:
                loss = F.nll_loss(out, y_b)
                correct += int((out.argmax(dim=1) == y_b).sum().item())
            total_loss += float(loss.item()) * (end - st)
            total += end - st
    avg_loss = total_loss / max(1, total)
    metric = float(roc_auc_score(np.concatenate(labels_all), np.concatenate(probs_all))) if is_genius else float(correct) / max(1, total)
    return avg_loss, metric


def main():
    parser = argparse.ArgumentParser(description="PolyFormer single-GPU benchmark wrapper.")
    parser.add_argument("--repo_dir", type=str, default="./baselines/PolyFormer", help="Path to PolyFormer repo.")
    parser.add_argument("--dataset_dir", type=str, default="./dataset", help="Preprocessed dataset root.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--prep_only", action="store_true")
    parser.add_argument("--force_prep", action="store_true")
    parser.add_argument("--cache_dir", type=str, default="./polyformer_cache")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--attn_lr", type=float, default=0.01)
    parser.add_argument("--attn_wd", type=float, default=0.001)
    parser.add_argument("--early_stopping", type=int, default=250)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--dprate", type=float, default=0.6)
    parser.add_argument("--n_head", type=int, default=8)
    parser.add_argument("--d_ffn", type=int, default=512)
    parser.add_argument("--q", type=float, default=2.0)
    parser.add_argument("--multi", type=float, default=0.5)
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--nlayer", type=int, default=2)
    parser.add_argument("--base", type=str, choices=["mono", "cheb"], default="mono")
    parser.add_argument("--device_idx", type=int, default=0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=10000)
    parser.add_argument("--tag", type=str, default="default")
    args = parser.parse_args()

    poly_dir = os.path.join(os.path.abspath(args.repo_dir), "node_classification_large_graph")
    sys.path.insert(0, poly_dir)
    from mymodels_large import PolyFormer

    print("========================", flush=True)
    print(f"[CONFIG] {args}", flush=True)

    blob, prep_wall = prepare_polynomial_features(
        args.dataset_dir, args.dataset, args.K, args.base, args.cache_dir, force=args.force_prep
    )
    if args.prep_only:
        return

    device = torch.device(f"cuda:{args.device_idx}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
    is_genius = args.dataset == "genius"
    args.num_features = blob["num_features"]
    args.num_classes = blob["num_classes"]
    args.num_labels = blob["num_classes"]

    ckpt_dir = os.path.join(args.cache_dir, "pretrained")
    os.makedirs(ckpt_dir, exist_ok=True)

    test_metrics, val_metrics, train_walls, test_walls = [], [], [], []
    train_peak_allocs, overall_peak_allocs, overall_peak_res, epochs_ran = [], [], [], []

    for run_idx in range(args.runs):
        reset_random_seeds(run_idx)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        train_data = [m.to(device) for m in blob["train_data"][: args.K + 1]]
        valid_data = [m.to(device) for m in blob["valid_data"][: args.K + 1]]
        test_data = [m.to(device) for m in blob["test_data"][: args.K + 1]]
        train_labels = blob["train_labels"].to(device)
        valid_labels = blob["valid_labels"].to(device)
        test_labels = blob["test_labels"].to(device)

        model = PolyFormer(None, args).to(device)
        parameters = [
            {"params": param, "lr": args.attn_lr, "weight_decay": args.attn_wd}
            if "attnmodule" in pname
            else {"params": param, "lr": args.lr, "weight_decay": args.weight_decay}
            for pname, param in model.named_parameters()
        ]
        optimizer = torch.optim.Adam(parameters)

        bat_train = create_batches(train_data[0].shape[0], args.batch_size)
        bat_val = create_batches(valid_data[0].shape[0], args.batch_size)
        bat_test = create_batches(test_data[0].shape[0], args.batch_size)

        ckpt_file = os.path.join(ckpt_dir, f"{args.dataset}_{args.tag}_{uuid.uuid4().hex}.pt")
        bad_counter, best_epoch, best_val, ep_count = 0, 0, -1.0, 0

        torch.cuda.synchronize(device)
        t_train0 = time.perf_counter()
        for epoch in range(args.epochs):
            ep_count = epoch + 1
            model.train()
            random.shuffle(bat_train)
            for st, end in bat_train:
                optimizer.zero_grad()
                out = model(train_data, st, end)
                loss = F.cross_entropy(out, train_labels[st:end]) if is_genius else F.nll_loss(out, train_labels[st:end])
                loss.backward()
                optimizer.step()

            val_loss, val_score = eval_split(model, valid_data, valid_labels, bat_val, is_genius)
            if val_score > best_val:
                best_val, best_epoch, bad_counter = val_score, epoch, 0
                torch.save(model.state_dict(), ckpt_file)
            else:
                bad_counter += 1

            if (epoch + 1) % 50 == 0 or bad_counter == args.early_stopping:
                print(
                    f"[run={run_idx} ep={epoch + 1:04d}] val_loss={val_loss:.4f} "
                    f"val={val_score * 100:.2f}% best_val={best_val * 100:.2f}% (best_ep={best_epoch}) "
                    f"elapsed={time.perf_counter() - t_train0:.1f}s",
                    flush=True,
                )
            if bad_counter >= args.early_stopping:
                break

        torch.cuda.synchronize(device)
        train_wall = time.perf_counter() - t_train0
        train_peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        t_test0 = time.perf_counter()
        model.load_state_dict(torch.load(ckpt_file, map_location=device))
        _, test_score = eval_split(model, test_data, test_labels, bat_test, is_genius)
        torch.cuda.synchronize(device)
        test_wall = time.perf_counter() - t_test0

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        try:
            os.remove(ckpt_file)
        except OSError:
            pass

        val_metrics.append(best_val * 100.0)
        test_metrics.append(test_score * 100.0)
        train_walls.append(train_wall)
        test_walls.append(test_wall)
        train_peak_allocs.append(train_peak_alloc)
        overall_peak_allocs.append(peak_alloc)
        overall_peak_res.append(peak_res)
        epochs_ran.append(ep_count)
        del train_data, valid_data, test_data, train_labels, valid_labels, test_labels, model, optimizer
        torch.cuda.empty_cache()

    mean_train_wall = float(np.mean(train_walls))
    mean_test_wall = float(np.mean(test_walls))
    total_1run = prep_wall + mean_train_wall + mean_test_wall
    print("========================================", flush=True)
    print(
        f"[SUMMARY] dataset={args.dataset} tag={args.tag} K={args.K} runs={args.runs} "
        f"test={np.mean(test_metrics):.2f}±{np.std(test_metrics):.2f}% "
        f"val={np.mean(val_metrics):.2f}±{np.std(val_metrics):.2f}% "
        f"prep_wall={prep_wall:.2f}s train_wall={mean_train_wall:.2f}s "
        f"total_1run={total_1run:.2f}s ({total_1run / 3600:.4f}h) "
        f"peak_alloc={np.max(overall_peak_allocs):.1f} MiB peak_res={np.max(overall_peak_res):.1f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
