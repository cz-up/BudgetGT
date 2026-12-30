"""Dataset download and preprocessing utilities for node classification benchmarks."""

import argparse
import json
import os
import pickle as pkl
import shutil

import numpy as np
import scipy.io
import scipy.sparse as sp
import torch
import torch_geometric.transforms as T
from ogb.nodeproppred import NodePropPredDataset
from torch_geometric.datasets import (
    Amazon,
    CitationFull,
    Coauthor,
    HeterophilousGraphDataset,
    Planetoid,
)
from torch_geometric.utils import coalesce


def _load_linkx_mat(mat_path: str, label_key: str):
    """Load a LINKX-format .mat file (edge_index, node_feat, label_key)."""
    fulldata = scipy.io.loadmat(mat_path)
    edge_index = torch.as_tensor(fulldata["edge_index"], dtype=torch.long)

    node_feat = fulldata["node_feat"]
    if sp.issparse(node_feat):
        node_feat = node_feat.toarray()
    data_x = torch.as_tensor(np.asarray(node_feat), dtype=torch.float32)

    label = np.asarray(fulldata[label_key]).reshape(-1)
    data_y = torch.as_tensor(label, dtype=torch.long)
    return data_x, edge_index, data_y


def rand_train_test_idx(
    label: torch.Tensor,
    train_prop: float,
    valid_prop: float,
    rng: np.random.RandomState,
    ignore_negative: bool = True,
) -> dict:
    """Create a reproducible random train/valid/test split following LINKX conventions."""
    if ignore_negative:
        labeled_nodes = torch.where(label != -1)[0]
    else:
        labeled_nodes = torch.arange(label.shape[0])

    n = labeled_nodes.shape[0]
    train_num = int(n * train_prop)
    valid_num = int(n * valid_prop)
    perm = torch.as_tensor(rng.permutation(n))

    return {
        "train": labeled_nodes[perm[:train_num]].to(torch.long),
        "valid": labeled_nodes[perm[train_num : train_num + valid_num]].to(torch.long),
        "test": labeled_nodes[perm[train_num + valid_num :]].to(torch.long),
    }


def _resolve_mat_path(dataset_dir: str, dataset_name: str, mat_filename: str) -> str:
    mat_path = os.path.join(dataset_dir, dataset_name, mat_filename)
    if os.path.exists(mat_path):
        return mat_path

    fallback_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", mat_filename)
    if os.path.exists(fallback_path):
        return fallback_path

    raise FileNotFoundError(
        f"{mat_filename} not found at {mat_path} or {fallback_path}. "
        "Download it from the official source and place it in one of these locations."
    )


def _download_gdrive_file(file_id: str, out_path: str, force: bool = False) -> None:
    if os.path.exists(out_path) and not force:
        return
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError("gdown is required to download this file (pip install gdown).") from exc

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    downloaded = gdown.download(id=file_id, output=out_path, quiet=False)
    if downloaded is None or not os.path.exists(out_path):
        raise RuntimeError(f"Failed to download {out_path} from Google Drive (id={file_id}).")


def _resolve_raw_dataset_dir(dataset_dir: str, dataset_name: str, required_files) -> str:
    """Locate a directory containing all required raw files for a dataset."""
    candidate = os.path.join(dataset_dir, dataset_name)
    if all(os.path.exists(os.path.join(candidate, fname)) for fname in required_files):
        return candidate

    fallback_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", dataset_name)
    if all(os.path.exists(os.path.join(fallback_dir, fname)) for fname in required_files):
        return fallback_dir

    raise FileNotFoundError(
        f"Raw files {list(required_files)} not found under {candidate} or {fallback_dir}."
    )


def _mask_to_index(mask: torch.Tensor, split_id: int = 0) -> torch.Tensor:
    if mask.dim() == 2:
        if split_id < 0 or split_id >= mask.size(1):
            raise ValueError(f"split_id={split_id} out of range for mask with {mask.size(1)} splits")
        mask = mask[:, split_id]
    return torch.nonzero(mask.to(torch.bool), as_tuple=True)[0]


def get_dataset(dataset_name: str, split_id: int = 0, dataset_dir: str = "./dataset") -> None:
    """Preprocess a dataset into x.pt, y.pt, edge_index.pt, and split_idx.pt."""
    print(f"Preparing dataset {dataset_name}...")
    out_dir = os.path.join(dataset_dir, dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    split_idx = None

    if dataset_name in ("cora", "citeseer", "pubmed"):
        data = Planetoid(root=dataset_dir, name=dataset_name)[0]
        data_x, data_y, edge_index = data.x, data.y, data.edge_index

    elif dataset_name == "dblp":
        data = CitationFull(root=dataset_dir, name=dataset_name, transform=T.NormalizeFeatures())[0]
        data_x, data_y, edge_index = data.x, data.y, data.edge_index

    elif dataset_name in ("CS", "Physics"):
        data = Coauthor(root=dataset_dir, name=dataset_name, transform=T.NormalizeFeatures())[0]
        data_x, data_y, edge_index = data.x, data.y, data.edge_index

    elif dataset_name == "Photo":
        data = Amazon(root=dataset_dir, name=dataset_name)[0]
        data_x, data_y, edge_index = data.x, data.y, data.edge_index

    elif dataset_name == "aminer":
        with open(os.path.join(out_dir, f"{dataset_name}.adj.sp.pkl"), "rb") as f:
            adj = pkl.load(f)
        with open(os.path.join(out_dir, f"{dataset_name}.features.pkl"), "rb") as f:
            data_x = torch.tensor(pkl.load(f), dtype=torch.float32)
        with open(os.path.join(out_dir, f"{dataset_name}.labels.pkl"), "rb") as f:
            data_y = torch.argmax(torch.tensor(pkl.load(f)), dim=-1)
        row, col = adj.nonzero()
        edge_index = coalesce(
            torch.stack([torch.from_numpy(row).to(torch.long), torch.from_numpy(col).to(torch.long)], dim=0),
            num_nodes=data_x.size(0),
        )

    elif dataset_name in ("reddit", "Amazon2M"):
        adj = sp.load_npz(os.path.join(out_dir, f"{dataset_name}_adj.npz"))
        data_x = torch.tensor(np.load(os.path.join(out_dir, f"{dataset_name}_feat.npy")), dtype=torch.float32)
        data_y = torch.argmax(torch.tensor(np.load(os.path.join(out_dir, f"{dataset_name}_labels.npy"))), dim=-1)
        row, col = adj.nonzero()
        edge_index = coalesce(
            torch.stack([torch.from_numpy(row).to(torch.long), torch.from_numpy(col).to(torch.long)], dim=0),
            num_nodes=data_x.size(0),
        )

    elif dataset_name == "amazon":
        raw_dir = _resolve_raw_dataset_dir(dataset_dir, dataset_name, ("adj_full.npz", "feats.npy", "labels.npy"))
        adj = sp.load_npz(os.path.join(raw_dir, "adj_full.npz"))
        data_x = torch.tensor(np.load(os.path.join(raw_dir, "feats.npy")), dtype=torch.float32)
        data_y = torch.argmax(torch.tensor(np.load(os.path.join(raw_dir, "labels.npy"))), dim=-1)
        row, col = adj.nonzero()
        edge_index = coalesce(
            torch.stack([torch.from_numpy(row).to(torch.long), torch.from_numpy(col).to(torch.long)], dim=0),
            num_nodes=data_x.size(0),
        )
        role_path = os.path.join(raw_dir, "role.json")
        _download_gdrive_file("1npK9xlmbnjNkV80hK2Q68wTEVOFjnt4K", role_path)
        with open(role_path, "r", encoding="utf-8") as f:
            role = json.load(f)
        split_idx = {
            "train": torch.as_tensor(role["tr"], dtype=torch.long),
            "valid": torch.as_tensor(role["va"], dtype=torch.long),
            "test": torch.as_tensor(role["te"], dtype=torch.long),
        }
        output_role_path = os.path.join(out_dir, "role.json")
        if os.path.abspath(output_role_path) != os.path.abspath(role_path):
            shutil.copyfile(role_path, output_role_path)

    elif dataset_name == "pokec":
        mat_path = _resolve_mat_path(dataset_dir, dataset_name, "pokec.mat")
        data_x, edge_index, data_y = _load_linkx_mat(mat_path, label_key="label")

    elif dataset_name == "snap-patents":
        mat_path = _resolve_mat_path(dataset_dir, dataset_name, "snap_patents.mat")
        data_x, edge_index, data_y = _load_linkx_mat(mat_path, label_key="years")

    elif dataset_name == "genius":
        mat_path = _resolve_mat_path(dataset_dir, dataset_name, "genius.mat")
        data_x, edge_index, data_y = _load_linkx_mat(mat_path, label_key="label")
        genius_num_splits = 5
        if split_id < 0 or split_id >= genius_num_splits:
            raise ValueError(f"split_id={split_id} out of range for {genius_num_splits} genius splits")
        split_list = [
            rand_train_test_idx(data_y, train_prop=0.5, valid_prop=0.25, rng=np.random.RandomState(i))
            for i in range(genius_num_splits)
        ]
        torch.save(split_list, os.path.join(out_dir, "split_idx_all.pt"))
        split_idx = split_list[split_id]

    elif dataset_name == "ogbn-papers100M":
        ogb_dataset = NodePropPredDataset(name=dataset_name, root=dataset_dir)
        split_idx = ogb_dataset.get_idx_split()
        data_y = torch.as_tensor(ogb_dataset.labels).squeeze(1)
        data_x = torch.as_tensor(ogb_dataset.graph["node_feat"])
        edge_index = torch.as_tensor(ogb_dataset.graph["edge_index"])
        if torch.is_floating_point(data_y):
            data_y = torch.nan_to_num(data_y, nan=-1.0)
        else:
            nan_mask = torch.isnan(data_y)
            if nan_mask.any():
                data_y = data_y.masked_fill(nan_mask, -1)
        data_y = data_y.to(torch.long)

    elif dataset_name in ("ogbn-arxiv", "ogbn-products"):
        ogb_dataset = NodePropPredDataset(name=dataset_name, root=dataset_dir)
        split_idx = ogb_dataset.get_idx_split()
        data_y = torch.as_tensor(ogb_dataset.labels).squeeze(1)
        data_x = torch.as_tensor(ogb_dataset.graph["node_feat"])
        edge_index = torch.as_tensor(ogb_dataset.graph["edge_index"])

    elif dataset_name in ("roman-empire", "amazon-ratings", "minesweeper", "tolokers", "questions"):
        pyg_name = dataset_name.capitalize()
        pyg_data = HeterophilousGraphDataset(root=dataset_dir, name=pyg_name)[0]
        data_x = pyg_data.x.to(torch.float32)
        data_y = pyg_data.y.to(torch.long).view(-1)
        edge_index = pyg_data.edge_index.to(torch.long)
        if not hasattr(pyg_data, "train_mask") or not hasattr(pyg_data, "val_mask") or not hasattr(pyg_data, "test_mask"):
            raise ValueError(f"{pyg_name} dataset does not provide default train/val/test masks.")
        split_idx = {
            "train": _mask_to_index(pyg_data.train_mask, split_id=split_id).to(torch.long),
            "valid": _mask_to_index(pyg_data.val_mask, split_id=split_id).to(torch.long),
            "test": _mask_to_index(pyg_data.test_mask, split_id=split_id).to(torch.long),
        }
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    if split_idx is not None:
        torch.save(
            {
                "train": torch.as_tensor(split_idx["train"], dtype=torch.long),
                "valid": torch.as_tensor(split_idx["valid"], dtype=torch.long),
                "test": torch.as_tensor(split_idx["test"], dtype=torch.long),
            },
            os.path.join(out_dir, "split_idx.pt"),
        )
    torch.save(data_x, os.path.join(out_dir, "x.pt"))
    torch.save(data_y, os.path.join(out_dir, "y.pt"))
    torch.save(edge_index, os.path.join(out_dir, "edge_index.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess node classification benchmarks.")
    parser.add_argument("--dataset", required=True, help="Dataset name.")
    parser.add_argument("--dataset_dir", type=str, default="./dataset", help="Output dataset root directory.")
    parser.add_argument("--split_id", type=int, default=0, help="Split index for multi-split datasets.")
    args = parser.parse_args()
    get_dataset(args.dataset, split_id=args.split_id, dataset_dir=args.dataset_dir)
