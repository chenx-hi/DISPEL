from typing import Dict, List, Tuple

import torch

from data.data_process import SplitBundle, class_few_shot_splits, link_k_shot_split
from data.data_transform import FlattenLabels, Node2VecEmbedding, UnifyFeatureDims
from data.super_graph import GraphRecord, SuperGraphStore

try:
    import torch_geometric.transforms as T
    from ogb.nodeproppred import PygNodePropPredDataset
    from torch_geometric.data import Data, InMemoryDataset, download_url
    from torch_geometric.datasets import Amazon, AttributedGraphDataset, FacebookPagePage, MoleculeNet, Planetoid, Reddit, TUDataset, WordNet18RR
    from torch_geometric.utils import to_undirected
except Exception:  # pragma: no cover - optional dependency
    T = None
    PygNodePropPredDataset = None
    Data = InMemoryDataset = download_url = None
    Amazon = AttributedGraphDataset = FacebookPagePage = MoleculeNet = Planetoid = Reddit = TUDataset = WordNet18RR = None
    to_undirected = None


if InMemoryDataset is not None:
    class FB15k237(InMemoryDataset):
        url = "https://raw.githubusercontent.com/villmow/datasets_knowledge_embedding/master/FB15k-237"

        def __init__(self, root, split="train", transform=None, pre_transform=None):
            super().__init__(root, transform, pre_transform)
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Invalid split: {split}")
            processed_path = self.processed_paths[["train", "val", "test"].index(split)]
            self._load_processed(processed_path)
            if self.pre_transform is not None and getattr(self.data, "x", None) is None:
                data = self.pre_transform(self.get(0))
                self._save_processed([data], processed_path)
                self._load_processed(processed_path)

        @property
        def raw_file_names(self):
            return ["train.txt", "valid.txt", "test.txt"]

        @property
        def processed_file_names(self):
            return ["train_data.pt", "val_data.pt", "test_data.pt"]

        def download(self):
            for filename in self.raw_file_names:
                download_url(f"{self.url}/{filename}", self.raw_dir)

        def _load_processed(self, path):
            payload = torch.load(path)
            if isinstance(payload, tuple) and len(payload) >= 2:
                self.data, self.slices = payload[:2]
                return
            self.data, self.slices = self.collate(payload)

        def _save_processed(self, data_list, path):
            torch.save(self.collate(data_list), path)

        def process(self):
            node_dict, rel_dict, data_list = {}, {}, []
            for path in self.raw_paths:
                with open(path, encoding="utf-8") as f:
                    lines = [line.split("\t") for line in f.read().splitlines() if line]
                edge_index = torch.empty((2, len(lines)), dtype=torch.long)
                edge_type = torch.empty(len(lines), dtype=torch.long)
                for i, (src, rel, dst) in enumerate(lines):
                    if src not in node_dict:
                        node_dict[src] = len(node_dict)
                    if dst not in node_dict:
                        node_dict[dst] = len(node_dict)
                    if rel not in rel_dict:
                        rel_dict[rel] = len(rel_dict)
                    edge_index[0, i] = node_dict[src]
                    edge_index[1, i] = node_dict[dst]
                    edge_type[i] = rel_dict[rel]
                data_list.append(Data(edge_index=edge_index, edge_type=edge_type))
            for data, path in zip(data_list, self.processed_paths):
                data.num_nodes = len(node_dict)
                if self.pre_transform is not None:
                    data = self.pre_transform(data)
                self._save_processed([data], path)
else:
    FB15k237 = None


def _require_pyg():
    if T is None:
        raise ImportError("torch, torch_geometric and optional dataset packages are required for data loading.")


def _compose(transforms):
    _require_pyg()
    return T.Compose(transforms)


def _ensure_undirected(data):
    if to_undirected is not None and getattr(data, "edge_index", None) is not None:
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    return data


def load_pretrain_single_graph_data(
    configs,
    data_name: str,
    make_undirected: bool = True,
    standardize: bool = True,
):
    _require_pyg()
    transform = _compose([
        UnifyFeatureDims(configs.in_dim, standardize=standardize)
    ])
    root = configs.root
    if data_name == "ogbn-arxiv":
        dataset = PygNodePropPredDataset(root=root, name=data_name, transform=transform)
    elif data_name in ["Computers", "Photo"]:
        dataset = Amazon(root, data_name, transform=transform)
    elif data_name == "Reddit":
        dataset = Reddit(f"{root}/{data_name}", transform=transform)
    elif data_name == "FacebookPagePage":
        dataset = FacebookPagePage(f"{root}/{data_name}", transform=transform)
    elif data_name == "PPI":
        dataset = AttributedGraphDataset(root, name=data_name.lower(), transform=transform)
    elif data_name in ["Cora", "CiteSeer", "CiteSeers", "PubMed"]:
        pyg_name = "CiteSeer" if data_name == "CiteSeers" else data_name
        dataset = Planetoid(root, pyg_name, transform=transform)
    elif data_name == "WordNet18RR":
        kg_transform = Node2VecEmbedding(embed_dim=configs.in_dim)
        dataset = WordNet18RR(f"{root}/{data_name}", pre_transform=kg_transform, transform=transform)
    elif data_name == "FB15k_237":
        if FB15k237 is None:
            raise ImportError("torch_geometric InMemoryDataset is required for FB15k_237.")
        kg_transform = Node2VecEmbedding(embed_dim=configs.in_dim)
        dataset = FB15k237(f"{root}/{data_name}", split="train", pre_transform=kg_transform, transform=transform)
    else:
        raise ValueError(f"Unsupported single-graph dataset: {data_name}")
    data = dataset[0]
    return _ensure_undirected(data) if make_undirected else data


def load_pretrain_multi_graph_data(configs, data_name: str):
    _require_pyg()
    root = configs.root
    transform = _compose([UnifyFeatureDims(configs.in_dim), _ensure_undirected])
    if data_name in ["PCBA", "HIV", "Lipophilicity", "lipo"]:
        pyg_name = "lipo" if data_name == "Lipophilicity" else data_name
        dataset = MoleculeNet(root, name=pyg_name, transform=transform)
    elif data_name in ["PROTEINS", "MUTAG", "ENZYMES"]:
        dataset = TUDataset(root, data_name, transform=transform)
    else:
        raise ValueError(f"Unsupported multi-graph dataset: {data_name}")
    return dataset


def load_link_classification_graph(configs, data_name: str):
    _require_pyg()
    if data_name == "FB15k_237":
        if FB15k237 is None:
            raise ImportError("torch_geometric InMemoryDataset is required for FB15k_237.")
        kg_transform = Node2VecEmbedding(embed_dim=configs.in_dim)
        transform = UnifyFeatureDims(configs.in_dim)
        train = FB15k237(f"{configs.root}/{data_name}", split="train", pre_transform=kg_transform, transform=transform)[0]
        valid = FB15k237(f"{configs.root}/{data_name}", split="val", pre_transform=kg_transform, transform=transform)[0]
        test = FB15k237(f"{configs.root}/{data_name}", split="test", pre_transform=kg_transform, transform=transform)[0]
        return Data(
            x=train.x,
            edge_index=torch.cat([train.edge_index, valid.edge_index, test.edge_index], dim=1),
            edge_type=torch.cat([train.edge_type, valid.edge_type, test.edge_type], dim=0),
            num_nodes=train.num_nodes,
        )
    return load_pretrain_single_graph_data(configs, data_name, make_undirected=False)


def _single_graph_record(data, dataset_id: int, labeled: bool = False, keep_edge_labels: bool = False) -> GraphRecord:
    node_y = data.y.reshape(-1).long() if labeled and hasattr(data, "y") and data.y is not None else None
    edge_type = data.edge_type.reshape(-1).long() if keep_edge_labels and hasattr(data, "edge_type") and data.edge_type is not None else None
    return GraphRecord(
        x=data.x.float(),
        edge_index=data.edge_index.long(),
        dataset_id=dataset_id,
        node_y=node_y,
        edge_type=edge_type,
    )


def _multi_graph_records(dataset, dataset_id: int, labeled: bool = False) -> List[GraphRecord]:
    records = []
    for data in dataset:
        data = _ensure_undirected(data)
        y = data.y.reshape(-1).long() if labeled and hasattr(data, "y") and data.y is not None else None
        records.append(GraphRecord(x=data.x.float(), edge_index=data.edge_index.long(), dataset_id=dataset_id, graph_y=y))
    return records


def build_pretrain_super_graph(configs) -> SuperGraphStore:
    dataset_names = list(configs.pretrain_single_graph_data) + list(configs.pretrain_multi_graph_data)
    dataset_name_to_id: Dict[str, int] = {name: idx for idx, name in enumerate(dataset_names)}
    records: List[GraphRecord] = []
    for name in configs.pretrain_single_graph_data:
        records.append(_single_graph_record(load_pretrain_single_graph_data(configs, name), dataset_name_to_id[name]))
    for name in configs.pretrain_multi_graph_data:
        records.extend(_multi_graph_records(load_pretrain_multi_graph_data(configs, name), dataset_name_to_id[name]))
    return SuperGraphStore.from_graph_records(records, dataset_name_to_id=dataset_name_to_id)


def _graph_labels_from_dataset(dataset) -> torch.Tensor:
    labels = []
    for graph_idx, data in enumerate(dataset):
        if not hasattr(data, "y") or data.y is None:
            raise ValueError(f"Graph at index {graph_idx} has no graph label.")
        y = data.y.reshape(-1).long()
        if y.numel() != 1:
            raise ValueError(
                "graph_cls currently expects exactly one class label per graph; "
                f"graph at index {graph_idx} has label shape {tuple(data.y.shape)}."
            )
        labels.append(y)
    if not labels:
        raise ValueError("Cannot build graph_cls splits from an empty dataset.")
    return torch.cat(labels, dim=0)


def load_downstream_graph_cls_data(configs) -> Tuple[object, SplitBundle, torch.Tensor, int]:
    dataset = load_pretrain_multi_graph_data(configs, configs.data_name)
    labels = _graph_labels_from_dataset(dataset)
    train_mask, val_mask, test_mask = class_few_shot_splits(labels, configs.k_shot, configs.num_val, configs.num_trials)
    return dataset, SplitBundle(train_mask, val_mask, test_mask), labels, int(labels.max().item()) + 1


def load_downstream_super_graph(configs) -> Tuple[SuperGraphStore, SplitBundle, int]:
    if configs.task_type == "node_cls":
        data = load_pretrain_single_graph_data(
            configs,
            configs.data_name,
            standardize=configs.data_name != "PubMed",
        )
        if not hasattr(data, "y") or data.y is None:
            raise ValueError(f"Dataset {configs.data_name} has no node labels.")
        labels = data.y.reshape(-1).long()
        records = [_single_graph_record(data, dataset_id=0, labeled=True)]
        store = SuperGraphStore.from_graph_records(records, {configs.data_name: 0})
        train_mask, val_mask, test_mask = class_few_shot_splits(labels, configs.k_shot, configs.num_val, configs.num_trials)
        return store, SplitBundle(train_mask, val_mask, test_mask), int(labels.max().item()) + 1

    if configs.task_type == "graph_cls":
        raise ValueError("graph_cls uses load_downstream_graph_cls_data instead of a SuperGraphStore.")

    if configs.task_type == "link_cls":
        data = load_link_classification_graph(configs, configs.data_name)
        edge_label = None
        if hasattr(data, "edge_type") and data.edge_type is not None:
            edge_label = data.edge_type.reshape(-1).long()
        elif hasattr(data, "edge_label") and data.edge_label is not None:
            edge_label = data.edge_label.reshape(-1).long()
        if edge_label is None:
            raise ValueError("link_cls requires edge_type or edge_label on the loaded graph.")
        record = _single_graph_record(data, dataset_id=0, labeled=False, keep_edge_labels=False)
        record.edge_label = edge_label
        record.edge_type = edge_label
        store = SuperGraphStore.from_graph_records([record], {configs.data_name: 0})
        train_mask, val_mask, test_mask = link_k_shot_split(store.edge_label, configs.k_shot, configs.num_trials, configs.num_val, configs.num_way_link)
        split = SplitBundle(train_mask, val_mask, test_mask, edge_label_index=store.edge_index_all, edge_label=store.edge_label)
        return store, split, int(edge_label.max().item()) + 1

    raise ValueError(f"Unsupported task_type: {configs.task_type}")
