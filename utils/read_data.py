import os
import json
import torch
from pathlib import Path
from typing import List, Dict, Optional

from utils import KnowledgeGraph


def get_graph_dir(
    output_folder: str,
    graph_name: str,
    run_name: Optional[str] = None,
) -> Path:
    proc_graph_name = f"{run_name}_{graph_name}" if run_name is not None else graph_name
    d = Path(output_folder) / proc_graph_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find_graph_names(root: str, graph_folder: str, prefix: str) -> List[str]:
    folder_path = os.path.join(root, graph_folder)

    names = {
        os.path.splitext(entry)[0]
        for entry in os.listdir(folder_path)
        if entry.startswith(prefix)
        and os.path.isfile(os.path.join(folder_path, entry))
    }

    if not names:
        raise FileNotFoundError(f"No '{prefix}*' files found in {folder_path}")

    return sorted(names)


def get_graphs(
    graphs_data_or_folder: Dict[str, KnowledgeGraph] | str,
    prefix: str | None = None,
) -> Dict[str, KnowledgeGraph]:
    if isinstance(graphs_data_or_folder, dict):
        return graphs_data_or_folder

    if not isinstance(graphs_data_or_folder, str):
        raise TypeError(
            f"Expected dict or str, got {type(graphs_data_or_folder).__name__}"
        )

    root = graphs_data_or_folder
    input_graphs: dict[str, KnowledgeGraph] = {}

    graph_folders = sorted(
        entry for entry in os.listdir(root)
        if os.path.isdir(os.path.join(root, entry))
    )

    for graph_folder in graph_folders:
        graph_names = (
            [graph_folder]
            if prefix is None
            else _find_graph_names(root, graph_folder, prefix)
        )

        for graph_name in graph_names:
            graph = KnowledgeGraph()
            graph.read_graph(os.path.join(root, graph_folder, graph_name))
            input_graphs[graph_name] = graph

    return input_graphs


def get_tensors(
    tensors_data_or_folder: Dict[str, torch.Tensor] | str,
) -> Dict[str, torch.Tensor]:
    if isinstance(tensors_data_or_folder, dict):
        return tensors_data_or_folder

    if not isinstance(tensors_data_or_folder, str):
        raise TypeError(
            f"Expected dict or str, got {type(tensors_data_or_folder).__name__}"
        )

    root = tensors_data_or_folder
    input_tensors: dict[str, torch.Tensor] = {}

    tensor_files = sorted(
        entry for entry in os.listdir(root)
        if entry.endswith(".pt") and os.path.isfile(os.path.join(root, entry))
    )

    for tensor_file in tensor_files:
        tensor_name = os.path.splitext(tensor_file)[0]
        input_tensors[tensor_name] = torch.load(
            os.path.join(root, tensor_file), weights_only=True
        )

    return input_tensors


def get_json_data(data_or_path: dict | str) -> dict:
    if isinstance(data_or_path, dict):
        return data_or_path

    if not isinstance(data_or_path, str):
        raise TypeError(
            f"Expected dict or path, got {type(data_or_path).__name__}"
        )

    path = os.fspath(data_or_path)

    if not os.path.isfile(path):
        raise FileNotFoundError(f"JSON file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {path}: {e}") from e

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object at the top level of {path}, "
            f"got {type(data).__name__}"
        )

    return data
