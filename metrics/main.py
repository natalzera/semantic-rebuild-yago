import json
from pathlib import Path
from typing import List, Dict

import torch

from .tools import KnowledgeGraphMetrics, KnowledgeGraphsProperties
from .baselines import RandomGraphBaseline
from utils import KnowledgeGraph, get_graphs, get_json_data, get_tensors


def _json_default(obj):
    """Makes NumPy / torch values JSON-serializable."""
    if hasattr(obj, "item"):      # np scalar or 0-d tensor
        return obj.item()
    if hasattr(obj, "tolist"):    # np array or tensor
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _require(container: dict, key: str, kind: str):
    if key not in container:
        raise KeyError(
            f"{kind} '{key}' not found. Available (first 5): {list(container)[:5]}"
        )
    return container[key]


def generate_baseline_metrics_dict(reference_graph: KnowledgeGraph):
    results_dict = {}

    baseline = RandomGraphBaseline(reference_adj_matrix=reference_graph.get_adjacency_matrix())
    for model in baseline.MODELS:
        baseline_name = f"{model}_random_graph"
        results_dict[baseline_name] = {}
        results_dict[baseline_name]["metrics"] = baseline.get_all_metrics(model=model)

    return results_dict


def execute(
    input_graphs_or_folder: Dict[str, KnowledgeGraph] | str,
    reconstructed_graphs_or_folder: Dict[str, KnowledgeGraph] | str,
    sim_matrix_or_folder: Dict[str, torch.Tensor] | str,
    graph_to_reconstructed_dict_or_path: Dict[str, Dict[str, List[str]]] | str,
    output_path: str,
) -> Dict[str, dict]:
    """Computes metrics for every reconstructed graph.

    input_graphs_or_folder: graphs from preprocess.execute, or PROC_DATA_FOLDER
    reconstructed_graphs_or_folder: graphs from method.execute, or PROC_DATA_FOLDER
    sim_matrix_or_folder: matrices from method.execute, or PROC_DATA_FOLDER
    graph_to_reconstructed_dict_or_path: dict from method.execute, or path to the JSON
    output_path: result file path, without extension (".json" is added)
    """
    print("Carregando grafos de origem...")
    input_graphs = get_graphs(input_graphs_or_folder)

    print("Carregando grafos reconstruídos...")
    rec_graphs = get_graphs(
        graphs_data_or_folder=reconstructed_graphs_or_folder,
        prefix="rec_graph_",
    )

    print("Carregando matrizes de similaridade...")
    sim_matrixes = get_tensors(sim_matrix_or_folder)

    graph_to_reconstructed_map = get_json_data(graph_to_reconstructed_dict_or_path)

    metrics_results: Dict[str, dict] = {}
    for graph_name, graph_dict in graph_to_reconstructed_map.items():
        base_graph = _require(input_graphs, graph_name, "Base graph")
        metrics_results[graph_name] = {}

        print(f"Calculando propriedades de {graph_name}")
        properties = KnowledgeGraphsProperties(knowledge_graph=base_graph)
        metrics_results[graph_name]["properties"] = properties.get_all_properties()

        print(f"Calculando baselines de {graph_name}")
        metrics_results[graph_name]["baselines"] = generate_baseline_metrics_dict(reference_graph=base_graph)

        for sim_matrix_name, rec_graph_list in graph_dict.items():
            sim_matrix = _require(sim_matrixes, sim_matrix_name, "Similarity matrix")
            metrics_results[graph_name][sim_matrix_name] = {}

            for rec_graph_name in rec_graph_list:
                rec_graph = _require(rec_graphs, rec_graph_name, "Reconstructed graph")

                # Metrics assume the same nodes in the same order
                if base_graph.get_node_list() != rec_graph.get_node_list():
                    raise ValueError(
                        f"Node lists differ between '{graph_name}' and '{rec_graph_name}'. "
                        "Rebuild the reconstructed graphs with all original nodes."
                    )
                metrics_results[graph_name][sim_matrix_name][rec_graph_name] = {}

                print(f"Calculando propriedades de {rec_graph_name}")
                properties = KnowledgeGraphsProperties(knowledge_graph=rec_graph)
                metrics_results[graph_name][sim_matrix_name][rec_graph_name]["properties"] = properties.get_all_properties()

                print(
                    f"Calculando métricas para:\n\tGrafo: {graph_name}\n"
                    f"\tSim. Matriz: {sim_matrix_name}\n\tGrafo Rec.: {rec_graph_name}\n..."
                )
                metrics = KnowledgeGraphMetrics(
                    base_graph=base_graph,
                    reconstructed_graph=rec_graph,
                    similarity_matrix=sim_matrix,
                )
                metrics_results[graph_name][sim_matrix_name][rec_graph_name]["metrics"] = metrics.get_all_metrics()

    out_file = Path(f"{output_path}.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(metrics_results, f, ensure_ascii=False, indent=2, default=_json_default)

    print("Concluído.")
    return metrics_results
