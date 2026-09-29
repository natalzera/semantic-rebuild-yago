import json
import torch
from typing import List, Dict, Tuple, Optional
from .tools import KnowledgeGraphMetrics
from utils import KnowledgeGraph, get_graphs, get_json_data, get_tensors


# input_graphs_or_folder: graphs da função anterior ou PROC_DATA_FOLDER se for ler
# reconstructed_graphs_or_folder: graphs da função anterior ou PROC_DATA_FOLDER se for ler
# sim_matrix_or_folder: matriz da função anterior ou PROC_DATA_FOLDER se for ler
# graph_to_reconstructed_dict_or_path: dict da função anterior ou o path pro json
# output_path: path para gerar o arquivo de resultado
def execute(
    input_graphs_or_folder: Dict[str, KnowledgeGraph] | str,
    reconstructed_graphs_or_folder: Dict[str, KnowledgeGraph] | str,
    sim_matrix_or_folder: Dict[str, torch.Tensor] | str,
    graph_to_reconstructed_dict_or_path: Dict[str, Dict[str, List[str]]]] | str,
    output_path: str,
):
    print("Carregando grafos de origem...")
    input_graphs = get_graphs(input_graphs_or_folder)

    print("Carregando grafos reconstruídos...")
    rec_graphs = get_graphs(
        graphs_data_or_folder=reconstructed_graphs_or_folder,
        prefix="rec_graph_"
    )

    print("Carregando matrizes de similaridade...")
    sim_matrixes = get_tensors(sim_matrix_or_folder)

    graph_to_reconstructed_map = get_json_data(graph_to_reconstructed_dict_or_path)
    metrics_results = {}
    for graph_name, graph_dict in graph_to_reconstructed_map.items():
        metrics_results[graph_name] = {}
        for sim_matrix_name, rec_graph_list in graph_dict.items():
            metrics_results[graph_name][sim_matrix_name] = {}
            for rec_graph_name in rec_graph_list:
                print(f"Calculando métricas para:\n\tGrafo: {graph_name}\n\tSim. Matriz: {sim_matrix_name}\n\tGrafo Rec.: {rec_graph_name}\n...")
                metrics = KnowledgeGraphMetrics(
                    base_graph=input_graphs[graph_name],
                    reconstructed_graph=rec_graphs[rec_graph_name],
                    similarity_matrix=sim_matrixes[sim_matrix_name]
                )
                metrics_results[graph_name][sim_matrix_name][rec_graph_name] = metrics.get_all_metrics()

    with open(f"{output_path}.pkl", "w", encoding="utf-8") as f:
        json.dump(metrics_results, f, ensure_ascii=False, indent=2)

    print("Concluído.")
