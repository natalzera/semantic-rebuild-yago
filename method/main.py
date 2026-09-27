import json
import torch
from slugify import slugify
from typing import List, Dict, Tuple, Optional
from .tools import NodeSimilarityMapper, GraphReconstructor
from utils import KnowledgeGraph


def _get_input_graphs(input_graphs_or_folder: Dict[str, KnowledgeGraph] | str) -> Dict[str, KnowledgeGraph]:
    if isinstance(input_graphs_or_folder, dict):
        return input_graphs_or_folder
    
    elif isinstance(input_graphs_or_folder, str):
        input_graphs = {}
        graphs_folders_names = [
            entry for entry in os.listdir(input_graphs_or_folder)
            if os.path.isdir(os.path.join(input_graphs_or_folder, entry))
        ]
        for graph_name in graphs_folders_names:
            graph = KnowledgeGraph()
            graph.read_graph(f"{input_graphs_or_folder}{graph_name}/{graph_name}")
            input_graphs[graph_name] = graph

        return input_graphs

    else:
        raise TypeError(
            f"Expected dict or str, got {type(input_graphs_or_folder).__name__}"
        )


def _calculate_similarity_matrixes(
    models_name: List[str],
    models_kwargs: List[dict],
    input_graphs: Dict[str, KnowledgeGraph],
    output_folder: Optional[str] = None
) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[str]]]:
    models = [
        SentenceTransformer(model_name, **model_kwargs)
        for model_name, model_kwargs in zip(models_name, models_kwargs)
    ]

    similarity_matrixes = {}
    graph_to_sim_matrix_map = {}
    for graph_name, graph in input_graphs.items():
        graph_to_sim_matrix_map[graph_name] = []

        for model_name, model in zip(models_name, models):
            print(f"Calculando matriz de similaridade com {model_name} para {graph_name}...")
            mapper = NodeSimilarityMapper(graph, model)
            sim_matrix = mapper.get_query_similarity_matrix()
            sim_matrix_name = f"sim_matrix_{slugify(model_name)}_{graph_name}"
            similarity_matrixes[sim_matrix_name] = sim_matrix

            graph_to_sim_matrix_map[graph_name].append(sim_matrix_name)

            if output_folder is not None:
                torch.save(sim_matrix, f"{output_folder}{graph_name}/{sim_matrix_name}.pt")

    if output_folder is not None:
        with open(f"{output_folder}/graph_to_sim_matrix.json", "w", encoding="utf-8") as f:
            json.dump(graph_to_sim_matrix_map, f, ensure_ascii=False, indent=2)

    return similarity_matrixes, graph_to_sim_matrix_map


def _rebuild_graphs(
    input_graphs: Dict[str, KnowledgeGraph],
    similarity_matrixes: Dict[str, torch.Tensor], 
    graph_to_sim_matrix_map: Dict[str, List[str]], 
    connection_criterias: List[str]
) -> Tuple[Dict[str, KnowledgeGraph], Dict[str, Dict[str, List[str]]]]:
    reconstructed_graphs = {}
    graph_to_reconstructed_map = {}
    for graph_name, graph in input_graphs.items():
        graph_to_reconstructed_map[graph_name] = {}
        sim_matrix_names = graph_to_sim_matrix_map[graph_name]

        for sim_matrix_name in sim_matrix_names:
            graph_to_reconstructed_map[graph_name][sim_matrix_names] = []
            sim_matrix = similarity_matrixes[sim_matrix_name]

            reconstructor = GraphReconstructor(graph, sim_matrix)
            for criteria in connection_criterias:
                print(f"Reconstruindo grafo {graph_name} com a matriz {sim_matrix_name} e critério {criteria}...")
                reconstructed_graph = reconstructor.build_graph(edge_mask_criteria=criteria)
                reconstructed_graph_name = sim_matrix_name.replace("sim_matrix_", "rec_graph_") + criteria
                reconstructed_graphs[reconstructed_graph_name] = reconstructed_graph

                graph_to_reconstructed_map[graph_name][sim_matrix_names].append(reconstructed_graph_name)

                if output_folder is not None:
                    reconstructed_graph.save_graph(f"{output_folder}{graph_name}/{reconstructed_graph_name}")

    if output_folder is not None:
        with open(f"{output_folder}/graph_to_reconstructed.json", "w", encoding="utf-8") as f:
            json.dump(graph_to_reconstructed_map, f, ensure_ascii=False, indent=2)

    return reconstructed_graphs, graph_to_reconstructed_map


# input_graphs_or_folder: graphs da função anterior ou PROC_DATA_FOLDER se for ler
# models_name: ["Qwen/Qwen3-Embedding-0.6B"]
# models_kwargs: [{"tokenizer_kwargs": {"padding_side": "left"}, "devic": "cuda"}]
# connection_criterias = [
    #     "mean_std",
    #     "bernoulli",
    #     "volume",
    #     "max_f1",
    # ]
# output_folder: PROC_DATA_FOLDER
def execute(
    input_graphs_or_folder: Dict[str, KnowledgeGraph] | str,
    models_name: List[str],
    models_kwargs: List[dict],
    connection_criterias: List[str],
    output_folder: Optional[str] = None
):
    print("Carregando grafos de origem...")
    input_graphs = _get_input_graphs(input_graphs_or_folder)

    print("Gerando matrizes de similaridade...")
    similarity_matrixes, graph_to_sim_matrix_map = _calculate_similarity_matrixes(models_name, models_kwargs, input_graphs, output_folder)

    print(f"Reconstruindo grafos...")
    reconstructed_graphs, graph_to_reconstructed_map = _rebuild_graphs(
        input_graphs,
        similarity_matrixes,
        graph_to_sim_matrix_map,
        connection_criterias
    )

    return similarity_matrixes, graph_to_sim_matrix_map, reconstructed_graphs, graph_to_reconstructed_map
