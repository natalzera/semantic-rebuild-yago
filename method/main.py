import gc
import json
from pathlib import Path
from typing import Any, List, Dict, Tuple, Optional

import torch
import threading
from slugify import slugify
from sentence_transformers import SentenceTransformer
from concurrent.futures import ThreadPoolExecutor

from .tools import NodeSimilarityMapper, GraphReconstructor, transform_log_softmax
from utils import KnowledgeGraph, get_graphs, get_json_data


_LOAD_LOCK = threading.Lock()


def _graph_dir(
    output_folder: str,
    graph_name: str,
    run_name: Optional[str] = None,
) -> Path:
    proc_graph_name = f"{run_name}_{graph_name}" if run_name is not None else graph_name
    d = Path(output_folder) / proc_graph_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _separe_model_kwargs(models_kwargs: dict):
    NON_DEFAULT_FIELDS = [
        "model_query_document_sim_method"
    ]
    default_kwargs = {k: v for k, v in models_kwargs.items() if k not in NON_DEFAULT_FIELDS}
    non_default_kwargs = {k: v for k, v in models_kwargs.items() if k in NON_DEFAULT_FIELDS}
    return default_kwargs, non_default_kwargs


def _get_sim_matrix(
    mapper: NodeSimilarityMapper,
    model_query_document_sim_method: bool,
    sim_matrix_name_sufix: str
):
    if model_query_document_sim_method:
        return (
            f"sim_matrix_query_{sim_matrix_name_sufix}",
            mapper.get_query_similarity_matrix()
        )

    return (
        f"sim_matrix_simple_{sim_matrix_name_sufix}",
        mapper.get_simple_similarity_matrix()
    )


def _embed_with_model(
    model_name: str,
    model_kwargs: dict,
    input_graphs: Dict[str, KnowledgeGraph],
    nodes_description: Dict[str, Dict[str, Optional[str]]],
    transform_tau: float,
    output_folder: Optional[str] = None,
    run_name: Optional[str] = None,
) -> Dict[str, Tuple[str, torch.Tensor]]:
    """Returns {graph_name: (sim_matrix_name, matrix)} for one model."""
    default_kwargs, non_default_kwargs = _separe_model_kwargs(model_kwargs)
    device = default_kwargs.get("device", "cpu")
    results = {}

    # Make this thread's "current device" match the model's device
    ctx = torch.cuda.device(device) if str(device).startswith("cuda") else nullcontext()
    with ctx:
        with _LOAD_LOCK:
            model = SentenceTransformer(model_name, **default_kwargs)

        for graph_name, graph in input_graphs.items():
            print(f"Calculando matriz de similaridade com {model_name} para {graph_name}...")
            mapper = NodeSimilarityMapper(graph, model, nodes_info=nodes_description)
            sim_matrix_name, sim_matrix = _get_sim_matrix(
                mapper=mapper,
                model_query_document_sim_method=non_default_kwargs["model_query_document_sim_method"],
                sim_matrix_name_sufix=f"{slugify(model_name)}_{graph_name}",
            )
            transformed = transform_log_softmax(sim_matrix, tau=transform_tau)
            results[graph_name] = (sim_matrix_name, transformed)

            if output_folder is not None:
                out_dir = _graph_dir(output_folder, graph_name, run_name)
                torch.save(transformed.cpu(), out_dir / f"{sim_matrix_name}.pt")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def _calculate_similarity_matrixes(
    models_name: List[str],
    models_kwargs: List[dict],
    input_graphs: Dict[str, KnowledgeGraph],
    nodes_description: Dict[str, Dict[str, Optional[str]]],
    transform_tau: float,
    output_folder: Optional[str] = None,
    run_name: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[str]]]:
    if len(models_name) != len(models_kwargs):
        raise ValueError("models_name and models_kwargs must have the same length")

    with ThreadPoolExecutor(max_workers=len(models_name)) as pool:
        futures = [
            pool.submit(
                _embed_with_model, name, kw, input_graphs,
                nodes_description, transform_tau, output_folder, run_name
            )
            for name, kw in zip(models_name, models_kwargs)
        ]
        per_model_results = [f.result() for f in futures]  # re-raises worker errors

    # Merge in the original model order so the output is deterministic
    similarity_matrixes: Dict[str, torch.Tensor] = {}
    graph_to_sim_matrix_map: Dict[str, List[str]] = {g: [] for g in input_graphs}
    for results in per_model_results:
        for graph_name, (sim_matrix_name, matrix) in results.items():
            similarity_matrixes[sim_matrix_name] = matrix
            graph_to_sim_matrix_map[graph_name].append(sim_matrix_name)

    if output_folder is not None:
        Path(output_folder).mkdir(parents=True, exist_ok=True)
        with open(Path(output_folder) / "graph_to_sim_matrix.json", "w", encoding="utf-8") as f:
            json.dump(graph_to_sim_matrix_map, f, ensure_ascii=False, indent=2)

    return similarity_matrixes, graph_to_sim_matrix_map


def _rebuild_graphs(
    input_graphs: Dict[str, KnowledgeGraph],
    similarity_matrixes: Dict[str, torch.Tensor],
    graph_to_sim_matrix_map: Dict[str, List[str]],
    connection_criterias: Dict[str, List[Dict[str, Any]]],
    output_folder: Optional[str] = None,
    run_name: Optional[str] = None,
    log_path: Optional[str] = None,
) -> Tuple[Dict[str, KnowledgeGraph], Dict[str, Dict[str, List[str]]]]:
    reconstructed_graphs: Dict[str, KnowledgeGraph] = {}
    graph_to_reconstructed_map: Dict[str, Dict[str, List[str]]] = {}

    for graph_name, graph in input_graphs.items():
        graph_to_reconstructed_map[graph_name] = {}

        for sim_matrix_name in graph_to_sim_matrix_map[graph_name]:
            graph_to_reconstructed_map[graph_name][sim_matrix_name] = []
            sim_matrix = similarity_matrixes[sim_matrix_name]

            reconstructor = GraphReconstructor(graph, sim_matrix, log_path)
            for criteria, configurations in connection_criterias.items():
                for config_idx, params in enumerate(configurations, start=1):
                    print(
                        f"Reconstruindo grafo {graph_name} com a matriz "
                        f"{sim_matrix_name}, critério {criteria}, {params} "
                        f"(configuração {config_idx}/{len(configurations)})..."
                    )
                    reconstructed_graph = reconstructor.build_graph(edge_mask_criteria=criteria, **params)
                    rec_name = (
                        f"{sim_matrix_name.replace('sim_matrix_', 'rec_graph_', 1)}"
                        f"_{criteria}_config_{config_idx}"
                    )

                    reconstructed_graphs[rec_name] = reconstructed_graph
                    graph_to_reconstructed_map[graph_name][sim_matrix_name].append(rec_name)

                    if output_folder is not None:
                        out_dir = _graph_dir(output_folder, graph_name, run_name)
                        reconstructed_graph.save_graph(str(out_dir / rec_name))

    if output_folder is not None:
        Path(output_folder).mkdir(parents=True, exist_ok=True)
        with open(Path(output_folder) / "graph_to_reconstructed.json", "w", encoding="utf-8") as f:
            json.dump(graph_to_reconstructed_map, f, ensure_ascii=False, indent=2)

    return reconstructed_graphs, graph_to_reconstructed_map


def execute(
    input_graphs_or_folder: Dict[str, KnowledgeGraph] | str,
    nodes_description_dict_or_path: Dict[str, Dict[str, Optional[str]]] | str,
    models_name: List[str],
    models_kwargs: List[dict],
    transform_tau: float,
    connection_criterias: Dict[str, List[Dict[str, Any]]],
    output_folder: Optional[str] = None,
    run_name: Optional[str] = None,
    log_path: Optional[str] = None,
):
    """Builds similarity matrices and reconstructs graphs from them.

    Example:
        input_graphs_or_folder: graphs returned by preprocess.execute, or PROC_DATA_FOLDER to read from disk
        nodes_description_dict_or_path: dict from preprocess.execute, or path to the JSON
        models_name: ["Qwen/Qwen3-Embedding-0.6B"]
        models_kwargs: [{"tokenizer_kwargs": {"padding_side": "left"}, "device": "cuda"}]
        transform_tau: 0.05
        connection_criterias: {
            "mean_std": [{}],
            "volume": [{}],
            "topk": [
                {"k": 1, "extra_ratio": 0.0},
                {"k": 1, "extra_ratio": 0.2},
            ],
        }
        output_folder: PROC_DATA_FOLDER
        log_path: path to log file
    """
    print("Carregando grafos de origem...")
    input_graphs = get_graphs(input_graphs_or_folder)

    print("Carregando labels e descrições dos nós...")
    nodes_description = get_json_data(nodes_description_dict_or_path)

    print("Gerando matrizes de similaridade...")
    similarity_matrixes, graph_to_sim_matrix_map = _calculate_similarity_matrixes(
        models_name=models_name,
        models_kwargs=models_kwargs,
        input_graphs=input_graphs,
        nodes_description=nodes_description,
        transform_tau=transform_tau,
        output_folder=output_folder,
        run_name=run_name,
    )

    print("Reconstruindo grafos...")
    reconstructed_graphs, graph_to_reconstructed_map = _rebuild_graphs(
        input_graphs=input_graphs,
        similarity_matrixes=similarity_matrixes,
        graph_to_sim_matrix_map=graph_to_sim_matrix_map,
        connection_criterias=connection_criterias,
        output_folder=output_folder,
        run_name=run_name,
        log_path=log_path,
    )

    return similarity_matrixes, graph_to_sim_matrix_map, reconstructed_graphs, graph_to_reconstructed_map
