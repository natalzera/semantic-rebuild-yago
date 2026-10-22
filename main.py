"""
# Processamento do dataset YAGO 4.5 (última release consolidada)

## Fontes utilizadas
- [Site oficial YAGO 4.5](https://yago-knowledge.org/downloads/yago-4-5): Possui arquivos dos fatos misturados com a taxonomia e o schemas (yago-4.5.0.1-tiny.ttl, yago-4.5.0.1.ttl, yago-4.5.0.2-tiny.ttl, yago-4.5.0.2.ttl) e labels e descrições sobre as entidades (yago-entities.jsonl);

- [Repositório oficial YAGO 4.5](https://github.com/yago-naga/yago-4.5/tree/main): Possui o código utilizado para gerar os dados a partir de estruturas definidas pelos desenvolvedores do projeto juntamente com dados da Wikidata. Utilizei o repositório para gerar o arquivo do schema da base (yago-schema.ttl);

- [Repositório YAGO 4.5 no Hugging face, por wikipunk](https://huggingface.co/datasets/wikipunk/yago45en): Dados do dataset YAGO 4.5 filtrados para a linuga inglesa, processados e disponibilizados pelo usuário. Utilizei apenas o arquivo de taxonomia do dataset que estava separado (yago-taxonomy.ttl) para utilizar junto com meu schema obtido (eu poderia ter gerado o arquivo pelos códigos do repositório igual fiz com o schema, mas para isso eu precisaria de dados da wikidata extraídos por mim).

O esquema de pastas dos dados do grafo está sendo:

    ### Dados de entrada ###
    yago45/
        yago-schema.ttl                 - Schema do dataset (classes base, propriedades)
        yago-taxonomy.ttl               - Taxonomia do dataset (Hierarquia de todas as classes)

    ### Dados intermediários ###
    proc_data/
        descriptions.json                               - mapper dos nós para label e descrição
        descriptions.....json                           - dados de cache calculados durante a construção do mapper
        uri_to_namespaces.json                          - mapper dos namespaces
        namespaces_to_uri.json                          - mapper dos namespaces
        graph_to_sim_matrix.json                        - mapper de todas matrizes de similaridade por grafo
        graph_to_reconstructed.json                     - mapper de todas as reconstruções por matriz de similaridade e por grafo
        <graph_name>/                                               - uma pasta por grafo subamostrado
            <graph_name>.graphml                                    - do grafo original
            <graph_name>.pkl                                        - do grafo original
            sim_matrix_<model_name>_<graph_name>.pt                 - matriz de similaridade do grafo segundo o modelo definido
            rec_graph_<model_name>_<graph_name>_<criteria>.graphml  - do grafo reconstruído sobre uma matriz de similaridade e um critério
            rec_graph_<model_name>_<graph_name>_<criteria>.pkl      - do grafo reconstruído sobre uma matriz de similaridade e um critério

    ### Resultados da metodologia ###
    results/
        results.json                        - dicionário com a mesma estrutura de proc_yago45/graph_to_reconstructed.json, contendo
                                            os valores calculados das métricas sobre cada grafo reonstruído



Root entry point: preprocess -> method -> metrics.

Each stage saves its intermediate data under --proc-folder, and the metrics
stage saves the final results under --results-folder. Stages can be run
separately (--stages); a stage that is skipped reads its inputs from disk.

Examples:
    # full pipeline with the defaults
    python main.py

    # custom inputs
    python main.py \
        --root-nodes http://schema.org/Airport \
        --n-random-leaves 10 25 \
        --models Qwen/Qwen3-Embedding-0.6B \
        --criteria mean_std volume

    # re-run only the metrics using data already saved on disk
    python main.py --stages metrics --run-name my_run
"""
import os
import sys
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import torch

from utils import DATA_FOLDER, PROC_DATA_FOLDER, RESULTS_FOLDER
from preprocess.main import execute as run_preprocess
from method.main import execute as run_method
from metrics.main import execute as run_metrics

STAGES = ("preprocess", "method", "metrics")
CRITERIA = ("mean_std", "bernoulli", "volume", "max_f1", "topk", "arborescence")

DEFAULT_MODELS = ["Qwen/Qwen3-Embedding-0.6B"]


def _as_dir(path: str) -> str:
    """Normalizes a folder path so it always ends with exactly one '/'."""
    return str(path).rstrip("/") + "/"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Runs the pipeline: preprocess -> method -> metrics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("paths")
    g.add_argument("--schema-file", default=DATA_FOLDER + "yago-schema.ttl")
    g.add_argument("--taxonomy-file", default=DATA_FOLDER + "yago-taxonomy.ttl")
    g.add_argument("--descriptions-file", default=PROC_DATA_FOLDER + "descriptions.json")
    g.add_argument("--proc-folder", default=None,
                   help="where intermediate data (graphs, matrices, maps) is saved")
    g.add_argument("--results-folder", default=RESULTS_FOLDER,
                   help="where the metrics results are saved")
    g.add_argument("--run-name", default=None,
                   help="name of the results file (default: metrics_<timestamp>)")

    g = p.add_argument_group("preprocess")
    g.add_argument("--root-nodes", nargs="+", required=True,
                   help="URIs of the root nodes to expand down to the leaves")
    g.add_argument("--n-random-leaves", nargs="+", type=int, required=True,
                   help="sizes of the random-leaves subgraphs")
    g.add_argument("--leaf-padding", type=int, default=0)
    g.add_argument("--user-agent", default="my-project/1.0 (me@example.com)",
                   help="user agent used to fetch the node descriptions")

    g = p.add_argument_group("method")
    g.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                   help="SentenceTransformer model names")
    g.add_argument("--models-kwargs", default=None,
                   help="JSON list with one kwargs dict per model, e.g. "
                        "'[{\"device\": \"cuda\", \"tokenizer_kwargs\": {\"padding_side\": \"left\"}}]'. "
                        "Default: only the device (cuda if available)")
    g.add_argument("--transform-tau", type=float, required=True,
                   help="Temperature parameter for generated similarity matrix log-softmax transformation")
    g.add_argument("--criteria", nargs="+", choices=CRITERIA, default=list(CRITERIA),
                   help="edge selection criteria used to rebuild the graphs")

    g = p.add_argument_group("execution")
    g.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES),
                   help="stages to run; skipped stages read their inputs from --proc-folder")

    return p.parse_args(argv)


def _build_models_kwargs(args: argparse.Namespace) -> List[dict]:
    if args.models_kwargs is None:
        n_gpus = torch.cuda.device_count()
        if n_gpus == 0:
            return [{"device": "cpu"} for _ in args.models]
        return [{"device": f"cuda:{i % n_gpus}"} for i in range(len(args.models))]

    kwargs = json.loads(args.models_kwargs)
    if not isinstance(kwargs, list) or not all(isinstance(k, dict) for k in kwargs):
        raise SystemExit("--models-kwargs must be a JSON list of objects")
    if len(kwargs) != len(args.models):
        raise SystemExit(
            f"--models-kwargs has {len(kwargs)} items but --models has {len(args.models)}"
        )
    return kwargs


def _validate(args: argparse.Namespace, stages: List[str], proc_folder: str):
    """Fails early if a skipped stage has nothing on disk to read from."""
    proc = Path(proc_folder)

    if "preprocess" in stages:
        for f in (args.schema_file, args.taxonomy_file):
            if not Path(f).exists():
                raise SystemExit(f"Input file not found: {f}")
    elif not proc.exists():
        raise SystemExit(f"--proc-folder not found (needed to skip preprocess): {proc}")

    if "method" not in stages and "metrics" in stages:
        if not (proc / "graph_to_reconstructed.json").exists():
            raise SystemExit(
                f"{proc / 'graph_to_reconstructed.json'} not found. Run the 'method' stage first."
            )


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    stages = [s for s in STAGES if s in args.stages]  # canonical order
    proc_folder = _as_dir(args.proc_folder)
    results_folder = _as_dir(args.results_folder)
    run_name = args.run_name or f"metrics_{datetime.now():%Y%m%d_%H%M%S}"
    models_kwargs = _build_models_kwargs(args)

    _validate(args, stages, proc_folder)
    Path(proc_folder).mkdir(parents=True, exist_ok=True)
    Path(results_folder).mkdir(parents=True, exist_ok=True)

    # Save the configuration next to the results for reproducibility
    config_path = Path(results_folder) / f"{run_name}_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({**vars(args), "models_kwargs_resolved": models_kwargs, "stages_run": stages},
                  f, ensure_ascii=False, indent=2)

    # Each stage passes its result in memory when the previous stage ran,
    # or the processed folder (read from disk) when it was skipped.
    graphs = proc_folder
    nodes_description = proc_folder + "descriptions.json"
    rec_graphs = proc_folder
    sim_matrixes = proc_folder
    graph_to_reconstructed = proc_folder + "graph_to_reconstructed.json"

    if "preprocess" in stages:
        print("\n=== [1/3] PREPROCESS ===")
        _, _, graphs, nodes_description = run_preprocess(
            schema_file_path=args.schema_file,
            taxonomy_file_path=args.taxonomy_file,
            root_nodes_uri_to_expand=args.root_nodes,
            n_random_leaves_to_expand=args.n_random_leaves,
            leaf_padding=args.leaf_padding,
            descriptions_path=args.descriptions_file,
            output_folder=proc_folder,
            user_agent=args.user_agent,
        )

    if "method" in stages:
        print("\n=== [2/3] METHOD ===")
        sim_matrixes, _, rec_graphs, graph_to_reconstructed = run_method(
            input_graphs_or_folder=graphs,
            nodes_description_dict_or_path=nodes_description,
            models_name=args.models,
            models_kwargs=models_kwargs,
            transform_tau=args.transform_tau,
            connection_criterias=args.criteria,
            output_folder=proc_folder,
            log_path=f"{results_folder}{run_name}_log.txt",
        )

    results = None
    if "metrics" in stages:
        print("\n=== [3/3] METRICS ===")
        results = run_metrics(
            input_graphs_or_folder=graphs,
            reconstructed_graphs_or_folder=rec_graphs,
            sim_matrix_or_folder=sim_matrixes,
            graph_to_reconstructed_dict_or_path=graph_to_reconstructed,
            output_path=results_folder + run_name,
        )

    print(f"\nPipeline finished. Stages run: {', '.join(stages)}")
    print(f"Intermediate data: {proc_folder}")
    if results is not None:
        print(f"Results: {results_folder}{run_name}.json")
    print(f"Config:  {config_path}")
    return results


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)