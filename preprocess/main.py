import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional

from .tools import extract_namespaces, DescriptionGetter, KGBuilder
from utils import KnowledgeGraph, get_graph_dir


def _process_namespaces(
    input_files: List[str],
    output_folder: Optional[str] = None,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    uri_to_namespaces: Dict[str, str] = {}
    namespaces_to_uri: Dict[str, str] = {}
    for input_file in input_files:
        extract_namespaces(uri_to_namespaces, namespaces_to_uri, input_file)

    if output_folder is not None:
        out = Path(output_folder)
        out.mkdir(parents=True, exist_ok=True)
        for name, data in [
            ("uri_to_namespaces.json", uri_to_namespaces),
            ("namespaces_to_uri.json", namespaces_to_uri),
        ]:
            with open(out / name, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    return uri_to_namespaces, namespaces_to_uri


class SamplesGenerator:
    def __init__(
        self,
        input_ttl_file: str,
        root_nodes: List[str],
        n_random_leaves: List[int],
        leaf_padding: int = 0,
        output_folder: Optional[str] = None,
        run_name: Optional[str] = None,
    ):
        self.builder = KGBuilder(input_ttl_file)
        self.builder.clean_kg()

        self.root_nodes = root_nodes
        self.n_random_leaves = n_random_leaves
        self.leaf_padding = leaf_padding
        self.output_folder = output_folder
        self.run_name = run_name
        self.generated_graphs: Dict[str, KnowledgeGraph] = {}

    def _unique_name(self, base: str) -> str:
        name = base
        i = 2
        while name in self.generated_graphs:
            name = f"{base}_{i}"
            i += 1
        return name

    def _register(self, graph_name: str, graph: KnowledgeGraph):
        self.generated_graphs[graph_name] = graph
        if self.output_folder is not None:
            out_dir = get_graph_dir(self.output_folder, graph_name, self.run_name)
            graph.save_graph(str(out_dir / graph_name))
        self.builder.clean_kg()

    def _get_subsamples_by_roots(self):
        for root_node in self.root_nodes:
            print(f"Expandindo {root_node}")
            last = root_node.rstrip("/").replace("#", "/").split("/")[-1]
            graph_name = self._unique_name(f"{last}_expanded")
            self._register(graph_name, self.builder.expand_to_leaf(root_node, self.leaf_padding))

    def _get_subsamples_by_random_leaves(self):
        for n in self.n_random_leaves:
            print(f"Gerando grafo de {n} folhas aleatórias")
            graph_name = self._unique_name(f"{n}_random_leaves")
            self._register(graph_name, self.builder.expand_n_random_leaves_to_root(n, self.leaf_padding))

    def generate_graphs(self) -> Dict[str, KnowledgeGraph]:
        self._get_subsamples_by_roots()
        self._get_subsamples_by_random_leaves()
        return self.generated_graphs


def execute(
    schema_file_path: str,
    taxonomy_file_path: str,
    root_nodes_uri_to_expand: List[str],
    n_random_leaves_to_expand: List[int],
    leaf_padding: int,
    descriptions_path: str,
    output_folder: Optional[str] = None,
    run_name: Optional[str] = None,
    user_agent: str = "my-project/1.0 (me@example.com)",
):
    """Runs the preprocessing pipeline.

    Example:
        schema_file_path: DATA_FOLDER + "yago-schema.ttl"
        taxonomy_file_path: DATA_FOLDER + "yago-taxonomy.ttl"
        root_nodes_uri_to_expand: ['http://yago-knowledge.org/resource/AstronomicalObject']
        n_random_leaves_to_expand: [10, 25, 500, 1000]
        descriptions_path: PROC_DATA_FOLDER + "descriptions.json"
        output_folder: PROC_DATA_FOLDER
    """
    print("Mapeando namespaces...")
    uri_to_namespaces, namespaces_to_uri = _process_namespaces(
        input_files=[schema_file_path, taxonomy_file_path],
        output_folder=output_folder,
    )

    print("Gerando subamostras...")
    generator = SamplesGenerator(
        input_ttl_file=taxonomy_file_path,
        root_nodes=root_nodes_uri_to_expand,
        n_random_leaves=n_random_leaves_to_expand,
        leaf_padding=leaf_padding,
        output_folder=output_folder,
        run_name=run_name,
    )
    graphs = generator.generate_graphs()

    print("Capturando labels e descrições dos nós...")
    getter = DescriptionGetter(user_agent=user_agent)
    nodes_description = getter.run(ttl_path=taxonomy_file_path, out_path=descriptions_path)

    print("Pré-processamento finalizado!")
    return uri_to_namespaces, namespaces_to_uri, graphs, nodes_description
