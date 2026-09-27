import json
from typing import List, Dict, Tuple, Optional
from .tools import extract_namespaces, DescriptionGetter, KGBuilder
from utils import KnowledgeGraph


def _process_namespaces(input_files: List[str], output_folder: Optional[str] = None) -> Tuple[Dict[str, str], Dict[str, str]]:
    uri_to_namespaces = {}
    namespaces_to_uri = {}
    for input_file in input_files:
        extract_namespaces(uri_to_namespaces, namespaces_to_uri, input_file)

    if output_folder is not None:
        with open(output_folder + "uri_to_namespaces.json", "w", encoding="utf-8") as f:
            json.dump(uri_to_namespaces, f, ensure_ascii=False, indent=2)

        with open(output_folder + "namespaces_to_uri.json", "w", encoding="utf-8") as f:
            json.dump(namespaces_to_uri, f, ensure_ascii=False, indent=2)

    return uri_to_namespaces, namespaces_to_uri


class SamplesGenerator:
    def __init__(self, input_ttl_file: str, root_nodes: List[str], n_random_leaves: List[int], output_folder: Optional[str] = None):
        self.builder = KGBuilder(input_ttl_file)
        self.builder.clean_kg()

        self.root_nodes = root_nodes
        self.n_random_leaves = n_random_leaves
        self.output_folder = output_folder

        self.generated_graphs = {}

    def _save_graph(self, graph_name: str, graph: KnowledgeGraph):
        if self.output_folder is not None:
            out_dir = f'{self.output_folder}{graph_name}'
            os.makedirs(out_dir, exist_ok=True)
            graph.save_graph(f'{out_dir}/{graph_name}')

    def _get_subsamples_by_roots(self):
        for root_node in self.root_nodes:
            print(f"Expandindo {root_node}")
            graph_name = root_node.split("/")[-1] + '_expanded'
            generated_graph = self.builder.expand_to_leaf(root_node)
            self.generated_graphs[graph_name] = generated_graph
            self._save_graph(graph_name, generated_graph)
            self.builder.clean_kg()

    # TODO: talvez eu possa implementar uma lógica para evitar colisão de nomes quando quiser gerar vários grafos de mesmo n
    def _get_subsamples_by_random_leaves(self):
        for n in self.n_random_leaves:
            print(f"Gerando grafo de {n} folhas aleatórias")
            graph_name = f'{n}_random_leaves'
            generated_graph = self.builder.expand_n_random_leaves_to_root(n)
            self.generated_graphs[graph_name] = generated_graph
            self._save_graph(graph_name, generated_graph)
            self.builder.clean_kg()

    def generate_graphs(self) -> Dict[str, KnowledgeGraph]:
        self._get_subsamples_by_roots()
        self._get_subsamples_by_random_leaves()
        return self.generated_graphs


# schema_file_path: DATA_FOLDER + "yago-schema.ttl"
# taxonomy_file_path: DATA_FOLDER + "yago-taxonomy.ttl"
# root_nodes_uri_to_expand: ['http://yago-knowledge.org/resource/AstronomicalObject', 'http://schema.org/Airport']
# n_random_leaves_to_expand: [10, 25, 500, 1000]
# output_folder: PROC_DATA_FOLDER
def execute(
    schema_file_path: str,
    taxonomy_file_path: str,
    root_nodes_uri_to_expand: List[str],
    n_random_leaves_to_expand: List[int],
    output_folder: Optional[str] = None,
):
    print("Mapeando namespaces...")
    uri_to_namespaces, namespaces_to_uri = _process_namespaces(
        input_files=[schema_file_path, taxonomy_file_path],
        output_folder=output_folder
    )

    print("Gerando subamostras...")
    generator = SamplesGenerator(
        input_ttl_file=taxonomy_file_path,
        root_nodes=root_nodes_uri_to_expand,
        n_random_leaves=n_random_leaves_to_expand,
        output_folder=output_folder
    )
    graphs = generator.generate_graphs()

    print("Capturando labels e descrições dos nós...")
    getter = DescriptionGetter(user_agent="my-project/1.0 (me@example.com)")
    out_path = output_folder + "descriptions.json" if output_folder is not None else None
    nodes_description = getter.run(
        ttl_path=taxonomy_file_path,
        out_path=out_path
    )

    print("Pré-processamento finalizado!")
    return uri_to_namespaces, namespaces_to_uri, graphs, nodes_description
