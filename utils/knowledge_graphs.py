import re
import pickle
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx


class URIMapper:
    # punctuation that shouldn't get a space before/after it when decoded
    _NO_SPACE_BEFORE = set(')' + ',.;:!?')
    _NO_SPACE_AFTER = set('(')

    @staticmethod
    def _decode_hex_escape(m):
        ch = chr(int(m.group(1), 16))
        before = '' if ch in URIMapper._NO_SPACE_BEFORE else ' '
        after = '' if ch in URIMapper._NO_SPACE_AFTER else ' '
        return f'{before}{ch}{after}'

    @staticmethod
    def uri_to_label(uri: str) -> str:
        local = uri.rstrip('/').split('/')[-1]

        # decode YAGO's "_u<hex>_" escapes (e.g. _u0028_ -> "(", _u2013_ -> "–")
        # case-insensitive: handles both "_U0028_" and "_u0028_"
        local = re.sub(
            r'_[uU]([0-9A-Fa-f]{4,6})_',
            URIMapper._decode_hex_escape,
            local
        )

        # drop a trailing Wikidata QID, e.g. "_Q22231106"
        local = re.sub(r'_Q\d+$', '', local)

        # underscores -> spaces, collapse repeats
        local = local.replace('_', ' ')
        local = re.sub(r'\s+', ' ', local).strip()

        # tidy spacing left over around punctuation/parens after decoding
        local = re.sub(r'\(\s+', '(', local)
        local = re.sub(r'\s+\)', ')', local)
        local = re.sub(r'\s+([,.;:!?])', r'\1', local)

        # drop a leading numbering prefix like "1." or "2.1."
        local = re.sub(r'^\d+(\.\d+)*\.\s*', '', local)

        return local

class KnowledgeGraph:
    def __init__(self):
        self.__graph = nx.DiGraph()
        self.__triplets = []

    def save_graph(self, filename: str="graph"):
        nx.write_graphml(self.__graph, filename + ".graphml")
        with open(filename + ".pkl", "wb") as f:
            pickle.dump(self.__triplets, f)

    def read_graph(self, filename: str="graph"):
        self.__graph = nx.read_graphml(filename + ".graphml")
        with open(filename + ".pkl", "rb") as f:
            self.__triplets = pickle.load(f)

    def get_nx_graph(self):
        return self.__graph

    def get_node_list(self):
        return list(self.__graph.nodes())

    def _node_uri_to_namespace(self, node_uri: str, uri_to_namespaces: dict) -> str:
        idx = max(node_uri.rfind("#"), node_uri.rfind("/"))
        if idx == -1:
            return node_uri

        namespace = node_uri[:idx + 1]
        if namespace not in uri_to_namespaces:
            return node_uri

        return uri_to_namespaces[namespace] + node_uri[idx + 1:]

    def get_node_list_namespace(self, uri_to_namespaces: dict) -> list[str]:
        return [self._node_uri_to_namespace(node_uri, uri_to_namespaces) for node_uri in self.get_node_list()]

    def get_nodes_label(self):
        return [URIMapper.uri_to_label(node_uri) for node_uri in self.get_node_list()]

    def get_edge_list(self):
        return list(set(nx.get_edge_attributes(self.__graph, 'label').values()))

    def get_triplets_list(self):
        return self.__triplets

    def __add_node(self, qid: str):
        if qid not in self.__graph:
            self.__graph.add_node(qid)

    def __add_edge_as_triplet(self, triplet: tuple):
        source_qid, target_qid, prop_label = triplet
        self.__graph.add_edge(source_qid, target_qid, label=prop_label)

    def add_triplet(self, new_triplet: tuple):
        if new_triplet in self.__triplets:
            return

        source_qid, target_qid, prop_label = new_triplet
        self.__add_node(source_qid)
        self.__add_node(target_qid)

        self.__triplets.append(new_triplet)
        self.__add_edge_as_triplet(new_triplet)

    def get_distance(self, source_qid: str, target_qid: str) -> int:
        try:
            undirected = self.__graph.to_undirected()
            return nx.shortest_path_length(undirected, source_qid, target_qid)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return -1

    def get_adjacency_matrix(self) -> np.ndarray:
        return nx.to_numpy_array(
            self.__graph,
            nodelist=self.get_node_list(),
            weight=None,
            dtype=int
        )

    def show(self, node_size: int=3000, font_size: int=8):
        nodes_layout = nx.spring_layout(self.__graph, k=0.3, iterations=20)
        labels = dict(zip(self.get_node_list(), self.get_nodes_label()))

        plt.figure(figsize=(12, 10))
        nx.draw(
            self.__graph,
            nodes_layout,
            labels=labels,
            node_size=node_size,
            node_color="red",
            font_size=font_size,
            font_weight="bold"
        )
        plt.show()
