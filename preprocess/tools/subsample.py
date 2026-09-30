"""
Abordagens implementadas:
1. de baixo pra cima:
    - encontrar todos nós folhas
    - selecionar N deles aleatoriamente (ou não) para compor o grafo (parametro N)
        - a seleção dos nós pode tentar equilibrar as amostras em cada classe pai (solução meio complexa, não sei se vou fazer)
    - subir a árvore populando o grafo com seus pais e as relações acima deles

2. de cima pra baixo:
    - escolher um nó/ramo de alto nível na hierarquia (parâmetro)
    - expandir recursivamente seus filhos até chegar na raiz
    - o grafo pode ser gerado a partir de um ramo (foco na distinção dos elementos no ramo) ou vários (foco na distinção entre os ramos). Mas preferencialmente usarei mais a técnica para 1 ramo, já que a primeira abordagem lida melhor com essa distinção entre ramos.
"""

import random
from rdflib import Graph, URIRef, Namespace
from rdflib.namespace import RDFS

from utils import KnowledgeGraph


class KGBuilder:
    def load_rdf_graph(self) -> Graph:
        g = Graph()
        g.parse(self.ttl_path, format="turtle")
        return g

    def __init__(self, ttl_path: str):
        self.ttl_path = ttl_path
        self.kg = KnowledgeGraph()
        self.rdf_graph = self.load_rdf_graph()
        self.predicate = str(list(self.rdf_graph.predicates())[0]) # Estou considerando que o grafo possui apenas um tipo de predicado

    def clean_kg(self):
        self.kg = KnowledgeGraph()

    def _expand_recursive(self, initial_node, expansor_method, triplet_builder, visited):
        if initial_node in visited:
            return
        visited.add(initial_node)

        node_uri = URIRef(initial_node)
        next_nodes = expansor_method(node_uri)

        for node in next_nodes:
            node_str = str(node)
            self.kg.add_triplet(triplet_builder(node_str, initial_node))

            self._expand_recursive(node_str, expansor_method, triplet_builder, visited)

    def expand_to_root(self, initial_node: str) -> KnowledgeGraph:
        visited = set()
        expansor = lambda node_uri: list(self.rdf_graph.objects(node_uri, RDFS.subClassOf))
        triplet_builder = lambda parent_str, child_str: (child_str, parent_str, self.predicate)
        self._expand_recursive(initial_node, expansor, triplet_builder, visited)
        return self.kg.copy()

    def expand_to_leaf(self, initial_node: str) -> KnowledgeGraph:
        visited = set()
        expansor = lambda node_uri: list(self.rdf_graph.subjects(RDFS.subClassOf, node_uri))
        triplet_builder = lambda child_str, parent_str: (child_str, parent_str, self.predicate)
        self._expand_recursive(initial_node, expansor, triplet_builder, visited)
        return self.kg.copy()

    def _get_leaf_nodes(self) -> list:
        """
        A leaf is a node that has a parent (appears as subject of rdfs:subClassOf)
        but is never itself a parent (never appears as object of rdfs:subClassOf).
        """
        subjects = set(self.rdf_graph.subjects(RDFS.subClassOf, None))
        objects = set(self.rdf_graph.objects(None, RDFS.subClassOf))
        return list(subjects - objects)

    def expand_n_random_leaves_to_root(self, n: int) -> KnowledgeGraph | None:
        leaves = self._get_leaf_nodes()
        if not leaves:
            return None

        n = min(n, len(leaves))
        selected_leaves = random.sample(leaves, n)

        visited = set()
        expansor = lambda node_uri: list(self.rdf_graph.objects(node_uri, RDFS.subClassOf))
        triplet_builder = lambda parent_str, child_str: (child_str, parent_str, self.predicate)

        for leaf in selected_leaves:
            self._expand_recursive(str(leaf), expansor, triplet_builder, visited)

        return self.kg.copy()
