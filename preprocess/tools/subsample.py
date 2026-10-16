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
from collections import defaultdict
from typing import Callable, Iterable
from rdflib import Graph, URIRef, Namespace
from rdflib.namespace import RDFS

from utils import KnowledgeGraph


class KGBuilder:
    def load_rdf_graph(self, ttl_path) -> Graph:
        g = Graph()
        g.parse(ttl_path, format="turtle")
        return g

    def __init__(self, ttl_path: str):
        self.kg = KnowledgeGraph()
        self.rdf_graph = self.load_rdf_graph(ttl_path)
        self.predicate = str(list(self.rdf_graph.predicates())[0]) # Estou considerando que o grafo possui apenas um tipo de predicado

    def clean_kg(self):
        self.kg = KnowledgeGraph()

    def _get_leaf_nodes(self) -> list:
        """
        A leaf is a node that has a parent (appears as subject of rdfs:subClassOf)
        but is never itself a parent (never appears as object of rdfs:subClassOf).
        """
        subjects = set(self.rdf_graph.subjects(RDFS.subClassOf, None))
        objects = set(self.rdf_graph.objects(None, RDFS.subClassOf))
        return list(subjects - objects)

    def _get_ancestors(self, node: str, n_levels: int) -> set[str]:
        """
        Sobe n_levels na hierarquia a partir de node, suportando
        múltiplos pais por nó (DAG).

        Retorna o conjunto de nós alcançados após n_levels passos.
        Se um ramo chegar à raiz antes de completar n_levels,
        a própria raiz é mantida no conjunto (mesmo comportamento
        de parar na raiz da versão com pai único).
        """
        frontier = {URIRef(node)}

        for _ in range(n_levels):
            next_frontier = set()

            for current in frontier:
                parents = set(
                    self.rdf_graph.objects(current, RDFS.subClassOf)
                )
                if parents:
                    next_frontier.update(parents)
                else:
                    # Já é raiz neste ramo: mantém o nó.
                    next_frontier.add(current)

            if next_frontier == frontier:
                break  # Todos os ramos já estão na raiz.

            frontier = next_frontier

        return {str(n) for n in frontier}

    def _collect_triplets(
        self,
        initial_nodes: Iterable[str],
        neighbors: Callable[[str], list[tuple[str, str]]],
        follow: int,
    ) -> set[tuple]:
        """
        DFS genérico sobre a hierarquia.

        neighbors(node) -> lista de arestas (child, parent) incidentes em node.
        follow: índice do elemento da aresta que será visitado em seguida
                (0 = child, descendo; 1 = parent, subindo).

        Retorna um set de triplas (child, parent, predicate).
        """
        triplets = set()
        visited = set()
        stack = list(initial_nodes)

        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)

            for edge in neighbors(node):
                triplets.add((*edge, self.predicate))
                stack.append(edge[follow])

        return triplets

    def _parent_edges(self, child: str) -> list[tuple[str, str]]:
        return [
            (child, str(p))
            for p in self.rdf_graph.objects(URIRef(child), RDFS.subClassOf)
        ]

    def _child_edges(self, parent: str) -> list[tuple[str, str]]:
        return [
            (str(c), parent)
            for c in self.rdf_graph.subjects(RDFS.subClassOf, URIRef(parent))
        ]

    def _collect_ancestors_to_root(self, initial_nodes: set[str]) -> set[tuple]:
        return self._collect_triplets(initial_nodes, self._parent_edges, follow=1)

    def _collect_descendant_triplets(self, initial_node: str) -> set[tuple]:
        return self._collect_triplets([initial_node], self._child_edges, follow=0)

    def _trim_leaf_padding(
        self,
        triplets: set[tuple],
        leaf_padding: int,
    ) -> set[tuple]:
        """
        Remove os últimos `leaf_padding` níveis de cada ramo.
        A operação é feita de baixo para cima, sem precisar
        recalcular a profundidade dos nós.
        """
        if leaf_padding <= 0 or not triplets:
            return triplets

        # Quantos filhos cada nó possui.
        children_count = defaultdict(int)

        # Pais de cada nó.
        parents_by_child = defaultdict(list)

        for child, parent, predicate in triplets:
            children_count[parent] += 1
            parents_by_child[child].append(
                (parent, predicate)
            )

        # Todos os nós presentes no subgrafo.
        nodes = set()
        for child, parent, _ in triplets:
            nodes.add(child)
            nodes.add(parent)

        # Folhas atuais: nós que não possuem filhos.
        leaves = {
            node
            for node in nodes
            if children_count[node] == 0
        }

        removed_triplets = set()
        for _ in range(leaf_padding):
            if not leaves:
                break

            next_leaves = set()

            for leaf in leaves:
                # Remove a ligação da folha para seu pai.
                for parent, predicate in parents_by_child.get(
                    leaf, []
                ):
                    triplet = (leaf, parent, predicate)
                    if triplet in removed_triplets:
                        continue

                    removed_triplets.add(triplet)
                    children_count[parent] -= 1

                    # O pai acabou de se tornar uma folha.
                    if children_count[parent] == 0:
                        next_leaves.add(parent)

            leaves = next_leaves

        return triplets - removed_triplets

    # ---------------------------------------------------------
    # Métodos principais
    # ---------------------------------------------------------

    def expand_n_random_leaves_to_root(
        self,
        n: int,
        leaf_padding: int = 0,
    ) -> KnowledgeGraph | None:
        """
        Seleciona n folhas aleatórias, sobe `leaf_padding`
        níveis em cada uma e expande esses ancestrais até a raiz.
        """
        leaves = self._get_leaf_nodes()
        if not leaves:
            return None

        n = min(n, len(leaves))
        selected_leaves = random.sample(leaves, n)

        # Encontra os ancestrais que funcionarão como
        # folhas efetivas.
        effective_leaves = set()
        for leaf in selected_leaves:
            effective_leaves.update(
                self._get_ancestors(str(leaf), leaf_padding)
            )

        # Expande todos simultaneamente e só depois
        # cria o KnowledgeGraph.
        triplets = self._collect_ancestors_to_root(
            effective_leaves
        )

        # Garante que os nós iniciais sejam preservados
        # mesmo caso algum deles já seja a raiz.
        result = KnowledgeGraph()
        for node in effective_leaves:
            result.add_node(node)
        result.add_triplets(list(triplets))

        return result

    def expand_to_leaf(
        self,
        initial_node: str,
        leaf_padding: int = 0,
    ) -> KnowledgeGraph:
        """
        Expande completamente os descendentes de initial_node
        e remove os últimos `leaf_padding` níveis.
        A expansão completa é feita primeiro e o pruning
        acontece posteriormente, de baixo para cima.
        """
        triplets = self._collect_descendant_triplets(
            initial_node
        )

        triplets = self._trim_leaf_padding(
            triplets,
            leaf_padding
        )

        result = KnowledgeGraph()

        # O nó inicial deve sempre permanecer no resultado,
        # mesmo se todo o restante tiver sido removido.
        result.add_node(initial_node)
        result.add_triplets(list(triplets))
        return result
