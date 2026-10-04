from statistics import median
from typing import Any

import networkx as nx

from utils import KnowledgeGraph


class KnowledgeGraphsProperties:
    def __init__(self, knowledge_graph: KnowledgeGraph) -> None:
        """
        Inicializa o objeto responsável por calcular propriedades
        estruturais de um Knowledge Graph.

        Parameters
        ----------
        knowledge_graph : KnowledgeGraph
            Objeto KnowledgeGraph utilizado para obter o grafo NetworkX.
        """
        self.knowledge_graph: KnowledgeGraph = knowledge_graph
        self.graph: nx.DiGraph = knowledge_graph.get_nx_graph()

    def _number_of_nodes(self) -> int:
        """
        Número de nós presentes no grafo.

        Representa a quantidade de entidades/vértices do grafo.

        Range:
            [0, +inf)
        """
        return self.graph.number_of_nodes()

    def _number_of_edges(self) -> int:
        """
        Número de arestas presentes no grafo.

        Representa a quantidade de relações direcionadas existentes
        entre os nós.

        Range:
            [0, +inf)
        """
        return self.graph.number_of_edges()

    def _average_degree(self) -> float:
        """
        Grau médio dos nós do grafo.

        Para um grafo direcionado, o grau de um nó é definido como
        a soma de seu in-degree e out-degree.

        Range:
            [0, +inf)
        """
        number_of_nodes: int = self.graph.number_of_nodes()

        if number_of_nodes == 0:
            return 0.0

        degrees: list[int] = [
            degree for _, degree in self.graph.degree()
        ]

        return sum(degrees) / number_of_nodes

    def _average_in_degree(self) -> float:
        """
        Grau médio de entrada dos nós do grafo.

        Representa o número médio de arestas que chegam a cada nó.

        Range:
            [0, +inf)
        """
        number_of_nodes: int = self.graph.number_of_nodes()

        if number_of_nodes == 0:
            return 0.0

        return sum(
            degree for _, degree in self.graph.in_degree()
        ) / number_of_nodes

    def _average_out_degree(self) -> float:
        """
        Grau médio de saída dos nós do grafo.

        Representa o número médio de arestas que saem de cada nó.

        Range:
            [0, +inf)
        """
        number_of_nodes: int = self.graph.number_of_nodes()

        if number_of_nodes == 0:
            return 0.0

        return sum(
            degree for _, degree in self.graph.out_degree()
        ) / number_of_nodes

    def _median_degree(self) -> float:
        """
        Grau mediano dos nós do grafo.

        Representa o valor central da distribuição dos graus totais
        (in-degree + out-degree) dos nós.

        Range:
            [0, +inf)
        """
        degrees: list[int] = [
            degree for _, degree in self.graph.degree()
        ]

        if not degrees:
            return 0.0

        return float(median(degrees))

    def _maximum_degree(self) -> int:
        """
        Grau máximo observado no grafo.

        Representa o maior grau total (in-degree + out-degree)
        observado em um único nó.

        Range:
            [0, +inf)
        """
        if self.graph.number_of_nodes() == 0:
            return 0

        return max(
            degree for _, degree in self.graph.degree()
        )

    def _maximum_in_degree(self) -> int:
        """
        Grau máximo de entrada observado no grafo.

        Representa o maior número de arestas direcionadas para um único nó.

        Range:
            [0, |V| - 1]
        """
        if self.graph.number_of_nodes() == 0:
            return 0

        return max(
            degree for _, degree in self.graph.in_degree()
        )

    def _maximum_out_degree(self) -> int:
        """
        Grau máximo de saída observado no grafo.

        Representa o maior número de arestas direcionadas a partir de
        um único nó.

        Range:
            [0, |V| - 1]
        """
        if self.graph.number_of_nodes() == 0:
            return 0

        return max(
            degree for _, degree in self.graph.out_degree()
        )

    def _density(self) -> float:
        """
        Densidade do grafo direcionado.

        Representa a proporção entre o número de arestas existentes
        e o número máximo de arestas direcionadas possíveis.

        Para um grafo simples direcionado com n nós, o número máximo
        de arestas é n * (n - 1).

        Range:
            [0, 1]
        """
        if self.graph.number_of_nodes() == 0:
            return 0.0

        return float(nx.density(self.graph))

    def _number_of_isolated_nodes(self) -> int:
        """
        Número de nós isolados.

        Um nó isolado é aquele que não possui nenhuma aresta de entrada
        ou de saída.

        Range:
            [0, |V|]
        """
        return nx.number_of_isolates(self.graph)

    def _number_of_connected_components(self) -> int:
        """
        Número de componentes fracamente conexos do grafo.

        Como o grafo é direcionado, a direção das arestas é ignorada
        para determinar a conectividade.

        Range:
            [0, |V|]
        """
        if self.graph.number_of_nodes() == 0:
            return 0

        return nx.number_weakly_connected_components(self.graph)

    def _largest_component_ratio(self) -> float:
        """
        Proporção de nós pertencentes ao maior componente fracamente
        conexo.

        Indica a concentração estrutural do grafo em seu maior
        componente.

        Range:
            (0, 1]

        Para um grafo vazio, retorna 0.0.
        """
        number_of_nodes: int = self.graph.number_of_nodes()

        if number_of_nodes == 0:
            return 0.0

        components = nx.weakly_connected_components(self.graph)

        largest_component_size: int = max(
            (len(component) for component in components),
            default=0
        )

        return largest_component_size / number_of_nodes

    def _average_clustering(self) -> float:
        """
        Coeficiente médio de agrupamento do grafo.

        Mede, em média, o grau em que os vizinhos de um nó também
        estão conectados entre si.

        Para grafos direcionados, o NetworkX considera a estrutura
        direcionada no cálculo do coeficiente.

        Range:
            [0, 1]
        """
        if self.graph.number_of_nodes() == 0:
            return 0.0

        return float(nx.average_clustering(self.graph))

    def get_all_properties(self) -> dict[str, Any]:
        """
        Calcula todas as propriedades estruturais do grafo.
        """
        return {
            "number_of_nodes": self._number_of_nodes(),
            "number_of_edges": self._number_of_edges(),
            "average_degree": self._average_degree(),
            "average_in_degree": self._average_in_degree(),
            "average_out_degree": self._average_out_degree(),
            "median_degree": self._median_degree(),
            "maximum_degree": self._maximum_degree(),
            "maximum_in_degree": self._maximum_in_degree(),
            "maximum_out_degree": self._maximum_out_degree(),
            "density": self._density(),
            "number_of_isolated_nodes": self._number_of_isolated_nodes(),
            "number_of_connected_components": (
                self._number_of_connected_components()
            ),
            "largest_component_ratio": (
                self._largest_component_ratio()
            ),
            "average_clustering": self._average_clustering(),
        }
