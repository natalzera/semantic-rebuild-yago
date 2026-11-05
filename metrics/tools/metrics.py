import numpy as np
import networkx as nx
from typing import Tuple, Dict
from utils import KnowledgeGraph

class KnowledgeGraphMetrics:
    def _get_aligned_adjacency_matrices(self):
        """
        Retorna as matrizes de adjacência de ambos os grafos alinhadas
        pela mesma ordenação de nós para permitir comparação direta elemento a elemento.
        """
        base_graph = self.base_graph.get_nx_graph().copy()
        rec_graph = self.reconstructed_graph.get_nx_graph().copy()

        all_nodes = sorted(list(set(base_graph.nodes()) | set(rec_graph.nodes())))
        base_graph.add_nodes_from(n for n in all_nodes if n not in base_graph)
        rec_graph.add_nodes_from(n for n in all_nodes if n not in rec_graph)

        a_base = nx.to_numpy_array(base_graph, nodelist=all_nodes, weight=None, dtype=int)
        a_reconstr = nx.to_numpy_array(rec_graph, nodelist=all_nodes, weight=None, dtype=int)
        return a_base, a_reconstr


    def _get_aligned_similarity_matrix(self, similarity_matrix: np.ndarray):
        """
        Retorna a matriz de similaridade alinhada pela mesma ordenação de nós.
        """
        base_nodes = self.base_graph.get_nx_graph().nodes()
        rec_nodes = self.reconstructed_graph.get_nx_graph().nodes()

        all_nodes = sorted(list(set(base_nodes) | set(rec_nodes)))
        n = len(all_nodes)

        # build index arrays for vectorized reindexing
        idx = {node: i for i, node in enumerate(rec_nodes)}
        positions = [idx.get(node) for node in all_nodes]

        # rows/cols that exist in each original matrix
        valid = [i for i, p in enumerate(positions) if p is not None]
        src = [positions[i] for i in valid]

        aligned_similarity_matrix = np.full((n, n), 0, dtype=float)
        aligned_similarity_matrix[np.ix_(valid, valid)] = similarity_matrix[np.ix_(src, src)]
        return aligned_similarity_matrix


    def __init__(self, base_graph: KnowledgeGraph, reconstructed_graph: KnowledgeGraph, similarity_matrix: np.ndarray):
        self.base_graph = base_graph
        self.reconstructed_graph = reconstructed_graph
        self.similarity_matrix = self._get_aligned_similarity_matrix(similarity_matrix)

        self.base_graph_adj, self.reconstructed_graph_adj = self._get_aligned_adjacency_matrices()
        self.base_graph_uni = self.base_graph.get_nx_graph().to_undirected()
        self.reconstructed_graph_uni = self.reconstructed_graph.get_nx_graph().to_undirected()


    def relative_frobenius_error_adj(self) -> float:
        """
        Mede a discrepância global ponto a ponto entre a matriz de adjacência real e a reconstruída.
        Retorno:
        - 0: sem erro
        - >0 (até infinito): valor do erro da discrepância
        """
        norm_diff = np.linalg.norm(self.base_graph_adj - self.reconstructed_graph_adj, ord='fro')
        norm_base = np.linalg.norm(self.base_graph_adj, ord='fro')

        if norm_base == 0:
            return 0.0 if norm_diff == 0 else float('inf')
        return float(norm_diff / norm_base)


    def edge_classification_metrics(self) -> Dict[str, float]:
        """
        Tratam a presença de cada aresta como um problema de classificação binária (1 se existe aresta, 0 caso contrário).
        Retorno (precision/recall/f1):
        - 0: sem correspondência
        - 1: grafos idênticos
        """
        # Binarização/Planificação das matrizes de adjacência
        flat_base = (self.base_graph_adj.flatten() > 0).astype(int)
        flat_rec = (self.reconstructed_graph_adj.flatten() > 0).astype(int)

        tp = np.sum((flat_base == 1) & (flat_rec == 1))
        fp = np.sum((flat_base == 0) & (flat_rec == 1))
        fn = np.sum((flat_base == 1) & (flat_rec == 0))

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * (precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }


    def relative_triangle_error(self) -> float:
        """
        Mede o desvio percentual no número total de cliques de tamanho 3 (triângulos) no grafo reconstruído em relação ao original.
        Retorno:
        - -1: o grafo reconstruído tem zero triângulos)
        - 0: o grafo reconstruído possui exatamente o mesmo número de triângulos do original
        - >0 (até infinito): gerou mais triângulos do que o original
        """
        # nx.triangles retorna a contagem por nó; a soma total é dividida por 3
        t_base = sum(nx.triangles(self.base_graph_uni).values()) // 3
        t_rec = sum(nx.triangles(self.reconstructed_graph_uni).values()) // 3

        if t_base == 0:
            return 0.0 if t_rec == 0 else float('inf')
        return float((t_rec - t_base) / t_base)


    def relative_average_path_length_error(self) -> float:
        """
        Calcula o erro relativo do comprimento médio do caminho mais curto.
        Retorno:
        - <0 (até -1): O grafo reconstruído possui caminhos mais curtos
        - 0: Preservação perfeita das distâncias entre os nós
        - >0 (até infinito):  O grafo reconstruído possui caminhos mais longos
        """
        def get_lcc_path_length(g):
            if nx.is_connected(g):
                return nx.average_shortest_path_length(g)
            else:
                # Fallback para maior componente conexa (LCC)
                largest_cc = max(nx.connected_components(g), key=len)
                subgraph = g.subgraph(largest_cc)
                if len(subgraph) > 1:
                    return nx.average_shortest_path_length(subgraph)
                return 0.0

        l_base = get_lcc_path_length(self.base_graph_uni)
        l_rec = get_lcc_path_length(self.reconstructed_graph_uni)

        if l_base == 0:
            return 0.0 if l_rec == 0 else float('inf')
        return float((l_rec - l_base) / l_base)


    def relative_average_clustering_error(self) -> float:
        """
        Calcula o erro relativo do coeficiente de agrupamento médio local (clustering médio).
        Retorno:
        - -1: O grafo reconstruído apresenta agrupamento local nulo.
        - 0: A propensão média a agrupamentos locais foi mantida idêntica à do grafo original.
        - >0 (até infinito): O grafo reconstruído possui vizinhanças significativamente mais densas e clusterizadas do que o original.
        """
        c_base = nx.average_clustering(self.base_graph_uni)
        c_rec = nx.average_clustering(self.reconstructed_graph_uni)

        if c_base == 0:
            return 0.0 if c_rec == 0 else float('inf')
        return float((c_rec - c_base) / c_base)

    def parent_prediction_accuracy(self) -> float:
        """
        Mede a proporção de nós cujos conjuntos de pais diretos foram exatamente reconstruídos.
        Retorno:
        - 1.0: todos os pais foram identificados corretamente
        - 0.0: nenhum pai foi identificado corretamente
        """
        base_adj = self.base_graph_adj
        reconstructed_adj = self.reconstructed_graph_adj

        if base_adj.shape[0] == 0:
            return 0.0

        matches = np.all(base_adj == reconstructed_adj, axis=0)

        return float(np.mean(matches))


    def _get_sorted_reduced_eigenvalues(self, reverse: bool = False, k: int = None) -> Tuple[np.ndarray, np.ndarray]:
        spec_base = nx.adjacency_spectrum(self.base_graph_uni).real
        spec_rec = nx.adjacency_spectrum(self.reconstructed_graph_uni).real

        if k is not None:
            spec_base = spec_base[:k]
            spec_rec = spec_rec[:k]

        # Preenchimento de zeros caso os grafos tenham número de nós ligeiramente diferente
        max_len = max(len(spec_base), len(spec_rec))
        spec_base = np.pad(spec_base, (0, max_len - len(spec_base)))
        spec_rec = np.pad(spec_rec, (0, max_len - len(spec_rec)))

        return sorted(spec_base, reverse=reverse), sorted(spec_rec, reverse=reverse)


    def adjacency_spectral_distance(self, k: int = None) -> float:
        """
        Mede a distância Euclidiana (L2) entre o conjunto de autovalores ordenados das respectivas matrizes estruturais dos grafos.
        Com k especificado, pega apenas os k autovalores mais relevantes ordenados.
        Retorno:
        - 0: Os grafos são co-espectrais (possuem exatamente o mesmo espectro de autovalores)
        - >0 (até infinito): Maior divergência na macroestrutura dos grafos.
        """
        spec_base, spec_rec = self._get_sorted_reduced_eigenvalues(reverse=True, k=k)
        return float(np.sqrt(np.sum((np.array(spec_base) - np.array(spec_rec)) ** 2)))


    def combinatorial_laplacian_spectral_distance(self, k: int = None) -> float:
        """
        Mede a distância Euclidiana (L2) entre o conjunto de autovalores ordenados das respectivas matrizes estruturais dos grafos.
        Com k especificado, pega apenas os k autovalores mais relevantes ordenados.
        Retorno:
        - 0: Os grafos são co-espectrais (possuem exatamente o mesmo espectro de autovalores)
        - >0 (até infinito): Maior divergência na macroestrutura dos grafos.
        """
        spec_base, spec_rec = self._get_sorted_reduced_eigenvalues(reverse=False, k=k)
        return float(np.sqrt(np.sum((np.array(spec_base) - np.array(spec_rec)) ** 2)))


    def normalized_laplacian_spectral_distance(self, k: int = None) -> float:
        """
        Mede a distância Euclidiana (L2) entre o conjunto de autovalores ordenados das respectivas matrizes estruturais dos grafos.
        Com k especificado, pega apenas os k autovalores mais relevantes ordenados.
        Retorno:
        - 0: Os grafos são co-espectrais (possuem exatamente o mesmo espectro de autovalores)
        - >0 (2√N): Maior divergência na macroestrutura dos grafos.
        """
        spec_base, spec_rec = self._get_sorted_reduced_eigenvalues(reverse=False, k=k)
        return float(np.sqrt(np.sum((np.array(spec_base) - np.array(spec_rec)) ** 2)))


    #### Métricas que comparam o grafo base com a matriz de similaridade gerada ####


    def _get_plain_adj_and_sim_matrices(self, clipped: bool = False):
        # para evitar erros numéricos (log(0))
        sim_matrix = np.clip(self.similarity_matrix, 1e-7, 1.0 - 1e-7) if clipped else self.similarity_matrix

        # ignora self-loops (diagonal principal)
        mask = ~np.eye(self.base_graph_adj.shape[0], dtype=bool)
        y_true = self.base_graph_adj[mask].reshape(-1)
        y_scores = sim_matrix[mask].reshape(-1)
        return y_true, y_scores


    def average_precision_sim(self) -> float:
        """
        Calcula a precisão média (Average Precision) sob a curva Precision-Recall. Ideal para grafos reais esparsos.
        Retorno:
        - 0: sem correspondência
        - 1: grafos idênticos (maior similaridade)
        """
        y_true, y_scores = self._get_plain_adj_and_sim_matrices()

        # Ordena os scores de forma decrescente
        sorted_indices = np.argsort(-y_scores)
        y_true_sorted = y_true[sorted_indices]

        # Precisão em cada rank acumulado
        true_positives = np.cumsum(y_true_sorted)
        retrieved_elements = np.arange(1, len(y_true_sorted) + 1)
        precisions = true_positives.astype(float) / retrieved_elements.astype(float)

        total_positives = np.sum(y_true).astype(float)
        if total_positives == 0:
            return 0.0

        return float(np.sum(precisions * y_true_sorted) / total_positives)


    def auc_roc_sim(self) -> float:
        """
        Calcula a Área sob a Curva ROC de forma exata usando o teste de postos de Wilcoxon-Mann-Whitney.
        Retorno:
        - 0.5: acerto aleatório
        - 1: grafos idênticos (maior similaridade)
        """
        y_true, y_scores = self._get_plain_adj_and_sim_matrices()

        pos_scores = y_scores[y_true == 1]
        neg_scores = y_scores[y_true == 0]

        n_pos = len(pos_scores)
        n_neg = len(neg_scores)

        if n_pos == 0 or n_neg == 0:
            return 0.5

        # Junta os grupos e computa os ranks de ordenação
        all_scores = np.concatenate([pos_scores, neg_scores])
        all_targets = np.concatenate([np.ones_like(pos_scores), np.zeros_like(neg_scores)])

        sorted_indices = np.argsort(all_scores)
        sorted_targets = all_targets[sorted_indices]

        # Soma dos ranks dos exemplos positivos
        ranks = np.arange(1, len(all_scores) + 1)
        pos_ranks_sum = np.sum(ranks * sorted_targets)

        return float((pos_ranks_sum - (n_pos * (n_pos + 1)) / 2.0) / (n_pos * n_neg))


    def binary_cross_entropy_sim(self) -> float:
        """
        Mede a distância de informação probabilística (BCE) entre a matriz de adjacência real e a matriz de similaridade contínua.
        Retorno:
        - 0: atribuição probabilística perfeita para as arestas
        - >0 (até infinito): valor do BCE loss
        """
        y_true, y_scores = self._get_plain_adj_and_sim_matrices(clipped=True)
        return float(-np.mean(y_true * np.log(y_scores) + (1 - y_true) * np.log(1 - y_scores)))

    def get_all_metrics(self, k: int = None) -> Dict[str, float]:
        """
        Executa todas as métricas disponíveis e retorna um dicionário único,
        onde a chave é o nome da métrica e o valor é o resultado calculado.

        Parâmetros:
        - k: número de autovalores a considerar nas métricas espectrais (None = todos)
        """
        metrics: Dict[str, float] = {
            "relative_frobenius_error_adj": self.relative_frobenius_error_adj(),
            "relative_triangle_error": self.relative_triangle_error(),
            "relative_average_path_length_error": self.relative_average_path_length_error(),
            "relative_average_clustering_error": self.relative_average_clustering_error(),
            "parent_prediction_accuracy": self.parent_prediction_accuracy(),
        }

        # Métricas baseadas na matriz de adjacência reconstruída

        # edge_classification_metrics retorna um dict próprio -> "achatamos" com prefixo
        for key, value in self.edge_classification_metrics().items():
            metrics[f"edge_classification_{key}"] = value

        # Métricas espectrais
        metrics["adjacency_spectral_distance"] = self.adjacency_spectral_distance(k=k)
        metrics["combinatorial_laplacian_spectral_distance"] = self.combinatorial_laplacian_spectral_distance(k=k)
        metrics["normalized_laplacian_spectral_distance"] = self.normalized_laplacian_spectral_distance(k=k)

        # Métricas baseadas na matriz de similaridade
        metrics["average_precision_sim"] = self.average_precision_sim()
        metrics["auc_roc_sim"] = self.auc_roc_sim()
        metrics["binary_cross_entropy_sim"] = self.binary_cross_entropy_sim()

        return metrics
