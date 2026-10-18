import torch
from utils import KnowledgeGraph
from logger import MethodValidator

class GraphReconstructor:
    # acho que não usarei essa máscara, pois a matriz não é simétrica
    def _get_matrix_triu_mask(self):
        n = self.similarity_matrix.shape[0]
        return torch.triu(torch.ones(n, n, dtype=torch.bool, device=self.similarity_matrix.device), diagonal=1)

    def _get_off_diagonal_mask(self):
        n = self.similarity_matrix.shape[0]
        return ~torch.eye(n, dtype=torch.bool, device=self.similarity_matrix.device)

    def __init__(
        self,
        orig_graph: KnowledgeGraph,
        similarity_matrix: torch.Tensor,
        log_path: str | None = None,
    ):
        self.orig_graph = orig_graph
        self.similarity_matrix = similarity_matrix
        self.mask = self._get_off_diagonal_mask()

        self.validator = None
        if log_path is not None:
            self.validator = MethodValidator(
                orig_graph=self.orig_graph,
                mask=self.mask,
                log_path=log_path,
            )
            self.validator.check_mask_covers_true_edges()

    # Método 1
    def _edge_mask_by_mean_std(self, k: float = 1.0) -> torch.Tensor:
        """
        Baseado na distribuição dos valores da similaridade, valores acima de k vezes
        o desvio padrão são considerados arestas.
        """
        sim_masked = self.similarity_matrix[self.mask]
        mu = sim_masked.mean()
        sigma = sim_masked.std()
        threshold = mu + k * sigma
        return (self.similarity_matrix >= threshold) & self.mask

    # Método 2
    def _edge_mask_by_bernoulli(self) -> torch.Tensor:
        """
        Aplica amostragem probabilística de Bernoulli elemento a elemento.
        Valores mais altos de similaridade terão maior probabilidade de se tornarem arestas.
        """
        sim_masked = self.similarity_matrix[self.mask]
        s_min = sim_masked.min()
        s_max = sim_masked.max()

        # Normalização Min-Max para transformar scores em probabilidades reais
        if s_max - s_min > 0:
            probs = (self.similarity_matrix - s_min) / (s_max - s_min)
        else:
            probs = torch.zeros_like(self.similarity_matrix)

        # Amostragem estocástica: joga uma moeda para cada probabilidade calculada
        random_matrix = torch.rand_like(self.similarity_matrix)
        binary_matrix = random_matrix < probs
        return binary_matrix & self.mask

    # Método 3
    def _edge_mask_by_volume(self) -> torch.Tensor:
        """
        Define o threshold dinamicamente para que o grafo reconstruído possua exatamente
        o mesmo volume (número de arestas) do grafo original.
        """
        sim_masked = torch.where(
            self.mask,
            self.similarity_matrix,
            torch.full_like(self.similarity_matrix, float('-inf'))
        )

        flat_sorted_indices = torch.argsort(sim_masked.flatten(), descending=True)
        num_edges = self.orig_graph.get_nx_graph().number_of_edges()
        top_indices = flat_sorted_indices[:num_edges]

        edge_mask = torch.zeros_like(self.similarity_matrix, dtype=torch.bool)
        edge_mask.view(-1)[top_indices] = True
        return edge_mask

    # Método 4
    def _edge_mask_by_max_f1(self) -> torch.Tensor:
        """
        Varre os scores de similaridade para encontrar o threshold ótimo que
        maximiza o F1-Score em relação à topologia real do grafo de origem.
        """
        A = torch.as_tensor(self.orig_graph.get_adjacency_matrix(), device=self.similarity_matrix.device)
        y_true = A[self.mask].float()
        y_scores = self.similarity_matrix[self.mask]

        order = torch.argsort(y_scores, descending=True)
        tp = torch.cumsum(y_true[order], dim=0)
        k = torch.arange(1, len(order) + 1, device=tp.device)

        prec = tp / k
        rec = tp / y_true.sum().clamp(min=1)
        f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-12)

        threshold = y_scores[order][torch.argmax(f1)]
        return (self.similarity_matrix >= threshold) & self.mask

    def _filter_edges(self, edge_mask_criteria: str = None):
        """
        Dada uma matriz de similaridade, retorna as arestas (pares de índices) que passam no critério
        escolhido por "edge_mask_criteria".

        Retorna:
            edge_indices: tensor (E, 2) com pares de índices (row, col), onde row < col
            edge_values: tensor (E,) com os valores de similaridade correspondentes
        """
        edge_mask = None
        if edge_mask_criteria == "mean_std":
            edge_mask = self._edge_mask_by_mean_std()
        elif edge_mask_criteria == "bernoulli":
            edge_mask = self._edge_mask_by_bernoulli()
        elif edge_mask_criteria == "volume":
            edge_mask = self._edge_mask_by_volume()
        elif edge_mask_criteria == "max_f1":
            edge_mask = self._edge_mask_by_max_f1()
        else:
            raise ValueError(f"edge_mask_criteria Inválido: {edge_mask_criteria}")

        edge_indices = edge_mask.nonzero(as_tuple=False)
        edge_values = self.similarity_matrix[edge_mask]

        return edge_indices, edge_values

    def build_graph(self, edge_mask_criteria: str) -> KnowledgeGraph:
        edge_indices, _ = self._filter_edges(edge_mask_criteria)
        nodes = self.orig_graph.get_node_list()
        label = self.orig_graph.get_edge_list()[0]

        if self.validator is not None:
            self.validator.add_title_line(edge_mask_criteria)
            self.validator.error_breakdown(edge_indices)

        result_graph = KnowledgeGraph()
        for node in nodes:  # keep every node, in the original order
            result_graph.add_node(node)

        result_graph.add_triplets(
            (nodes[i], nodes[j], label) for i, j in edge_indices.cpu().tolist()
        )
        return result_graph
