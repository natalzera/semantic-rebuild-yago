import math
import numpy as np
from typing import Dict
from scipy.stats import hypergeom


class RandomGraphBaseline:
    """
    Estimates random graph reconstruction metrics using
    analytical and statistical methods.

    Supported models:
        - directed: Uniform directed G(n, m), without self-loops.
        - dag: DAG generated from a random topological ordering,
          selecting m edges uniformly among valid forward edges.

    The reference graph is assumed to be a directed DAG.
    """

    MODELS = ("directed", "dag")

    def __init__(
        self,
        reference_adj_matrix: np.ndarray,
        random_state: int | None = None,
    ):
        if reference_adj_matrix.ndim != 2:
            raise ValueError("Adjacency matrix must be 2-dimensional.")

        if reference_adj_matrix.shape[0] != reference_adj_matrix.shape[1]:
            raise ValueError("Adjacency matrix must be square.")

        self.n_nodes = reference_adj_matrix.shape[0]
        self.reference_adj_matrix = reference_adj_matrix

        self.n_edges = int(np.count_nonzero(reference_adj_matrix))

        self.n_possible_edges = self.n_nodes * (self.n_nodes - 1)
        self.n_dag_possible_edges = self.n_possible_edges // 2

        self.rng = np.random.default_rng(random_state)

    def _validate_model(self, model: str) -> None:
        if model not in self.MODELS:
            raise ValueError(
                f"Unknown model '{model}'. "
                f"Available models: {self.MODELS}"
            )

    def _require_positive_edges(self) -> None:
        if self.n_edges == 0:
            raise ValueError(
                "This metric is undefined for an empty reference graph."
            )

    # ---------------------------------------------------------
    # Edge classification metrics
    # ---------------------------------------------------------

    def expected_true_positives(self) -> float:
        """Expected number of correctly reconstructed edges."""
        return self.n_edges**2 / self.n_possible_edges

    def expected_precision(self, model: str = "directed") -> float:
        """Expected precision for a random graph with fixed n_edges."""
        self._validate_model(model)
        self._require_positive_edges()

        return self.n_edges / self.n_possible_edges

    def expected_recall(self, model: str = "directed") -> float:
        """Expected recall for a random graph with fixed n_edges."""
        return self.expected_precision(model)

    def expected_f1(self, model: str = "directed") -> float:
        """Expected F1 for a random graph with fixed n_edges."""
        return self.expected_precision(model)

    # ---------------------------------------------------------
    # Adjacency matrix reconstruction
    # ---------------------------------------------------------

    def expected_relative_frobenius_error_adj(
        self,
        model: str = "directed",
        n_permutations: int = 1000,
    ) -> float:
        """
        Expected relative Frobenius error of binary adjacency matrices.

        directed:
            Exact expectation using a hypergeometric distribution.

        dag:
            Monte Carlo estimate over random topological orderings,
            analytically integrating the edge selection conditional
            on each ordering.
        """
        self._validate_model(model)
        self._require_positive_edges()

        if model == "directed":
            M = self.n_possible_edges
            m = self.n_edges

            lower = max(0, 2 * m - M)
            upper = m

            values = np.arange(lower, upper + 1)
            probabilities = hypergeom.pmf(values, M, m, m)
            errors = np.sqrt(2.0 * (1.0 - values / m))

            return float(np.dot(probabilities, errors))

        if n_permutations < 1:
            raise ValueError("n_permutations must be positive.")

        L = self.n_dag_possible_edges
        m = self.n_edges

        # Extract reference edges from the adjacency matrix.
        rows, cols = np.where(self.reference_adj_matrix)
        errors = []

        for _ in range(n_permutations):
            # Generate random topological ordering.
            ordering = self.rng.permutation(self.n_nodes)

            ranks = np.empty(self.n_nodes, dtype=int)
            ranks[ordering] = np.arange(self.n_nodes)

            # Count reference edges compatible with this ordering.
            q = np.count_nonzero(ranks[rows] < ranks[cols])

            # Conditional distribution of true positives.
            lower = max(0, m - (L - q))
            upper = min(q, m)

            tp_values = np.arange(lower, upper + 1)
            probabilities = hypergeom.pmf(tp_values, L, q, m)
            conditional_errors = np.sqrt(
                2.0 * (1.0 - tp_values / m)
            )
            errors.append(
                float(np.dot(probabilities, conditional_errors))
            )

        return float(np.mean(errors))

    # ---------------------------------------------------------
    # Similarity matrix evaluation: random scores
    # ---------------------------------------------------------

    def expected_auc_roc(self) -> float:
        """
        Expected ROC-AUC for continuous random scores
        independent of the ground-truth labels.
        """
        self._require_positive_edges()

        if self.n_edges == self.n_possible_edges:
            raise ValueError(
                "AUC is undefined without negative samples."
            )

        return 0.5

    def expected_average_precision(self) -> float:
        """
        Exact expected Average Precision for a uniformly
        random ranking of the candidate edges.
        """
        self._require_positive_edges()

        N = self.n_possible_edges
        m = self.n_edges

        if m == N:
            return 1.0

        harmonic_number = math.fsum(
            1.0 / k for k in range(1, N + 1)
        )

        return harmonic_number / N + (m - 1) / (N - 1) * (1.0 - harmonic_number / N)

    def get_all_metrics(
        self,
        model: str,
        n_permutations: int = 1000,
    ) -> Dict[str, float]:
        """
        Calculates all available random graph baseline metrics.

        Returns:
            A dictionary containing the expected metric values
            for each supported random graph model.
        """
        return {
            "edge_classification_precision": self.expected_precision(model),
            "edge_classification_recall": self.expected_recall(model),
            "edge_classification_f1_score": self.expected_f1(model),
            "relative_frobenius_error_adj": self.expected_relative_frobenius_error_adj(model=model, n_permutations=n_permutations),
            "auc_roc_sim": self.expected_auc_roc(),
            "average_precision_sim": self.expected_average_precision(),
        }
