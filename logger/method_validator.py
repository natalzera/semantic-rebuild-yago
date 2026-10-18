import torch
import networkx as nx
from utils import KnowledgeGraph


class MethodValidator:
    def __init__(
        self,
        orig_graph: KnowledgeGraph,
        mask: torch.Tensor,
        log_path: str,
    ):
        self.orig_graph = orig_graph
        self.mask = mask
        self.log_path = log_path

    def _log(self, message: str) -> None:
        with open(self.log_path, "a", encoding="utf-8") as log_file:
            log_file.write(message + "\n")

    def add_title_line(self, title: str) -> None:
        self._log(f"[{title}]")

    def check_mask_covers_true_edges(self) -> None:
        """Check whether the mask covers every true edge and log the result."""
        A = torch.as_tensor(
            self.orig_graph.get_adjacency_matrix(),
            device=self.mask.device,
        ).bool()

        covered = (A & self.mask).sum().item()
        total = A.sum().item()

        self._log(
            f"[mask check] {covered}/{total} true edges are inside the mask"
        )

        assert covered == total, "mask excludes true edges -> recall is capped"

    def error_breakdown(self, edge_indices: torch.Tensor) -> None:
        """Classify predicted edges by error type and append the counts to the log."""
        nodes = self.orig_graph.get_node_list()
        G_true = self.orig_graph.get_nx_graph()  # assumed child -> parent
        closure = nx.transitive_closure(G_true)

        counts = {
            "correct": 0,
            "ancestor": 0,
            "reversed": 0,
            "sibling": 0,
            "other": 0,
        }

        for i, j in edge_indices.cpu().tolist():
            c, p = nodes[i], nodes[j]

            if G_true.has_edge(c, p):
                counts["correct"] += 1
            elif closure.has_edge(c, p):
                counts["ancestor"] += 1
            elif closure.has_edge(p, c):
                counts["reversed"] += 1
            elif set(G_true.successors(c)) & set(G_true.successors(p)):
                counts["sibling"] += 1
            else:
                counts["other"] += 1

        self._log("[error breakdown]")
        for category, count in counts.items():
            self._log(f"{category}: {count}")
