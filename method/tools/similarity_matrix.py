"""OBS: acabei de perceber que temos um similarity_matrix para cada edge_label. No meu caso é só um, mas se atentar a isso depois quando eu tiver mais opções de predicados"""

import torch
from typing import Dict, Optional
from sentence_transformers import SentenceTransformer, SimilarityFunction
from utils import KnowledgeGraph, URIMapper

class NodeSimilarityMapper:
    def _get_node_label(self, node: str) -> str:
        node_name = URIMapper.get_local_name_from_uri(node)
        node_label = self.nodes_info[node_name]["label"] if node_name in self.nodes_info else None
        if node_label is None:
            return URIMapper.uri_to_label(node)
        return node_label

    def _get_node_description(self, node: str) -> str:
        node_name = URIMapper.get_local_name_from_uri(node)
        node_description = self.nodes_info[node_name]["description"] if node_name in self.nodes_info else None
        if node_description is None:
            return self._get_node_label(node)
        return node_description

    def __init__(self, graph: KnowledgeGraph, model: SentenceTransformer, nodes_info: Dict[str, Dict[str, Optional[str]]]):
        self.model = model
        self.model.similarity_fn_name = SimilarityFunction.COSINE # asseguro que a similaridade calculada sobre as embeddings será a do cosseno
        self.nodes_info = nodes_info
        self.nodes_label = [self._get_node_label(node_uri) for node_uri in graph.get_node_list()]
        self.nodes_description = [self._get_node_description(node_uri) for node_uri in graph.get_node_list()]

    def _get_nodes_label_embedding(self, predicate: str = None):
        predicated_nodes = [
            f"{predicate} {label} ({description})".strip()
            for label, description in zip(self.nodes_label, self.nodes_description)
        ]
        return self.model.encode(predicated_nodes)

    def _get_nodes_label_description_text(self):
        return [
            f"{label} ({description})".strip()
            for label, description in zip(self.nodes_label, self.nodes_description)
        ]

    def _get_nodes_query_embedding(self, query: str, prompt: str = None):
        queried_nodes = self._get_nodes_label_description_text()

        relation_prompt = (
            f"Given a source entity, retrieve target entities "
            f"that satisfy the relation '{query}'. "
            f"Represent the source entity as a query for this relation. "
        )

        if prompt is not None:
            relation_prompt = prompt + relation_prompt

        return self.model.encode_query(
            queried_nodes,
            prompt=relation_prompt,
        )

    def _get_nodes_description_embeddings(self):
        return self.model.encode(self._get_nodes_label_description_text())

    def _get_nodes_document_embedding(self):
        return self.model.encode_document(self._get_nodes_label_description_text())

    # Método 1
    def get_simple_similarity_matrix(self, predicate: str = "subclass of") -> torch.Tensor:
        """
        Gera a matriz de similaridade entre os nós considerando embeddings simples
        das labels dos nós
        """
        labels_embeddings = self._get_nodes_label_embedding(predicate)
        description_embeddings = self._get_nodes_description_embeddings()
        return self.model.similarity(labels_embeddings, description_embeddings)

    # Método 2
    def get_query_similarity_matrix(self, query: str = "is a subclass of", prompt: str = None) -> torch.Tensor:
        """
        Gera a matriz de similaridade entre os nós considerando os embeddings de:
        - query: f"{label do nó} ({descrição do nó})", prompt: solicitando achar a entidade que mais satisfaz a relação {query}
        - document: f"{label do nó} ({descrição do nó})"

        OBS: para grafos com predicados diversos (não só subclass of), acredito que teria que considerar
        todos os predicados possíveis de cada nó para gerar várias queries por nó (uma por possível aresta)
        """
        docs = self._get_nodes_document_embedding()
        queries = self._get_nodes_query_embedding(query, prompt)
        # matrix[i][j] significa "i subclass of j"
        return self.model.similarity(queries, docs)
