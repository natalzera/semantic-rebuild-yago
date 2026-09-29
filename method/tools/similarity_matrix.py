"""## TODO
- na construção da matriz de similaridade, considerar a label e descrição do nó (salvos no arquivo json)
"""
"""OBS: acabei de perceber que temos um similarity_matrix para cada edge_label. No meu caso é só um, mas se atentar a isso depois quando eu tiver mais opções de predicados"""

import torch
from sentence_transformers import SentenceTransformer
from utils import KnowledgeGraph

class NodeSimilarityMapper:
    def __init__(self, graph: KnowledgeGraph, model: SentenceTransformer):
        self.model = model
        self.graph = graph
        self.nodes_label = graph.get_nodes_label()

    def _get_nodes_label_embedding(self):
        return self.model.encode(self.nodes_label)

    def _get_nodes_document_embedding(self):
        return self.model.encode_document(self.nodes_label)

    def _get_nodes_query_embedding(self, query: str, prompt: str = None):
        queried_nodes = [f"{label} {query}" for label in self.nodes_label]
        return self.model.encode_query(queried_nodes, prompt=prompt)

    # Método 1
    def get_simple_similarity_matrix(self) -> torch.Tensor:
        '''
        Gera a matriz de similaridade entre os nós considerando embeddings simples
        das labels dos nós. Futuramente pode ser considerado descrições e predicados
        '''
        label_embeddings = self._get_nodes_label_embedding()
        return self.model.similarity(label_embeddings, label_embeddings)

    # Método 2
    def get_query_similarity_matrix(self, query: str = "is a subclass of", prompt: str = None) -> torch.Tensor:
        '''
        Gera a matriz de similaridade entre os nós considerando os embeddings de:
        - query: f"{predicado} {label do nó}"
        - document: f"{label do nó}"
        Futuramente ela pode considerar alguma descrição do nó na query e/ou document

        OBS: para grafos com predicados diversos (não só subclass of), acredito que teria que considerar
        todos os predicados possíveis de cada nó para gerar várias queries por nó (uma por possível aresta)
        '''
        docs = self._get_nodes_document_embedding()
        queries = self._get_nodes_query_embedding(query, prompt)
        # matrix[i][j] significa "i subclass of j"
        return self.model.similarity(queries, docs)
