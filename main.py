"""
# Processamento do dataset YAGO 4.5 (última release consolidada)

## Fontes utilizadas
- [Site oficial YAGO 4.5](https://yago-knowledge.org/downloads/yago-4-5): Possui arquivos dos fatos misturados com a taxonomia e o schemas (yago-4.5.0.1-tiny.ttl, yago-4.5.0.1.ttl, yago-4.5.0.2-tiny.ttl, yago-4.5.0.2.ttl) e labels e descrições sobre as entidades (yago-entities.jsonl);

- [Repositório oficial YAGO 4.5](https://github.com/yago-naga/yago-4.5/tree/main): Possui o código utilizado para gerar os dados a partir de estruturas definidas pelos desenvolvedores do projeto juntamente com dados da Wikidata. Utilizei o repositório para gerar o arquivo do schema da base (yago-schema.ttl);

- [Repositório YAGO 4.5 no Hugging face, por wikipunk](https://huggingface.co/datasets/wikipunk/yago45en): Dados do dataset YAGO 4.5 filtrados para a linuga inglesa, processados e disponibilizados pelo usuário. Utilizei apenas o arquivo de taxonomia do dataset que estava separado (yago-taxonomy.ttl) para utilizar junto com meu schema obtido (eu poderia ter gerado o arquivo pelos códigos do repositório igual fiz com o schema, mas para isso eu precisaria de dados da wikidata extraídos por mim).

O esquema de pastas para salvar os dados do grafo está sendo:


    proc_yago45/                                        - pasta de dados processados / intermediários
        descriptions.json                               - mapper dos nós para label e descrição
        uri_to_namespaces.json                          - mapper dos namespaces
        namespaces_to_uri.json                          - mapper dos namespaces
        graph_to_sim_matrix.json                        - mapper de todas matrizes de similaridade por grafo
        graph_to_reconstructed.json                     - mapper de todas as reconstruções por matriz de similaridade e por grafo
        <graph_name>/                                               - uma pasta por grafo subamostrado
            <graph_name>.graphml                                    - do grafo original
            <graph_name>.pkl                                        - do grafo original
            sim_matrix_<model_name>_<graph_name>.pt                 - matriz de similaridade do grafo segundo o modelo definido
            rec_graph_<model_name>_<graph_name>_<criteria>.graphml  - do grafo reconstruído sobre uma matriz de similaridade e um critério
            rec_graph_<model_name>_<graph_name>_<criteria>.pkl      - do grafo reconstruído sobre uma matriz de similaridade e um critério
"""
