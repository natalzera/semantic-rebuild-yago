## TODO geral de desenvolvimento
- [x] Preencher os main de cada módulo com a lógica que fiz no colab para as ações definitivas de pré-processamento, aplicação do método e métricas
- [x] Organizar cada lógica das main dos módulos em funções (para permitir parâmetros e também chamar na main do programa)
  - [x] Deixar todos os métodos com a possibilidade de receber o dado ou o caminho para ler
- [x] Escrever a lógica do main principal integrando as chamadas dos métodos dos main de cada módulo em pipeline
- [x] Escrever os script shell e dockerfile para rodar o programa no Arandu
- [x] Fazer um teste simples pra ver se não escrevi nada de errado
- [x] Resolver os TODOS dos módulos
  - [x] testar se nova abordagem de construir as triplas em batches no build_graph funcionou no reconstructor
  - [x] na construção da matriz de similaridade, considerar a label e descrição do nó (do description.json ou o dado da var)
  - [x] na construção da matriz de similaridade, explorar o método 1 simples também (possibilitar seu uso e considerar dados de descrição nele também)
- [x] Execução definitiva com dados reais
  - [x] Testar o tempo de execução para subamostras de 5 mil nós
  - [x] Escolher modelos e args para a execução dos métodos
  - [x] Escolher ramos para base do método (uns 10 no total, 5 de cada método de subamostragem)
  - [x] Verificar se os dados intermediários estão corretos (labels, descriptions, etc)
  - [ ] Estudar forma de se utilizar 2 GPUs na execução do arandu, para otimizar o processo
- [ ] Ver se consigo aplicar o JEV como modelo no projeto

## Ciclo de testes e refinamento do projeto
- [ ] Ajustes na leitura e pré-processamento
  - [ ] Etapa de download do schema e taxonomy direto da base oficial (talvez fique em outro projeto e eu pegue somente o .ttl final, ou deixo como step aqui e configuro por flag para ele executar ou não igual os outros steps)
  - [x] Add parâmetro de profundidade máxima nos dois algs de subsample pra evitar classes muito específicas (deixar como flag -k de execução)
- [ ] Ajustes no método
  - [x] Adicionar geração de arquivos de logging e checagem na pasta de resultados (_check_mask_covers_true_edges e error_breakdown de métricas por enquanto)
  - [ ] Adicionar sim matrix transforms (para normalizar valores e evidenciar candidatos de arestas). Provavelmente vai ser outro fator de comparação (junto com models/sim matrix e criteria)
  - [ ] Adicionar _edge_mask_by_topk e _edge_mask_by_arborescence como novas criteria
- [ ] Organizar o output da execução
  - [x] Coletar infos básicas dos nós de input e reconstruídos (arestas, grau, etc) para mandar no output também
  - [ ] Criar scripts de plots com os dados retornados (acho que ficará em outro projeto ou um módulo inativo aqui)
