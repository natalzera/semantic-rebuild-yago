# semantic-rebuild-yago

Projeto de Web Semântica e IA para investigar a capacidade de modelos de linguagem de *embeddings* em preservar, em suas representações vetoriais, as relações hierárquicas da taxonomia do [YAGO 4.5](https://yago-knowledge.org/).

A ideia é reconstruir a taxonomia (relações `rdfs:subClassOf`) **exclusivamente a partir dos *embeddings* dos nós**, sem acessar as arestas originais durante a reconstrução. O projeto extrai subgrafos da taxonomia, gera *embeddings* das classes (a partir de rótulos e descrições) com modelos pré-treinados, calcula a similaridade entre os nós e seleciona as arestas por diferentes critérios de reconstrução (limiar por média e desvio, Bernoulli, volume do grafo, F1 máximo, top-k e arborescência máxima). Por fim, compara o grafo reconstruído com o original usando métricas como Precisão Média, F1-Score e erro de Frobenius relativo.

## Pipeline

O ponto de entrada é o `main.py`, que executa três etapas em sequência:

| Etapa | Módulo | O que faz |
|---|---|---|
| `preprocess` | `preprocess/` | Lê o schema e a taxonomia, extrai os subgrafos e obtém rótulos e descrições dos nós |
| `method` | `method/` | Gera os *embeddings*, calcula as matrizes de similaridade e reconstrói os grafos |
| `metrics` | `metrics/` | Calcula as métricas comparando os grafos originais e reconstruídos |

Cada etapa salva seus dados intermediários na pasta indicada em `--proc-folder`, então é possível executar etapas separadas com `--stages`. As etapas puladas leem suas entradas do disco.

Os subgrafos são gerados por duas estratégias de subamostragem:

- **Expansão a partir de um nó** (`--root-nodes`): percorre os descendentes de cada nó informado até as folhas.
- **Folhas aleatórias** (`--n-random-leaves`): sorteia *n* folhas e sobe pelos ancestrais até a raiz.

O parâmetro `--leaf-padding` descarta níveis próximos às folhas, evitando classes excessivamente específicas.

## Dados de entrada

Coloque os arquivos da base em `data/yago45/`:

- `yago-schema.ttl`: schema do YAGO 4.5 (classes base e propriedades), gerado com o [código oficial](https://github.com/yago-naga/yago-4.5).
- `yago-taxonomy.ttl`: taxonomia do YAGO 4.5, disponível no [dataset `wikipunk/yago45en`](https://huggingface.co/datasets/wikipunk/yago45en) do Hugging Face.

Estrutura de pastas usada pelo projeto`:`

```
data/
├── yago45/        # entrada: schema e taxonomia (.ttl)
├── proc_data/     # dados intermediários: grafos, matrizes de similaridade, mapeamentos
└── results/       # resultados: métricas, configuração e log de cada execução
```

## Como executar (ambiente comum)

### 1. Requisitos

- Python 3.10 ou superior
- GPU com CUDA (recomendado, principalmente para modelos grandes como o Qwen3-Embedding-8B). Sem GPU, o código usa a CPU.
- Acesso à internet: as descrições dos nós são obtidas online e os modelos são baixados do Hugging Face.

### 2. Instalação

```bash
git clone https://github.com/natalzera/semantic-rebuild-yago.git
cd semantic-rebuild-yago

python -m venv .venv
source .venv/bin/activate

# Instale o PyTorch conforme a sua versão de CUDA: https://pytorch.org/get-started/locally/
pip install torch
pip install "sentence-transformers>=5.0" networkx numpy matplotlib python-slugify rdflib requests
```

Alternativamente, use o `Dockerfile` do repositório, que já inclui as dependências (imagem base `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`):

```bash
docker build -t semantic-rebuild:latest .
docker run --rm --gpus all -v "$(pwd)":/workspace -w /workspace semantic-rebuild:latest python main.py --help
```

### 3. Execução

Exemplo com um modelo pequeno, para testar o pipeline completo:

```bash
python main.py \
  --proc-folder ./data/proc_data \
  --results-folder ./data/results \
  --root-nodes http://yago-knowledge.org/resource/Disease \
  --n-random-leaves 50 \
  --leaf-padding 9 \
  --models Qwen/Qwen3-Embedding-0.6B \
  --transform-tau 0.05 \
  --criteria '{"topk": [{"k": 2, "extra_ratio": 0.0}], "volume": [{}]}'
```

Principais argumentos (veja todos com `python main.py --help`):

| Argumento | Descrição |
|---|---|
| `--root-nodes` | URIs dos nós raiz cujos descendentes formam subgrafos (estratégia de expansão) |
| `--n-random-leaves` | Tamanhos dos subgrafos gerados a partir de folhas aleatórias |
| `--leaf-padding` | Níveis hierárquicos próximos às folhas a serem descartados |
| `--models` | Modelos do SentenceTransformers/Hugging Face usados como *encoders* |
| `--models-kwargs` | Lista JSON com os parâmetros de cada modelo (dispositivo, tipo de codificação etc.) |
| `--transform-tau` | Temperatura da transformação log-softmax das matrizes de similaridade |
| `--criteria` | Dicionário JSON com os critérios de reconstrução e seus hiperparâmetros |
| `--stages` | Etapas a executar (`preprocess`, `method`, `metrics`) |
| `--run-name` | Nome da execução, usado nos arquivos de resultado |

Para executar só uma etapa usando dados já salvos em disco, por exemplo recalcular as métricas:

```bash
python main.py --stages metrics --run-name minha_execucao \
  --proc-folder ./data/proc_data --results-folder ./data/results \
  --root-nodes http://yago-knowledge.org/resource/Disease --n-random-leaves 50 --transform-tau 0.05
```

Os argumentos obrigatórios (`--root-nodes`, `--n-random-leaves` e `--transform-tau`) precisam ser informados mesmo ao pular etapas.

### 4. Saídas

Ao final, em `data/results/` ficam:

- `<run_name>.json`: métricas de cada grafo reconstruído
- `<run_name>_config.json`: configuração completa da execução (para reprodutibilidade)
- `<run_name>_log.txt`: log da etapa do método

Os grafos originais e reconstruídos (`.graphml` e `.pkl`) e as matrizes de similaridade (`.pt`) ficam em `data/proc_data/`.

## Execução no supercomputador Arandu (USP)

O arquivo `run.sh` **não é um script de uso geral**: ele foi escrito para submeter o projeto como um job do Slurm no supercomputador **Arandu**, da USP. Ele:

- reserva recursos pelo Slurm (partição `arandu`, 1 nó, 8 tarefas e 3 GPUs);
- copia o projeto para uma pasta de trabalho temporária no Arandu (`/output/...`);
- constrói a imagem Docker a partir do `Dockerfile` e executa o `main.py` dentro de um contêiner, com um modelo em cada GPU e cache do Hugging Face persistente;
- ao final (com sucesso ou falha), copia os resultados de volta para `data/proc_data/` e `data/results/` e remove a pasta temporária para liberar espaço.

Para usar, ajuste no início do `run.sh` as variáveis `SRC_DIR`, `WORK_DIR` e `HF_CACHE` para os seus caminhos e submeta o job:

```bash
sbatch run.sh
```

Os modelos, subgrafos, temperatura e critérios da execução definitiva também estão definidos nesse script, então qualquer alteração de configuração deve ser feita nele. Em outros ambientes, use a execução descrita na seção anterior.

## Licença

Distribuído sob a licença MIT. Veja o arquivo [LICENSE](LICENSE).