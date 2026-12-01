# Treino, versionamento e inferência no Modal

Esta POC mostra como um projeto criado a partir do `aurea-ds-project-template` treina, versiona e serve modelos no [Modal](https://modal.com), com cada artefato ligado ao commit que o gerou. O modelo é o exemplo de churn do template, treinado com dados sintéticos.

O código do modelo (`data.py`, `features.py`, `model.py` e `pipelines/`) **não sabe que o Modal existe**. O Modal chama `python -m churn_poc.pipelines.train` e `python -m churn_poc.pipelines.predict` num subprocesso, com as variáveis `RAW_FILE`, `MODELS_DIR`, `REPORTS_DIR` e `DATA_DIR` apontando para os volumes. É exatamente o que o `ds_check` faz no CI.

## O fluxo

```mermaid
flowchart LR
  A[Branch: make modal-train] -->|amostra 20%| R[(poc-runs<br/>runs/user/model/hora-sha)]
  B[Merge na main] -->|train.yml: deploy + spawn| M[(poc-artifacts<br/>models/model/data-sha)]
  M -->|release.yml: tag model/vN| I1[app churn-infer-v1]
  M --> I2[app churn-infer-v2]
  C[Container cliente<br/>só o pacote modal + token] -->|chama pelo nome| I1
  C --> I2
  D[(poc-datasets)] --> A
  D --> B
```

| Etapa | Quem dispara | Onde grava | Comando |
|---|---|---|---|
| Dataset | cientista | `poc-datasets:datasets/<dataset_id>/` | `make dataset` + `modal volume put` |
| Experimento | cientista, de qualquer branch | `poc-runs:runs/<user>/<model>/<hora>-<sha7>/` | `make modal-train` |
| Treino oficial | merge na `main` que mude `src/`, `mlops.yaml`, `pyproject.toml` ou `uv.lock` | `poc-artifacts:models/<model>/<AAAAMMDD>-<sha7>/` | automático (`train.yml`) |
| Release | pessoa, depois de ler as métricas | tag `<model>/vN` + app `<model>-infer-vN` | `gh workflow run release -f version=... -f label=vN` |
| Predição | qualquer processo com token | `poc-io:outputs/<release>/<pedido>/` | `client/` ou `make modal-predict` |

**Modo da rodada.** Uma rodada é **oficial** só quando as três condições valem: está no GitHub Actions, na `main`, e o código não tem mudanças sem commit. Em qualquer outro caso é **experimento**: usa amostra e máquina menores e grava em `poc-runs`. O laptop com a `main` em checkout também é experimento.

**O que cada versão guarda** em `models/<model>/<versão>/`:

| Arquivo | Conteúdo |
|---|---|
| `model.joblib`, `metrics.json` | Saída do pipeline do template |
| `metadata.json` | SHA, ref, `dirty`, hash do `uv.lock`, dataset, usuário, máquina pedida, GPUs visíveis, id da chamada no Modal, linhas usadas e métricas |
| `input_columns.json` | Colunas brutas que o modelo exige. São descobertas tirando uma coluna por vez, sem lista mantida à mão |
| `status.json` | `running`, `succeeded` ou `failed`, com o erro |
| `vN.release.json` | Quando e com qual app a versão foi liberada |

**Rastreabilidade de uma predição:** `prediction_record.json` → release e versão → `metadata.json` → SHA → tag `<model>/vN`.

## Configuração (`mlops.yaml`)

```yaml
model: churn
dataset_id: synth-2026-12-a
volumes: {datasets: poc-datasets, runs: poc-runs, artifacts: poc-artifacts, io: poc-io}
resources:
  experiment: {cpu: 1, gpu: null, timeout_min: 15, sample_frac: 0.2}
  official: {cpu: 2, gpu: null, timeout_min: 30}
  inference: {cpu: 1, gpu: null, timeout_min: 10}
```

Algumas coisas ficam fora do `mlops.yaml` de propósito:
- **A versão**: é derivada do commit.
- **O modo**: vem de onde a rodada foi disparada.
- **A máquina**: cada modo tem a sua função (`train_experiment` e `train_official`), com `cpu`, `gpu` e `timeout` do `mlops.yaml` declarados no decorador no momento do deploy. Assim o dashboard do Modal mostra a máquina verdadeira (ver aprendizado 7).

## Resultado da POC (30/11/2026, workspace pessoal `bcv-10234`)

| Passo | Evidência |
|---|---|
| Experimento de branch | `runs/brunovieira/churn/20261130T214431Z-650ed61`, 4.000 linhas, ROC AUC 0,62, `dirty=false` |
| Treino pelo merge | PR #1 → `models/churn/20261130-d1c9109`, 20.000 linhas. O job do Actions terminou em cerca de 1 min, sem esperar o treino |
| Release v1 | Tag `churn/v1` → `8dd4e43`, app `churn-infer-v1` (versão `20261130-8dd4e43`) |
| v2 ao lado | PR #5 (usa `support_tickets`) → `20261130-fdc73d8`, ROC AUC 0,70, tag `churn/v2`, app `churn-infer-v2` |
| Container cliente | `client-smoke` no Actions:<br/>• v1 sem a coluna nova: 300 predições<br/>• v2 com a coluna: 300 predições<br/>• v2 sem a coluna: recusada com `InputSchemaError` |
| Versão antiga de volta | `modal app stop churn-infer-v1`, depois `release.yml` de novo a partir da tag. Predições idênticas (md5 `2d91ca3b…` antes e depois) |
| GPU pelo YAML | No workspace pessoal o Modal recusa GPU sem forma de pagamento. Testado no workspace do time (`predicao1`) com um app temporário: a mesma função chamada com `with_options(gpu="T4")` enxergou `GPU 0: Tesla T4`, e sem GPU não enxergou nenhuma. Na POC, o `visible_gpus` do `metadata.json` registra a GPU recebida |
| CI do template | `make ci` verde em todos os PRs (43 testes, deptry, contrato do pipeline) |

### O que aprendemos

1. **O release usa o código da tag.** Um bug no código de inferência de um commit não se remenda: é preciso uma versão nova. Aconteceu no primeiro release, PR #3.
2. **A tag de deploy do Modal não aceita `/`.** A tag do git é `churn/v1`, mas no Modal a etiqueta é `v1-<sha7>` (PR #2).
3. **Na imagem do Modal, `add_local_*` precisa ser o último passo.** Variáveis de ambiente por release entram antes, via `build_image(env)`.
4. **O `spawn` num app implantado continua depois que o CI sai**, então o limite de 6 horas dos jobs do GitHub não pesa.
5. **Um token pessoal basta para o CI.** Service users e ambientes restritos (plano Team) não são necessários para começar.
6. **`os.cpu_count()` dentro do container mostra os núcleos da máquina física**, não os reservados para o container. Não registre esse número.
7. **O dashboard do Modal mostra a máquina do decorador.** Uma função declarada sem GPU e chamada com `with_options(gpu="T4")` usa a T4 de verdade (`nvidia-smi` e `torch.cuda` confirmam), mas o painel continua exibindo "CPU". Com `@app.function(gpu="T4")` o painel mostra "T4 GPU". Por isso a POC tem uma função por modo, com a máquina no decorador, em vez de uma função única com `with_options`.

## Para levar à empresa

- **Workspace `predicao1`** (você é Member): crie os volumes e use o mesmo ambiente `main`. Não precisa pedir nada ao Owner do Modal.
- **GitHub**: um admin do repositório precisa:
  - cadastrar `MODAL_TOKEN_ID` e `MODAL_TOKEN_SECRET`;
  - permitir que o workflow peça `contents: write`, para criar tags;
  - opcionalmente, criar um ruleset que proteja as tags `*/v*`.
- **Dados reais**: o dataset é montado e enviado à mão para `datasets/<dataset_id>/`, com o manifesto. Ele nunca é editado; dado novo ganha outro id.
- **Modelos grandes (oracle, mmBERT)**:
  - GPU H100 no `mlops.yaml`;
  - checkpoint e `retries`, porque o Modal limita cada tentativa a 24 horas.
- **`uv_sync` com o torch do índice cu128: testado no `predicao1`.** A imagem foi montada do `pyproject.toml` e do `uv.lock` reais do `event_prediction` (extra `training`). Instalou `torch 2.10.0+cu128` (CUDA 12.8) e `transformers 5.0.0`. Numa T4, `cuda_available` deu `true` e o `jhu-clsp/mmBERT-base` rodou uma passada na GPU (`cuda:0`, 1,2 GB). Portanto a imagem do oracle pode sair do `uv.lock`, sem `pip_install` com versões fixadas à mão.
  - **Cuidado:** não devolva objetos do torch (por exemplo `torch.__version__`) de uma função remota para um cliente sem torch. Converta para `str` antes, porque a desserialização falha.
- **Cuidados com volumes**:
  - não têm backup nem versionamento, e apagar é irreversível;
  - a última escrita vence;
  - volumes v1 têm limite de 500 mil arquivos.

### Propostas para o template

1. Trazer `src/<pacote>/mlops/`, `src/<pacote>/modal_apps/`, `mlops.yaml` e `client/` como módulo opcional.
2. Trazer `train.yml`, `release.yml` e `client-smoke.yml`, ativados só quando o `mlops.yaml` existir. Hoje a regra do template diz que `.github/workflows/` não muda por projeto.
3. Atalhos `make dataset`, `make modal-train` e `make modal-predict`, e as variáveis `MODAL_PROFILE` e `MODAL_ENVIRONMENT` no `.env.example`.
4. Nenhuma mudança nos `pipelines/`: a chamada por subprocesso com variáveis de ambiente funcionou sem tocar neles.
