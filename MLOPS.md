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

## Mudanças de dados e de features: o que cada caso muda no fluxo

Toda mudança de modelo vira uma versão nova pelo mesmo caminho: branch, experimento, PR, merge (treino oficial) e release. O que varia é **quais arquivos mudam** e **se quem chama a inferência precisa mudar junto**.

| Caso | Exemplo | Dataset | O que muda no código | Quem chama a inferência |
|---|---|---|---|---|
| **A. Mais dados, mesmas colunas** | Chegaram mais clientes | `dataset_id` novo | Só o `dataset_id` no `mlops.yaml` | Nada muda |
| **B. Feature derivada de colunas existentes** | `many_tickets = support_tickets >= 3` | Não muda | `features.py`, `model.py`, testes | Nada muda |
| **C. Coluna bruta nova** | `monthly_logins`, vinda de outra fonte | `dataset_id` novo, com a coluna | Extração ou gerador, `features.py`, `model.py`, **`tests/fixtures/sample_raw.csv`**, testes, `dataset_id` | **Precisa mandar a coluna** para a versão nova |
| **D. Coluna deixa de ser usada** | O modelo não usa mais `plan` | Opcional | `features.py`, `model.py`, testes | A versão nova não exige mais a coluna |
| **E. Metodologia de modelagem** | RandomForest para XGBoost, split temporal, outro alvo | Só se o alvo mudar | `model.py`; às vezes `evaluate.py`, `config.py`, `pyproject.toml` e `uv.lock` | Entrada igual; **a escala do score pode mudar** |

### Regra principal: feature engineering mora no `features.py`

Toda feature é calculada a partir das **colunas brutas** dentro de `build_features`. O treino e a inferência rodam esse mesmo código: o app de inferência recebe dados brutos e aplica o `features.py` da sua própria tag.

**Não grave features já calculadas no dataset.** Se `many_tickets` for calculada só na montagem do CSV, o treino funciona, mas a inferência recebe dados brutos e não tem como calculá-la. O resultado é um erro de colunas ou, pior, um modelo que em produção vê dados diferentes dos que viu no treino. Transformações que aprendem com os dados (scaler, encoder, imputer) ficam no `Pipeline` do `model.py`, como o template já determina.

### Caso C, passo a passo (coluna bruta nova)

1. **Dataset:** gere ou extraia o dataset com a coluna nova num `dataset_id` **novo** e envie com `modal volume put`. Nunca edite um dataset já enviado.
2. **`mlops.yaml`:** aponte `dataset_id` para o novo.
3. **`features.py` e `model.py`:** use a coluna. Se ela entra direto no modelo, acrescente-a a `NUMERIC` ou `CATEGORICAL`.
4. **Amostra do template:** acrescente a coluna em `tests/fixtures/sample_raw.csv`, com valores plausíveis gerados com `CONFIG.seed`. O `ds_check` do CI treina e prediz com essa amostra; sem a coluna, o job `conformance` falha.
5. **Testes:** um teste para cada feature nova em `tests/test_features.py`. Se houver um teste de colunas exigidas, atualize a lista esperada.
6. **Experimento, PR, merge e release**, como sempre.

O fluxo cuida sozinho do resto:

- **Colunas exigidas:** o `input_columns.json` da versão nova passa a listar a coluna. Ele é descoberto removendo uma coluna por vez, não mantido à mão.
- **Entrada antiga:** chamar a versão nova sem a coluna dá `InputSchemaError: ... faltam ['monthly_logins']`, antes de qualquer predição.
- **Versões anteriores:** continuam aceitando a entrada antiga, porque cada app roda o código da sua tag. Colunas a mais na entrada são ignoradas.

Na prática, quem consome passa a mandar a coluna nova e troca o rótulo da release (`v2` para `v3`). As duas versões ficam no ar durante a migração.

### Caso E: mudança de metodologia de modelagem

Cabe aqui tudo que muda **como** o modelo aprende, e não com quais dados:
- **algoritmo**;
- **pré-processamento** no `Pipeline`: imputação, encoding, balanceamento;
- **hiperparâmetros**;
- **validação**: split aleatório para temporal, validação cruzada;
- **métrica, calibração e limiar**;
- **definição do alvo**.

O fluxo é o mesmo, com sete pontos de atenção:

1. **Dependência nova** (`uv add xgboost`) muda o `pyproject.toml` e o `uv.lock`. A imagem da versão nova é remontada, o hash do `uv.lock` no `metadata.json` muda e o `train.yml` dispara. As versões já liberadas não são afetadas: cada uma roda a imagem montada a partir da sua tag.
2. **A saída muda de significado.** Outro algoritmo produz scores com outra escala e outra calibração. Um limiar de decisão escolhido em cima da versão anterior deixa de valer. A entrada continua igual (o `input_columns.json` confirma), mas quem consome precisa ser avisado antes da release.
3. **Compare uma mudança de cada vez.** Se o algoritmo, o split e o dataset mudam no mesmo PR, não dá para saber o que melhorou ou piorou. Mudanças em `evaluate.py` ou no split tornam as métricas incomparáveis com as da versão anterior. Para comparar duas versões, avalie as duas no **mesmo** conjunto de teste.
4. **Reprodutibilidade.** O `ds_check` treina duas vezes e exige métricas idênticas. O algoritmo novo precisa receber `random_state=CONFIG.seed`. Treinos em GPU podem não ser determinísticos e quebrar essa verificação.
5. **Máquina.** Uma metodologia mais pesada pode pedir GPU ou mais tempo: ajuste `resources` no `mlops.yaml`. O limite é de 24 h por tentativa.
6. **Formato do modelo.** Os pipelines do template salvam e carregam com `joblib`. Isso funciona para qualquer modelo com a interface do scikit-learn, como XGBoost e LightGBM nas versões sklearn. Um modelo em PyTorch puro não cabe nos pipelines atuais, que o template não permite editar. Esse é um limite do template, e um modelo como o oracle vai precisar de um contrato próprio de treino e predição.
7. **Definição do alvo.** Se o alvo é calculado na montagem do dataset, mudá-lo é também um caso A ou C: `dataset_id` novo. O alvo nunca entra no `features.py`, porque a inferência não o tem.

### O que checar no PR

- [ ] A feature é calculada no `features.py` a partir de colunas brutas, e não no dataset.
- [ ] O `dataset_id` mudou se o conteúdo do dataset mudou.
- [ ] A amostra `tests/fixtures/sample_raw.csv` tem todas as colunas brutas que o modelo usa.
- [ ] O experimento da branch mostra no `metadata.json` o `dataset_id` e as `input_columns` esperados.
- [ ] Se as colunas exigidas mudaram, quem consome a inferência foi avisado antes da release.
- [ ] Se a metodologia mudou: o PR muda uma coisa de cada vez, as métricas foram comparadas no mesmo conjunto de teste, e quem consome sabe que a escala do score pode mudar.
- [ ] Dependência nova entrou com `uv add` (não à mão), e o `make ci` passou, inclusive a verificação de seed do `ds_check`.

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
