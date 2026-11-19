# Arboseer

Pipeline reprodutível para previsão espaço-temporal de casos de dengue a partir de dados epidemiológicos, cadastrais, meteorológicos e de calendário.

O repositório implementa o experimento comparativo da dissertação e do artigo: duas localidades, duas resoluções temporais, dois conjuntos de atributos e quatro famílias de modelos. A fonte tabular canônica é construída primeiro; dela são derivados os conjuntos tabulares multi-horizonte e os tensores usados pelo STConvS2S.

> **Estado do projeto.** O fluxo canônico é o protocolo `cap4_matrix_v3`. Arquivos em `legacy/` e datasets antigos sem contrato causal são mantidos somente para rastreabilidade e não devem ser usados em novas execuções.

## Desenho experimental

| Dimensão | Valores |
|---|---|
| Localidade | Natal e Estado do Rio de Janeiro |
| Resolução temporal | diária e semanal |
| Cenário de atributos | `CASEONLY` e `FULL_FUSED` |
| Modelos | Random Forest, XGBoost Poisson, XGBoost em dois estágios e STConvS2S |
| Sementes finais | 109, 220, 222, 241, 149, 107, 75, 248, 254 e 140 |

`CASEONLY` contém o histórico epidemiológico e os atributos de calendário, incluindo `WEEK_OF_YEAR`. O nome não significa que o dataset contenha literalmente apenas a coluna de casos. `FULL_FUSED` acrescenta as covariáveis meteorológicas.

Os horizontes avaliados são:

- diário: 1, 7, 14, 21 e 28 dias, com janela de entrada de 28 dias;
- semanal: 1, 2, 3 e 4 semanas, com janela de entrada de 4 semanas.

Os candidatos `lag4`, `lag6` e `lag8` indicam quantas defasagens epidemiológicas são oferecidas ao modelo. Eles não representam horizontes de 4, 6 ou 8 dias.

A especificação central está em [`config/cap4_matrix_v3.json`](config/cap4_matrix_v3.json). O estado efetivo dos artefatos deve ser obtido por auditoria, e não inferido apenas do campo histórico `completed_blocks` desse arquivo.

## Dados e unidades espaciais

As principais fontes são:

- SINAN: notificações de dengue;
- CNES: estabelecimentos de saúde notificadores — desde hospitais até consultórios cadastrados;
- INMET, AlertaRio, WebSirenes e ERA5: covariáveis meteorológicas;
- calendário: atributos sazonais e civis derivados causalmente.

No Rio de Janeiro, a precedência de preenchimento meteorológico é **INMET → AlertaRio → WebSirenes → ERA5**. Em Natal, o fluxo corrigido utiliza a estação INMET A304 e o ERA5 como cobertura complementar. A proveniência da fonte usada é preservada nos manifestos.

As abordagens possuem suportes nativos diferentes:

- modelos tabulares produzem previsões por estabelecimento CNES;
- o STConvS2S produz previsões por célula da grade regular de 2 km.

Na comparação entre famílias, as previsões tabulares são agregadas às células e avaliadas no suporte comum. A auditoria exige os mesmos alvos, células, datas e horizontes, igualdade elemento a elemento de `y_true` e o mesmo total de casos em `CASEONLY` e `FULL_FUSED`.

## Contrato causal e partições temporais

Datasets atuais registram:

```json
{
  "case_lag_contract": "target_relative_anchor_v2",
  "case_lag_definition": "CASES_LAG_k at anchor t equals CASES[t-k+1]",
  "first_target_definition": "t+1"
}
```

Para uma origem em `t`, `CASES_LAG_1` é o último valor disponível e o primeiro alvo é `t+1`. O construtor multi-horizonte rejeita fontes antigas sem esse contrato.

| Localidade | Treino | Seleção/validação | Confirmação | Reajuste final | Teste final |
|---|---|---|---|---|---|
| Rio de Janeiro | 2014–2020 | 2021 | 2022, acessado somente após o congelamento | 2014–2022 | 2023 |
| Natal | 2015–2017 | 2018 | não há etapa separada | 2015–2018 | 2019 |

Agregações, defasagens e janelas podem ser materializadas sobre a série contínua, mas cada amostra usa somente informação disponível na origem da previsão. Transformações que estimam parâmetros, como a padronização, são ajustadas exclusivamente no treino e aplicadas às demais partições sem novo ajuste.

## Estrutura

```text
arboseer/
├── config/                 # matriz experimental, fontes e ambiente
├── data/
│   ├── raw/                # dados brutos
│   ├── processed/          # tabelas canônicas e intermediários
│   ├── datasets/           # datasets tabulares
│   └── tensors/            # tensores derivados das tabelas canônicas
├── docs/                   # documentação técnica
├── legacy/                 # código histórico; não usar no protocolo atual
├── models/                 # checkpoints, métricas e manifestos
├── outputs/                # consolidações e exportações
├── pipeline_checks/        # testes de regressão do pipeline
├── src/
│   ├── data/               # datasets causais e preparação espaço-temporal
│   ├── data_handling/      # construção, fusão e engenharia de atributos
│   ├── ingestion/          # download e pré-processamento
│   ├── models/             # modelos tabulares e espaço-temporais
│   ├── optimization/       # seleção de hiperparâmetros
│   └── evaluation/         # métricas e avaliação
└── tests/                  # testes causais, de máscara e invariantes
```

Os orquestradores do experimento completo ficam em `../scripts/`, fora da raiz Git deste repositório. Assim, a reprodução integral requer o workspace da dissertação, que contém simultaneamente `arboseer/` e `scripts/`; um clone isolado de `arboseer` oferece os módulos de modelagem e os testes, mas não todos os runners de alto nível. Os comandos abaixo devem ser executados na raiz desse workspace.

## Ambiente

O ambiente de referência usa Python 3.11 e está descrito em [`config/environment.yml`](config/environment.yml):

```powershell
conda env create -f arboseer/config/environment.yml
conda activate arboseer
```

Dependências centrais incluem NumPy, pandas, PyArrow, GeoPandas, xarray, scikit-learn, XGBoost, PyTorch e Matplotlib. Downloads do INMET exigem `INMET_TOKEN`; o token deve ser fornecido por variável de ambiente e nunca gravado em scripts ou logs.

## Fluxo canônico

### 1. Planejar e auditar a matriz

```powershell
python -X utf8 scripts/plan_cap4_matrix_v3.py
python -X utf8 scripts/audit_cap4_matrix_v3.py
```

As saídas padrão são `arboseer/models/cap4_matrix_v3/job_ledger.json` e `matrix_audit.json`. A auditoria não aceita datasets legados.

### 2. Construir Natal de ponta a ponta

O runner corrigido é retomável e para antes da avaliação final de 2019:

```powershell
$env:INMET_TOKEN = "SEU_TOKEN"
python -X utf8 scripts/run-natal-fused-overnight.py --device cpu
```

Ele baixa a A304, constrói as tabelas canônicas diária e semanal, gera os dois cenários, materializa horizontes, audita a identidade dos alvos, deriva tensores, seleciona configurações e calibra o limiar. Etapas concluídas são reconhecidas por marcadores; os logs ficam em `logs/natal_a304_fused_v4/`.

### 3. Derivar tensores da tabela canônica

`scripts/build_stconv_tensors_from_tabular.py` agrega casos de estabelecimentos na mesma célula, valida a consistência meteorológica e grava canais dinâmicos compactos:

```powershell
python -X utf8 scripts/build_stconv_tensors_from_tabular.py `
  --canonical CAMINHO/CANONICAL_DATA_CNES.parquet `
  --frequency weekly `
  --out-dir arboseer/data/tensors/EXPERIMENTO/WEEKLY `
  --train-end 2017-12-31 `
  --val-end 2018-12-31 `
  --expected-cases 16911 `
  --reference-masks CAMINHO/masks.npz
```

Com `--purpose final`, o script exige um protocolo `FROZEN` e verifica o ano final. A tabela tabular continua sendo a fonte de verdade.

### 4. Treinar o STConvS2S

O trainer principal é [`src/train_stconv_s2s_e1.py`](src/train_stconv_s2s_e1.py). No contrato atual, use `causal-grid`, os canais dinâmicos explícitos e a máscara de observação:

```powershell
python -X utf8 arboseer/src/train_stconv_s2s_e1.py `
  --dataset-contract causal-grid `
  --epidemiology-dir CAMINHO_DO_TENSOR `
  --calibration-dir CAMINHO_DO_TENSOR `
  --dynamic-features-path CAMINHO_DO_TENSOR/FULL_FUSED/dynamic_features.npy `
  --dynamic-channels-path CAMINHO_DO_TENSOR/FULL_FUSED/dynamic_channels.json `
  --dynamic-cell-indices-path CAMINHO_DO_TENSOR/dynamic_cell_indices.npy `
  --input-steps 4 --output-steps 4 --lag-count 6 `
  --model official-r-hurdle --loss hurdle_poisson `
  --mask-policy observation `
  --output-dir CAMINHO_DA_EXECUCAO
```

Arquitetura, épocas, limiar, normalização e `pos_weight` devem vir do protocolo selecionado/congelado, e não dos padrões da linha de comando.

### 5. Congelar, reajustar e avaliar

Seleção e calibração usam apenas treino e validação. Configuração, número de épocas e limiar são congelados antes da confirmação ou do teste. O reajuste final usa o período ampliado, sem parada antecipada e sem usar confirmação/teste para decidir quando encerrar.

Use os scripts de congelamento e execução específicos de cada bloco em `scripts/`. Não execute avaliação final sem o manifesto congelado correspondente.

### 6. Consolidar

```powershell
python -X utf8 scripts/export_cap4_metrics_workbook.py --help
```

A consolidação preserva métricas por semente, cenário, horizonte e suporte, incluindo os baselines determinísticos e as escalas contínua e arredondada quando disponíveis.

## Métricas e baselines

Os artefatos podem conter:

- MAE, MSE e RMSE;
- viés assinado, definido como média de `previsão − observação`;
- R² e correlação de Spearman;
- MAPE e SMAPE;
- desvio de Poisson;
- AUROC, precisão, recall e Brier score para ocorrência;
- métricas condicionais aos alvos positivos.

As métricas principais usam previsões contínuas. Versões truncadas/arredondadas são identificadas separadamente. Os baselines incluem previsão nula, persistência, média móvel e média sazonal por semana ISO.

## Modelos em dois estágios

O XGBoost em dois estágios possui estimadores distintos de ocorrência e contagem. No STConvS2S hurdle, as saídas análogas são cabeças da mesma rede. Os artefatos devem preservar separadamente a probabilidade `P(Y>0)`, a taxa condicional e a previsão após o limiar.

## Diagnósticos do STConvS2S

Após a auditoria de Natal, foram adicionados:

- teste de sobreajuste em pequenas janelas de treino;
- verificação de alinhamento entre âncora, horizonte, célula e data;
- verificação da máscara CNES na perda e nas métricas;
- validação de checkpoints e previsões finitas;
- cálculo de `pos_weight` nas âncoras de treino;
- comparação de BatchNorm, BatchNorm recalibrada, GroupNorm e InstanceNorm;
- inspeção por semente, horizonte e estrato epidemiológico;
- calibração causal da ocorrência e da magnitude.

A rede conseguiu memorizar pequenas amostras de treino. Isso não prova generalização: apenas diferencia incapacidade de aprendizado de problemas de protocolo, normalização ou decisão de ocorrência. Calibradores são ajustados somente no desenvolvimento e aplicados uma única vez aos dados bloqueados.

Os scripts relacionados estão em `scripts/audit_natal_stconv_*`, `scripts/diagnose_stconv_*`, `scripts/run_natal_stconv_*` e `scripts/investigate_natal_stconv_posthoc_calibration.py`.

## Testes

```powershell
python -m unittest discover -s arboseer/tests -p "test_*.py"
```

Os testes cobrem canais epidemiológicos causais, scaler, carregamento sob demanda, máscara CNES, invariantes e controles diagnósticos do STConvS2S. Verificações adicionais ficam em `arboseer/pipeline_checks/`.

## Dados legados

Os nomes `RN_DAILY`, `RN_DAILY_CASESONLY`, `RN_WEEKLY` e `RN_WEEKLY_CASESONLY`, bem como artefatos sem `case_lag_contract`, são legados. Eles não podem ser promovidos silenciosamente ao protocolo atual. Reconstrua as tabelas, os horizontes e os tensores antes de novas execuções.

O diretório `legacy/` preserva rastreabilidade histórica e algumas rotinas antigas de ingestão. Sua presença não implica compatibilidade com a matriz atual.

## Checklist de reprodutibilidade

Antes de interpretar uma rodada, confirme:

- contrato causal e manifesto da fonte;
- total de casos esperado;
- identidade dos alvos entre cenários;
- cortes temporais e ausência de datas futuras no desenvolvimento;
- scaler ajustado apenas no treino;
- suporte espacial e política de máscara;
- configuração congelada, sementes e épocas;
- checkpoints, previsões e métricas por semente;
- auditoria final da matriz.

Variações numéricas entre CPU, GPU, sistemas operacionais e versões do PyTorch podem ocorrer mesmo com sementes fixas. Os manifestos devem registrar ambiente, configuração e hashes relevantes.

## Licença

Consulte [`LICENSE`](LICENSE).
