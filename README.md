# Experimento Manchester T1D-UOM

Este projeto reproduz uma análise exploratória para estimar um proxy ordinal
de risco de cetoacidose diabética (DKA) em pessoas com diabetes tipo 1.
A análise usa dados multimodais da base T1D-UOM/Universidade de Manchester.

Os dados brutos e os relatórios gerados não são versionados. Este README
documenta os experimentos, os scripts usados para executá-los e como
reproduzir suas saídas.

## Separação metodológica

- Modelos globais são treinados com janelas de todos os participantes.
- O participante é usado como unidade de cobertura, auditoria e avaliação:
  não são treinados modelos exclusivos para cada indivíduo.
- Janelas de um mesmo participante não são misturadas aleatoriamente entre
  treino e teste.
- A divisão temporal usa os primeiros 70% das janelas válidas de cada
  participante para treinamento e os 30% finais para teste.
- A validação Leave-One-Participant-Out (LOPO) deixa cada participante
  integralmente fora do treinamento em sua rodada.
- O alvo é um `risk_score` ordinal de 0 a 5 derivado de glicose e ausência do
  sensor. Ele não representa diagnóstico clínico de DKA.

## Interpretação das classes do proxy

O `risk_score` soma cinco critérios de hiperglicemia e ausência do sensor.
Assim, as classes representam o número de critérios atendidos em uma janela:

- **Classe 0:** nenhum critério atendido;
- **Classe 1:** exatamente um critério atendido;
- **Classe 2:** exatamente dois critérios atendidos;
- **Classe 3:** exatamente três critérios atendidos;
- **Classe 4:** exatamente quatro critérios atendidos;
- **Classe 5:** todos os cinco critérios atendidos.

Na análise classificatória binária, a classe 0 é negativa e as classes 1 a 5
são positivas. As classes são ordinais e exploratórias; não correspondem a
diagnósticos clínicos nem a etapas clínicas sequenciais de DKA.

O limiar `risk_score >= 1` gera desbalanceamento em favor da classe positiva:
no horizonte de 7 dias, há aproximadamente 74% de janelas positivas no teste
temporal e no LOPO. Por isso, precisão, recall, acurácia balanceada e ROC-AUC
devem ser analisados juntos, e não apenas a acurácia. Não há vazamento temporal
direto entre janela `t` e alvo `t+1`, mas o rótulo é derivado da própria série
de glicose usada pelos atributos; isso pode produzir associação mais forte sem
validar DKA clínica.

## Base de dados

Baixe separadamente o conjunto
[T1D-UOM no Zenodo](https://doi.org/10.5281/zenodo.15169263), respeitando sua
licença e condições de uso. Extraia a pasta principal na raiz deste projeto
com o nome:

```text
ManchesterCSCoordinatedDiabetesStudy-main/
```

A base contém glicose, sono, atividade física, insulina, nutrição e dados
demográficos. Os experimentos deste repositório usam somente as modalidades
explicitadas em cada comando.

Na cópia auditada, há 17 arquivos de glicose com códigos de participante,
enquanto o README do pacote descreve 16 indivíduos e a tabela demográfica
contém 16 linhas, sem registro para UoM2303. Os experimentos glicêmicos usam as
séries codificadas com janelas válidas; essa diferença documental não é
resolvida inferindo dados demográficos ausentes. O artigo da base descreve 9
perfis MDI, 7 perfis com bomba e 1 participante sem dispositivo de insulina
informado. A ausência de exportação de insulina não é tratada como dose zero.
Conforme a [Tabela 2 do artigo da base](https://europepmc.org/articles/PMC12331950),
os códigos MDI são 2302, 2305, 2306, 2313,
2314, 2401, 2403, 2404 e 2405; os usuários de bomba são 2301, 2304, 2307,
2308, 2309, 2310 e 2320; e 2303 está sem perfil informado. Os modelos de
bomba reportados são Tandem t:slim X2 (2301, 2307), MiniMed 780G (2304,
2308, 2309, 2310) e Omnipod 5 (2320). A classificação terapêutica vem do
artigo, não é inferida pela presença ou ausência de arquivos de insulina. A
fonte informa MDI (múltiplas injeções), mas não especifica por participante se
a aplicação é feita por caneta ou seringa; portanto, o relatório usa MDI em
vez de afirmar que todos utilizam caneta.

## Instalação

Recomenda-se Python 3.12, pois os resultados foram obtidos e validados nesse
intérprete. Clone o repositório e execute os comandos a partir da raiz:

```powershell
git clone https://github.com/Josue-SN1/TCC2.git
cd TCC2
```

Execute os comandos a partir da raiz do projeto.

Windows:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux ou macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reprodução

### Reprodução mínima completa

Após obter a base Manchester e instalar as dependências, execute esta sequência
desde a raiz do projeto. Ela inventaria e pré-processa os dados e reproduz a
análise principal de 7 dias:

```powershell
python inspect_manchester_data.py
python preprocess_manchester.py
python audit_manchester_alignment.py
python audit_temporal_windows.py
python train_manchester_baseline.py --days 7 --positive-threshold 1 `
  --output Manchester_processed/reproduced_baseline_7d_glucose.json
python validate_manchester_lopo.py --days 7 --positive-threshold 1 `
  --output Manchester_processed/reproduced_lopo_7d_glucose_ridge.json
```

No horizonte principal, espera-se 150 janelas de treino e 78 de teste na
divisão temporal 70/30 e 228 janelas no LOPO. Os resultados são escritos em
`Manchester_processed/`. Os relatórios e figuras gerados são artefatos locais
ignorados pelo Git. Esta sequência reproduz as métricas principais; a geração
das figuras exige relatórios adicionais de outros horizontes e modalidades,
listados na seção [7. Figuras](#7-figuras).

### Incerteza e análise de erros

Com o relatório LOPO de 7 dias já gerado, execute:

```powershell
python analyze_lopo_uncertainty.py --bootstrap-samples 2000 --seed 42
```

O comando reexecuta as 17 rodadas LOPO com os hiperparâmetros fixados,
aplica bootstrap por participante e gera em `Manchester_processed/`:

- `lopo_uncertainty_7d.json`;
- `lopo_uncertainty_7d.md`;
- `lopo_uncertainty_7d.png`;
- `lopo_participant_error_7d.png`.

### 1. Inventário da base

```bash
python inspect_manchester_data.py
```

Gera `manchester_inventory.json` e `manchester_inventory.md`, que registram a
estrutura da base sem treinar modelos.

### 2. Pré-processamento

```bash
python preprocess_manchester.py
```

Gera a grade processada em `Manchester_processed/`. A glicose é mantida em
mmol/L e também convertida para mg/dL. Os dados brutos não são modificados.
Os resumos diários de sono são agrupados pela coluna `calendar_date` do arquivo
de origem. Na auditoria, essa data diferiu em um dia de `start_date_ts` em 942
dos 1.357 episódios; a convenção exportada foi mantida, sem reatribuir os
episódios, portanto a interpretação dos resultados de sono depende dessa
convenção de data.

### 3. Auditorias

```bash
python audit_manchester_alignment.py
python audit_temporal_windows.py
```

A primeira auditoria verifica alinhamento e cobertura multimodal. A segunda
verifica ordem cronológica, duplicatas e integridade das janelas.

### 4. Baseline temporal

```bash
python train_manchester_baseline.py --days 7 --positive-threshold 1
```

Treina XGBoost, Random Forest e Ridge com os primeiros 70% das janelas por
participante e avalia os 30% finais. Também pode incluir modalidades:

```bash
python train_manchester_baseline.py --days 7 --include-sleep
python train_manchester_baseline.py --days 7 --include-sleep-summary
python train_manchester_baseline.py --days 7 --include-nutrition
python train_manchester_baseline.py --days 7 --include-basal
python train_manchester_baseline.py --days 7 --include-bolus
python train_manchester_baseline.py --days 7 --include-basal --include-bolus
```

### 5. Validação LOPO

```bash
python validate_manchester_lopo.py --days 7 --positive-threshold 1
```

Para produzir um relatório com nome explícito:

```bash
python validate_manchester_lopo.py --days 7 --include-sleep-summary \
  --output Manchester_processed/lopo_report_7d_sleep_summary.json
```

Esse runner fixo preenche atributos ausentes com zero. Nos resultados
históricos com sono, portanto, a ausência de um registro do relógio pode ser
indistinguível de um valor observado igual a zero. Não interprete esses
resultados como evidência isolada de benefício do sono; a análise aninhada
abaixo ajusta a imputação no treino de cada fold.

### Fine-tuning com LOPO aninhado

Para comparar os parâmetros fixos com uma busca compacta de hiperparâmetros,
execute:

```powershell
python tune_manchester_nested_lopo.py --days 7 `
  --output Manchester_processed\nested_lopo_tuning_7d.json
```

O experimento principal usa somente atributos de glicose e janela de 7 dias.
Em cada fold externo, um participante fica totalmente reservado para teste;
os parâmetros são escolhidos por LOPO interno entre os demais participantes,
minimizando a média não ponderada do MAE por pessoa. Cada modelo ajustado é
re-treinado em todo o conjunto externo de treino. Imputação mediana e
indicadores de ausência são ajustados somente dentro dos folds de treino.
O relatório compara parâmetros fixos e ajustados nos mesmos folds externos,
registra os parâmetros escolhidos e suas frequências, além de MAE, RMSE, R²,
métricas binárias secundárias nos limiares 1 e 3 e bootstrap pareado por
participante. O bootstrap reamostra previsões externas já calculadas; não
reexecuta o treinamento.

Resultado verificado no relatório `nested_lopo_tuning_7d.json` (17
participantes, 228 janelas):

| Modelo | MAE fixo | MAE ajustado | RMSE ajustado | R² ajustado |
|---|---:|---:|---:|---:|
| XGBoost | 0,837 | 0,806 | 0,993 | 0,610 |
| Random Forest | 0,817 | 0,763 | 0,941 | 0,650 |
| Ridge | 0,704 | 0,703 | 0,877 | 0,696 |

As diferenças pareadas de MAE médio por participante (ajustado menos fixo)
foram: XGBoost -0,012 (IC 95% [-0,058; 0,038]), Random Forest -0,040
([-0,078; -0,004]) e Ridge -0,001 ([-0,003; 0,002]). Portanto, a melhora
pontual do XGBoost não foi conclusiva pelo bootstrap; a Ridge manteve o menor
MAE pooled, e a diferença entre XGBoost e Random Forest ajustados também teve
intervalo incluindo zero. O alvo continua sendo um proxy derivado de glicose,
não um diagnóstico clínico de DKA.

Os horizontes alternativos podem ser executados como análise de sensibilidade:

```powershell
python tune_manchester_nested_lopo.py --days 3
python tune_manchester_nested_lopo.py --days 14
```

### Fine-tuning multimodal

Para ajustar os modelos e comparar as modalidades em uma população pareada:

```powershell
python tune_manchester_nested_lopo.py --days 7 `
  --feature-sets glucose glucose_sleep_summary glucose_nutrition `
  glucose_sleep_summary_nutrition `
  --output Manchester_processed\nested_lopo_multimodal_tuning_7d.json
```

Como o conjunto inclui nutrição, os quatro experimentos usam os mesmos 15
participantes com ao menos um registro nutricional e as mesmas 196 janelas.
Os dados nutricionais ausentes em uma janela permanecem ausentes; não são
interpretados como consumo zero. A imputação e os indicadores de ausência são
ajustados somente no treino de cada fold. O relatório inclui parâmetros
ajustados por modalidade, frequências de seleção e diferenças pareadas de MAE
entre cada configuração multimodal e sua referência somente com glicose. A
análise de glicose isolada com os 17 participantes continua disponível no
comando anterior.

Na coorte pareada, 2305 não possui resumo de sono observado; os sete atributos
de sono estão ausentes em 26 das 196 janelas e são imputados dentro de cada
fold. A distribuição do alvo é 31, 14, 63, 34, 39 e 15 janelas nas classes
0 a 5, respectivamente (84,2% com `risk_score >= 1`). A composição difere da
coorte de 17 participantes, portanto as comparações válidas de modalidade são
as pareadas dentro dos mesmos 15 participantes e não contra resultados
publicados para a coorte completa.

#### Resultados multimodais ajustados

| Configuração | Modelo | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Glicose | XGBoost | 0,912 | 1,100 | 0,448 |
| Glicose | Random Forest | 0,831 | 1,009 | 0,536 |
| Glicose | Ridge | **0,760** | **0,931** | **0,604** |
| Glicose + resumo diário de sono | XGBoost | 0,949 | 1,134 | 0,413 |
| Glicose + resumo diário de sono | Random Forest | 0,886 | 1,046 | 0,501 |
| Glicose + resumo diário de sono | Ridge | **0,754** | **0,935** | **0,601** |
| Glicose + nutrição | XGBoost | 0,920 | 1,116 | 0,432 |
| Glicose + nutrição | Random Forest | 0,841 | 1,040 | 0,507 |
| Glicose + nutrição | Ridge | **0,772** | **0,954** | **0,585** |
| Glicose + sono + nutrição | XGBoost | 0,976 | 1,187 | 0,357 |
| Glicose + sono + nutrição | Random Forest | 0,886 | 1,067 | 0,481 |
| Glicose + sono + nutrição | Ridge | **0,779** | **0,981** | **0,561** |

A Ridge teve o menor MAE ajustado nas quatro configurações. No bootstrap
pareado por participante (2.000 reamostras), todos os intervalos de 95% das
diferenças de MAE entre cada modalidade e glicose incluíram zero. As diferenças
pontuais (modalidade menos glicose; valores positivos indicam maior erro)
foram: sono, +0,027/+0,054/~0,000 para XGBoost/Random Forest/Ridge; nutrição,
+0,012/+0,018/+0,052; e sono + nutrição, +0,072/+0,065/+0,060. Portanto, os
resultados não demonstram ganho conclusivo com a inclusão dessas modalidades.

#### Sensibilidade: participantes com sono observado

A sensibilidade removeu UoM2305, que não possui nenhum resumo diário de sono,
e repetiu nested LOPO somente com glicose e com glicose + sono nos mesmos 14
participantes e 187 janelas (8 MDI e 6 usuários de bomba):

| Modelo | MAE macro: glicose | MAE macro: + sono | Diferença + sono − glicose (IC 95%) |
|---|---:|---:|---:|
| XGBoost | 0,907 | 0,951 | +0,044 [-0,020; 0,114] |
| Random Forest | 0,843 | 0,844 | +0,001 [-0,062; 0,059] |
| Ridge | 0,743 | 0,736 | -0,008 [-0,046; 0,036] |

Todos os intervalos agregados incluem zero. Na análise por perfil, os deltas
de MAE de MDI foram negativos nos três modelos, enquanto no grupo bomba foram
positivos para XGBoost e Random Forest e incertos para Ridge. Essa variação é
exploratória: a coorte é pequena, 2305 pertence ao MDI, não foi estimada uma
interação formal e não houve correção para múltiplas comparações. Não se pode
concluir que adicionar sono tenha efeitos diferentes por tratamento.

As configurações mais frequentes entre os folds externos foram XGBoost com
100 árvores, profundidade 2 e taxa 0,03 (9/15 em glicose e na combinação;
8/15 em nutrição; para sono, 200 árvores foi selecionado em 8/15 folds);
Random Forest com 500 árvores, folha mínima 4 e profundidade 12 (12/15,
6/15, 9/15 e 8/15, na mesma ordem); Ridge com `alpha=0.01` em glicose
(13/15), sono (14/15) e nutrição (7/15), e `alpha=10` na combinação
(12/15). Frequências descrevem a busca compacta executada, não garantem
ótimo fora desse espaço. O relatório completo, com métricas fixas e ajustadas
e intervalos por configuração, está em
`Manchester_processed/nested_lopo_multimodal_tuning_7d.json`.

### Experimentos complementares de modalidade e proxy

Para comparar grupos de atributos em coortes com observações disponíveis,
execute:

```powershell
python run_complete_case_experiments.py --days 7
```

O script compara glicose com grupos de insulina basal, bolus, frequência
cardíaca, atividade e resumo diário de sono, usando divisões temporais e LOPO.
Também avalia combinações de grupos com seleção interna. A cobertura e os
relatórios são gravados em
`Manchester_processed/complete_case_feature_tests/`. As coortes podem variar
entre grupos; consulte `coverage.json` antes de comparar resultados.

Para verificar se o desempenho depende de atributos que também participam da
construção do proxy, execute:

```powershell
python run_proxy_formula_ablation.py --days 7
```

Essa análise compara atributos de glicose, resumo de sono isolado e a
combinação de ambos, selecionando o modelo dentro da validação temporal ou
LOPO. O relatório JSON e o resumo CSV são gravados em
`Manchester_processed/proxy_formula_validation/`. O resumo de sono só é
avaliado em participantes com observações suficientes; esse resultado não
representa validação de um desfecho clínico de DKA.

### Erros por perfil terapêutico

A análise exploratória reutiliza as previsões externas do nested LOPO e
resume o MAE por participante; não treina modelos separados por tratamento.
Na coorte glicêmica completa (17 participantes, 228 janelas), os resultados
macro foram:

| Modelo | MDI (n=9) | Bomba (n=7) | Bomba − MDI (IC bootstrap 95%) |
|---|---:|---:|---:|
| XGBoost | 0,896 | 0,814 | -0,082 [-0,305; 0,136] |
| Random Forest | 0,856 | 0,754 | -0,102 [-0,320; 0,133] |
| Ridge | 0,805 | 0,602 | -0,203 [-0,459; 0,085] |

Os pontos estimados são menores no grupo bomba, mas todos os intervalos das
diferenças incluem zero. UoM2303 (dispositivo não informado; 7 janelas) é
mantido como observação individual e não entra na comparação MDI-bomba. Na
coorte multimodal pareada (9 MDI e 6 usuários de bomba), todas as diferenças
por modalidade do grupo MDI têm intervalos que incluem zero. No grupo bomba,
as adições de sono e/ou nutrição tiveram estimativas frequentemente positivas;
alguns intervalos não incluem zero, mas são exploratórios, sem ajuste para
múltiplas comparações e baseados em apenas seis participantes. Os resultados
não demonstram que uma modalidade prejudique um perfil nem permitem atribuir
diferenças ao tipo de insulina: o perfil também está associado ao tipo de
sensor e à cobertura dos dados.

Depois de gerar os relatórios glicêmico e multimodal, reproduza a análise:

```powershell
python analyze_therapy_subgroups.py
```

O comando cria `Manchester_processed/therapy_subgroup_analysis_7d.json`,
incluindo bootstrap por participante, diferenças de MAE entre modalidades
dentro de cada perfil e a sensibilidade de sono se o respectivo relatório já
existir. O relatório de sensibilidade reproduzível é
`Manchester_processed/nested_lopo_sleep_observed_sensitivity_7d.json`. O
bootstrap da análise por perfil usa previsões externas calculadas; não
reexecuta os modelos.

Para a sensibilidade de sono, parta da coorte de 15 participantes com nutrição
observada, exclua quem não tem nenhum resumo de sono e compare os modelos em
uma coorte pareada de 14 pessoas:

```powershell
python tune_manchester_nested_lopo.py --days 7 `
  --feature-sets glucose glucose_sleep_summary `
  --nutrition-observed-only --sleep-summary-observed-only `
  --output Manchester_processed\nested_lopo_sleep_observed_sensitivity_7d.json
python analyze_therapy_subgroups.py
```

Gere os gráficos atualizados após concluir o ajuste:

```powershell
python generate_analysis_figures.py
```

As figuras de métricas ajustadas e diferenças pareadas são gravadas em
`figures/`.

As doses também podem ser avaliadas separadamente no LOPO:

```bash
python validate_manchester_lopo.py --days 7 --include-basal \
  --output Manchester_processed/lopo_7d_glucose_basal.json
python validate_manchester_lopo.py --days 7 --include-bolus \
  --output Manchester_processed/lopo_7d_glucose_bolus.json
python validate_manchester_lopo.py --days 7 --include-basal --include-bolus \
  --output Manchester_processed/lopo_7d_glucose_basal_bolus.json
```

Os atributos usam o total de `basal_basal_dose` ou `bolus_bolus_dose`
acumulado dentro da janela `t` para prever o `risk_score` da janela `t+1`.
Eles não devem ser interpretados como confirmação de dose esquecida ou dose
incorreta; não há desfecho clínico observado que permita essa inferência.

No Windows, use barras normais ou escreva o comando em uma única linha.

### Teste comparativo com risco positivo mais restritivo

Para definir a classe positiva como `risk_score >= 3`, mantenha os mesmos
dados e modelos e repita separadamente o baseline e o LOPO:

```bash
python train_manchester_baseline.py --days 7 --positive-threshold 3 \
  --output Manchester_processed/baseline_threshold3_7d.json
python validate_manchester_lopo.py --days 3 --positive-threshold 3 \
  --output Manchester_processed/lopo_threshold3_3d.json
python validate_manchester_lopo.py --days 7 --positive-threshold 3 \
  --output Manchester_processed/lopo_threshold3_7d.json
python validate_manchester_lopo.py --days 14 --positive-threshold 3 \
  --output Manchester_processed/lopo_threshold3_14d.json
```

Os resultados devem ser comparados separadamente do limiar `risk_score >= 1`.
Eles reduzem a prevalência positiva e produzem novas matrizes de confusão,
precisão, recall, acurácia balanceada e ROC-AUC.

### 6. Busca de combinações de atributos

```bash
python search_feature_combinations.py --days 7
python search_feature_combinations.py --days 7 --nutrition-observed-only
```

O primeiro comando inclui os participantes disponíveis e mantém a glicose em
todas as combinações. O segundo retém somente participantes com registros
nutricionais observados. Essa busca exploratória usa parâmetros fixos e
preenchimento zero para atributos nutricionais ausentes; não substitui nem é
diretamente comparável ao fine-tuning multimodal aninhado, que preserva a
ausência e usa imputação ajustada dentro dos folds de treino.

### 7. Figuras

Partindo da reprodução mínima, gere os relatórios adicionais exigidos pelas
figuras de horizonte, sono e comparação multimodal:

```powershell
python validate_manchester_lopo.py --days 3 --positive-threshold 1 `
  --output Manchester_processed/reproduced_lopo_3d_glucose_ridge.json
python validate_manchester_lopo.py --days 14 --positive-threshold 1 `
  --output Manchester_processed/reproduced_lopo_14d_glucose_ridge.json
python validate_manchester_lopo.py --days 3 --include-sleep-summary `
  --output Manchester_processed/reproduced_lopo_3d_sleep_summary_ridge.json
python validate_manchester_lopo.py --days 7 --include-sleep-summary `
  --output Manchester_processed/reproduced_lopo_7d_sleep_summary_ridge.json
python validate_manchester_lopo.py --days 14 --include-sleep-summary `
  --output Manchester_processed/reproduced_lopo_14d_sleep_summary_ridge.json
python search_feature_combinations.py --days 7
python generate_analysis_figures.py
```

Os relatórios LOPO com sufixo `_ridge` mantêm um nome histórico e contêm
métricas dos três modelos, não apenas da Ridge. `search_feature_combinations.py`
cria `feature_combination_lopo_7d.json`, usado na figura de comparação
multimodal. Só depois de gerar esses arquivos a chamada ao gerador é completa.

`generate_analysis_figures.py` cria as figuras comparativas em `figures/`.
`analyze_lopo_uncertainty.py` grava as figuras de incerteza e de erro por
participante em `Manchester_processed/`. Esses arquivos são artefatos locais,
ignorados pelo Git e regeneráveis a partir dos dados e relatórios.
As figuras de fine-tuning e subgrupos são opcionais: o gerador só as cria se
`nested_lopo_multimodal_tuning_7d.json` e
`therapy_subgroup_analysis_7d.json` estiverem presentes. Para produzi-las,
execute as etapas de fine-tuning multimodal e análise por perfil terapêutico
descritas acima. A figura `sleep_observed_complete_case_sensitivity_7d.png`
também exige executar primeiro a sensibilidade de sono e depois atualizar a
análise por perfil terapêutico.

## Testes dos experimentos

Execute a suíte de testes a partir da raiz do projeto:

```powershell
python -m unittest discover -s tests -v
```

Os testes cobrem os fluxos de validação aninhada, ablação do proxy, análise de
casos completos e subgrupos terapêuticos.

## Modelos

- **XGBoost:** `XGBRegressor`, 100 estimadores, profundidade máxima 3,
  taxa de aprendizado 0,05, função objetivo `reg:squarederror`, semente 42.
- **Random Forest:** 300 árvores, mínimo de duas amostras por folha,
  semente 42.
- **Ridge:** padronização por `StandardScaler` seguida de
  `Ridge(alpha=1.0)`.

Esses valores são as configurações fixas de referência, não os únicos
parâmetros usados. O script de LOPO aninhado seleciona, em cada fold externo,
entre os candidatos documentados no relatório para cada conjunto de atributos.
Ridge é um baseline linear regularizado; Random Forest e XGBoost representam
relações não lineares. A seleção de parâmetros usa somente participantes dos
folds internos.

## Horizonte, atributos e alvo

Os scripts podem construir janelas de 3, 7 ou 14 dias:

```bash
python validate_manchester_lopo.py --days 3
python validate_manchester_lopo.py --days 7
python validate_manchester_lopo.py --days 14
```

Atributos de glicose: média, desvio padrão, mínimo, máximo e fração ausente.

Atributos adicionais:

- `sleep_ts`: passos, frequência cardíaca e estresse estimado;
- resumo diário de sono: duração e tempos em estágio estimado;
- nutrição: carboidratos, proteínas, gorduras e fibras.
- insulina: totais de dose basal e bolus agregados por janela.

O escopo multimodal foi limitado às combinações realmente executadas: glicose
isolada, glicose com resumo diário de sono, glicose com sinais pontuais de
`sleep_ts`, glicose com nutrição e combinações dessas modalidades no LOPO.
Não foram treinados modelos exclusivos por participante.

O `risk_score` soma cinco critérios: três associados à hiperglicemia e dois à
ausência do sensor. Ele não usa cetonas, pH, bicarbonato, hospitalização ou
diagnóstico clínico.

## Métricas

A regressão reporta MAE, RMSE e R². A análise classificatória é secundária:
transforma o `risk_score` em classe binária com `risk_score >= 1` e reporta
precisão, recall, F1, acurácia balanceada e ROC-AUC.

Essas métricas avaliam o proxy definido nesta pesquisa. Não devem ser
interpretadas como validação clínica de DKA.

## Arquivos principais

- `inspect_manchester_data.py`: inventário da base.
- `preprocess_manchester.py`: normalização e criação da grade processada.
- `audit_manchester_alignment.py`: auditoria multimodal.
- `audit_temporal_windows.py`: auditoria cronológica das janelas.
- `train_manchester_baseline.py`: baseline temporal com três modelos.
- `validate_manchester_lopo.py`: validação leave-one-participant-out.
- `analyze_lopo_uncertainty.py`: bootstrap de incerteza e análise de erros por
  participante a partir das previsões LOPO.
- `tune_manchester_nested_lopo.py`: fine-tuning nested LOPO e comparação
  multimodal com imputação restrita ao treino.
- `run_complete_case_experiments.py`: comparações temporais e LOPO de grupos
  de atributos e combinações em coortes com dados observados.
- `run_proxy_formula_ablation.py`: ablação de atributos da fórmula do proxy,
  com seleção de modelo em validação temporal e LOPO.
- `analyze_therapy_subgroups.py`: métricas macro por participante para os
  perfis MDI e bomba, diferenças pareadas e bootstrap por grupo terapêutico.
- `generate_analysis_figures.py`: figuras reproduzíveis para os relatórios.
- `search_feature_combinations.py`: busca de combinações multimodais.
- `tests/`: testes de regressão dos pipelines experimentais.
- `requirements.txt`: dependências Python.
