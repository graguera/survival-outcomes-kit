# survival-outcomes-kit

Kit em Python para análises de sobrevivência orientadas a negócio, com foco em uso prático para **retorno**, **cancelamento**, **churn**, **reativação** ou qualquer outro evento temporal binário.

A proposta é separar a parte realmente reaproveitável da análise em funções genéricas, para que o mesmo pacote funcione em contextos diferentes sem ficar preso à linguagem de "retorno".

## O que o pacote cobre

- Kaplan–Meier geral
- Kaplan–Meier estratificado por variável categórica ou booleana
- opção de gráfico adicional de **probabilidade remanescente** (`show_remaining_prob=False` por padrão)
- fallback automático para gráfico geral quando `breakdown=None`
- tabela de variáveis ordenadas por impacto via Cox Proportional Hazards
- auditoria das variáveis removidas por constância, raridade, separação e colinearidade
- relatório de horizonte observado por nível de variável
- nomenclatura genérica para diferentes objetivos de negócio

## Estrutura sugerida do repositório

```text
survival-outcomes-kit/
├── README.md
├── requirements.txt
├── src/
│   └── survival_outcomes_kit/
│       ├── __init__.py
│       └── analysis.py
├── examples/
│   └── basic_usage.py
└── tests/
    └── test_smoke.py
```

## Instalação

```bash
pip install -r requirements.txt
```

Ou em modo editável:

```bash
pip install -e .
```

## Dependências

- pandas
- numpy
- matplotlib
- scipy
- statsmodels

## Exemplo rápido

```python
from survival_outcomes_kit.analysis import (
    km_stratified_report,
    fit_cox_impact_model,
    horizon_by_segment_report,
)

# 1) Kaplan-Meier geral
km_stratified_report(
    df=df,
    duration_col="intervalo_dias",
    event_col="tem_evento",
    event_label="evento",
    time_label="Dias desde a origem"
)

# 2) Kaplan-Meier estratificado
km_stratified_report(
    df=df,
    breakdown="sales_channel",
    duration_col="intervalo_dias",
    event_col="tem_evento",
    event_label="retorno",
    time_label="Dias desde a compra",
    show_remaining_prob=True,
    threshold=0.05,
)

# 3) Cox + tabela de impacto
cox_output = fit_cox_impact_model(
    df=df,
    duration_col="intervalo_dias",
    event_col="tem_evento",
)

impact_table = cox_output["impact_table"]
print(impact_table.head())

# 4) Horizonte observado por segmento
report = horizon_by_segment_report(
    df=df,
    duration_col="intervalo_dias",
    event_col="tem_evento",
    min_horizon=365,
)
```

## Filosofia de design

### 1. Linguagem genérica
Evitar nomes presos ao caso de uso. Em vez de `prob_retorno`, a API expõe `cumulative_event_probability`, enquanto os labels visuais podem ser customizados com `event_label="retorno"`, `event_label="cancelamento"`, `event_label="churn"` etc.

### 2. Breakdown opcional
A função principal de Kaplan–Meier aceita `breakdown=None`. Nesse caso, gera um gráfico geral, sem exigir uma coluna categórica.

### 3. Probabilidade remanescente opcional
O gráfico de probabilidade remanescente é útil, mas nem sempre necessário. Por isso, `show_remaining_prob=False` é o padrão.

### 4. Saída reutilizável
As funções retornam dataframes e metadados, não apenas plots. Isso facilita integração com notebooks, scripts, APIs e pipelines.

## Funções principais

### `km_stratified_report(...)`
Função principal para análise visual de Kaplan–Meier.

Principais comportamentos:
- se `breakdown=None`, gera **KM geral**
- se `breakdown` for informado, gera **KM por grupo**
- se `show_remaining_prob=True`, adiciona o segundo gráfico
- calcula log-rank global quando houver múltiplos grupos
- retorna tabelas úteis para reaproveitamento

### `fit_cox_impact_model(...)`
Ajusta um modelo de Cox PH e devolve:
- objeto do modelo
- objeto do resultado
- tabela de impactos ordenada
- dataframe modelado
- colunas finais utilizadas
- auditoria de remoções

### `horizon_by_segment_report(...)`
Mostra níveis de variáveis categóricas cujo histórico observado ainda não alcança um horizonte mínimo.

## Exemplo de interpretação

- `hazard_ratio > 1`: maior risco instantâneo de ocorrência do evento
- `hazard_ratio < 1`: menor risco instantâneo de ocorrência do evento
- em "retorno", isso pode significar "retorna antes"
- em "cancelamento", isso pode significar "cancela antes"

Por isso a interpretação textual deve sempre considerar o significado de `event_col` no caso de uso.

## Próximos passos recomendados

- adicionar `pyproject.toml`
- adicionar testes unitários para KM, log-rank e limpeza de variáveis
- separar módulo de predição (`predict_survival_probability`, `predict_conditional_event_probability`)
- documentar exemplos por caso de uso: retorno, churn, cancelamento

"# survival-outcomes-kit" 
