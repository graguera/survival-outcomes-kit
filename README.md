# survival-outcomes-kit

Biblioteca Python para análise de sobrevivência aplicada a problemas de negócio, como churn, cancelamento, recompra, reativação ou qualquer evento binário ao longo do tempo.

O pacote fornece funções reutilizáveis para análise exploratória e interpretação de modelos de sobrevivência, com foco em clareza analítica e padronização de workflows.

---

## Principais funcionalidades

- Kaplan–Meier (geral e estratificado)
- Comparação entre grupos com teste log-rank
- Probabilidade acumulada de ocorrência do evento
- Probabilidade remanescente (opcional)
- Modelo de Cox Proportional Hazards
- Tabela de variáveis ordenadas por impacto (hazard ratio)
- Auditoria automática de variáveis:
  - constância
  - raridade
  - separação perfeita
  - colinearidade
- Relatório de horizonte observado por segmento

---

## Estrutura esperada do dataframe

O pacote assume um dataframe com, no mínimo, duas colunas obrigatórias:

### 1. Coluna de duração (`duration_col`)
- Tipo: numérico
- Representa o tempo até o evento ou censura
- Exemplo: dias desde compra, dias desde assinatura

### 2. Coluna de evento (`event_col`)
- Tipo: binário (0 ou 1)
- 1 → evento ocorreu  
- 0 → censurado (evento ainda não ocorreu até o último ponto observado)

### Exemplo

```python
df = pd.DataFrame({
    "intervalo_dias": [10, 20, 30, 40],
    "tem_evento": [1, 0, 1, 0],
})
```

---

## Colunas opcionais

### Variáveis explicativas
- Numéricas, booleanas ou categóricas
- Usadas no modelo de Cox
- Categóricas são automaticamente transformadas em dummies

### Coluna de segmentação (`breakdown`)
- Usada em análises estratificadas
- Deve ser categórica ou booleana
- Exemplo: canal, região, tipo de cliente

---

## Instalação

```bash
pip install git+https://github.com/graguera/survival-outcomes-kit.git
```

```python
from survival_outcomes_kit.analysis import (
    kaplan_meier_curve,
    km_stratified_report,
    fit_cox_impact_model,
    variables_impact_table,
    horizon_by_segment_report,
)
```

---

## Exemplo de uso

```python
from survival_outcomes_kit.analysis import (
    km_stratified_report,
    fit_cox_impact_model,
)

# Kaplan–Meier geral
km_stratified_report(
    df=df,
    duration_col="intervalo_dias",
    event_col="tem_evento",
)

# Kaplan–Meier por grupo
km_stratified_report(
    df=df,
    breakdown="sales_channel",
    duration_col="intervalo_dias",
    event_col="tem_evento",
    show_remaining_prob=True,
)

# Modelo de Cox
cox_output = fit_cox_impact_model(
    df=df,
    duration_col="intervalo_dias",
    event_col="tem_evento",
)

impact_table = cox_output["impact_table"]
```

---

## Interpretação

- `hazard_ratio > 1` → maior risco instantâneo de ocorrência do evento  
- `hazard_ratio < 1` → menor risco instantâneo  

A interpretação depende do significado do evento:

- Retorno → “retorna mais rápido”
- Cancelamento → “cancela mais rápido”
- Churn → “abandona mais rápido”

---

## Design

- API genérica (não dependente de um único caso de uso)
- Funções retornam dataframes além de plots
- Componentes reutilizáveis para análise exploratória e modelagem

