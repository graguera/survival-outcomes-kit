import pandas as pd

from survival_outcomes_kit.analysis import fit_cox_impact_model, km_stratified_report


def test_km_report_runs():
    df = pd.DataFrame(
        {
            "intervalo_dias": [10, 20, 30, 40, 50, 60],
            "tem_evento": [1, 1, 0, 1, 0, 1],
            "grupo": ["A", "A", "A", "B", "B", "B"],
        }
    )
    output = km_stratified_report(
        df=df,
        duration_col="intervalo_dias",
        event_col="tem_evento",
        breakdown="grupo",
        min_n=2,
        show_remaining_prob=False,
    )
    assert "summary" in output



def test_cox_runs():
    df = pd.DataFrame(
        {
            "intervalo_dias": [10, 20, 30, 40, 50, 60, 70, 80],
            "tem_evento": [1, 1, 0, 1, 0, 1, 0, 1],
            "grupo": ["A", "A", "A", "B", "B", "B", "B", "A"],
            "flag": [1, 0, 1, 0, 1, 0, 1, 0],
        }
    )
    output = fit_cox_impact_model(df, "intervalo_dias", "tem_evento")
    assert "impact_table" in output
