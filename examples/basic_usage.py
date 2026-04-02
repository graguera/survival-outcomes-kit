from survival_outcomes_kit.analysis import fit_cox_impact_model, km_stratified_report


def run_example(df):
    km_stratified_report(
        df=df,
        duration_col="intervalo_dias",
        event_col="tem_evento",
        breakdown=None,
        event_label="evento",
        time_label="Dias desde a origem",
    )

    km_stratified_report(
        df=df,
        duration_col="intervalo_dias",
        event_col="tem_evento",
        breakdown="sales_channel",
        event_label="evento",
        time_label="Dias desde a origem",
        show_remaining_prob=True,
    )

    cox_output = fit_cox_impact_model(
        df=df,
        duration_col="intervalo_dias",
        event_col="tem_evento",
        event_positive_label="evento ocorre antes",
        event_negative_label="evento ocorre depois",
    )

    return cox_output["impact_table"]
