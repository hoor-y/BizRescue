import streamlit as st


def apply_style():

    st.markdown(
        """
<style>

.stApp {
    background: #F3F6F7;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E1E8EB;
}

[data-testid="stSidebar"] h1 {
    color: #0F766E;
    font-weight: 800;
    letter-spacing: -1px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    border-radius: 9px;
    padding: 8px 12px;
    transition: background 0.2s;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #EAF4F2;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #E0F1ED;
    font-weight: 600;
}

h1, h2, h3 {
    letter-spacing: -0.035em;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1E8EB;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 3px 12px rgba(17, 54, 68, 0.04);
}

[data-testid="stForm"] {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 20px;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.br-hero {
    background: linear-gradient(
        120deg, #113644, #175A5C
    );
    border-radius: 20px;
    padding: 32px;
    margin-bottom: 24px;
    color: white;
}

.br-brand {
    color: #9CE4D8;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.08em;
    margin-bottom: 14px;
}

.br-hero-title {
    font-size: clamp(26px, 3vw, 40px);
    line-height: 1.2;
    font-weight: 750;
    color: white;
    margin-bottom: 12px;
}

.br-hero-description {
    color: #CBE4E2;
    font-size: 15px;
    line-height: 1.6;
    max-width: 670px;
}

.br-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 24px;
}

.br-kpi {
    background: white;
    border-radius: 16px;
    border: 1px solid #E1E8EB;
    padding: 20px;
    min-width: 0;
    box-shadow: 0 3px 12px rgba(17,54,68,0.04);
}

.br-kpi-label {
    color: #576D75;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 10px;
}

.br-kpi-value {
    color: #183337;
    font-weight: 750;
    font-size: clamp(24px, 2.4vw, 34px);
    letter-spacing: -0.04em;
}

.br-kpi-note {
    color: #60757B;
    font-size: 12px;
    margin-top: 9px;
}

.br-dashboard-grid {
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 20px;
}

.br-panel {
    background: #FFFFFF;
    padding: 24px;
    border: 1px solid #E1E8EB;
    border-radius: 16px;
    margin-bottom: 18px;
    min-width: 0;
}

.br-panel-title {
    font-size: 20px;
    color: #183337;
    font-weight: 700;
    margin-bottom: 22px;
}

.br-cost-row {
    margin-bottom: 20px;
}

.br-cost-label {
    display: flex;
    justify-content: space-between;
    color: #183337;
    font-size: 14px;
    margin-bottom: 8px;
}

.br-cost-track {
    width: 100%;
    height: 15px;
    border-radius: 5px;
    background: #EAF0F2;
    overflow: hidden;
}

.br-cost-fill {
    height: 100%;
    border-radius: 5px;
}

.br-outcome {
    display: flex;
    justify-content: space-between;
    border-bottom: 1px solid #E8EFF0;
    padding: 12px 0;
    font-size: 14px;
    color: #42616A;
}

.br-outcome strong {
    color: #183337;
}

.br-detection {
    color: #0F766E;
    font-size: 35px;
    font-weight: 800;
    margin-bottom: 6px;
}

.br-muted {
    color: #60757B;
    font-size: 13px;
    line-height: 1.6;
}

.br-risk-panel {
    background: white;
    border: 1px solid #E1E8EB;
    border-radius: 16px;
    padding: 22px;
    margin: 16px 0;
}

.br-risk-track {
    height: 20px;
    width: 100%;
    background: #E6EDEE;
    border-radius: 6px;
    position: relative;
    margin-top: 20px;
}

.br-risk-fill {
    height: 100%;
    border-radius: 6px;
}

.br-threshold-marker {
    position: absolute;
    top: -8px;
    height: 36px;
    width: 3px;
    background: #183337;
    border-radius: 2px;
}

.br-scale {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    color: #60757B;
    margin-top: 10px;
}

@media (max-width: 1050px) {

    .br-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .br-dashboard-grid {
        grid-template-columns: 1fr;
    }

}

@media (max-width: 600px) {

    .br-kpi-grid {
        grid-template-columns: 1fr;
    }

    .br-hero {
        padding: 24px;
    }

}

</style>
        """,
        unsafe_allow_html=True
    )


def render_dashboard(metrics, final_metrics, threshold):

    baseline_cost = float(
        metrics.loc[
            metrics["Model"] == "Baseline",
            "Cost"
        ].iloc[0]
    )

    default_cost = float(
        metrics.loc[
            metrics["Model"] == "Random Forest - 0.50",
            "Cost"
        ].iloc[0]
    )

    selected_cost = float(final_metrics["Cost"])

    reduction = 1 - selected_cost / baseline_cost

    tp = int(final_metrics["TP"])
    tn = int(final_metrics["TN"])
    fp = int(final_metrics["FP"])
    fn = int(final_metrics["FN"])

    total = tp + tn + fp + fn
    bankrupt = tp + fn

    detection_rate = tp / bankrupt * 100

    # Header

    st.markdown(
        f"""
<div class="br-hero">
<div class="br-brand">BIZRESCUE / RISK INTELLIGENCE</div>
<div class="br-hero-title">Corporate Bankruptcy Screening</div>
<div class="br-hero-description">
Machine learning decision support powered by the
selected Random Forest model, 64 financial indicators,
and a cost-optimized threshold of {threshold:.2f}.
</div>
</div>
        """,
        unsafe_allow_html=True
    )

    # KPI cards

    kpis = [

        (
            "Test Accuracy",
            f"{final_metrics['Accuracy']:.2%}",
            "Independent holdout evaluation"
        ),

        (
            "ROC-AUC",
            f"{final_metrics['ROC-AUC']:.2%}",
            "Ranking performance"
        ),

        (
            "Bankruptcy Recall",
            f"{final_metrics['Recall']:.2%}",
            f"{tp} of {bankrupt} bankruptcies detected"
        ),

        (
            "Error Cost Reduction",
            f"{reduction:.2%}",
            "Compared with majority baseline"
        )

    ]

    cards = ""

    for label, value, note in kpis:

        cards += (
            f'<div class="br-kpi">'
            f'<div class="br-kpi-label">{label}</div>'
            f'<div class="br-kpi-value">{value}</div>'
            f'<div class="br-kpi-note">{note}</div>'
            f'</div>'
        )

    st.markdown(

        f'<div class="br-kpi-grid">{cards}</div>',

        unsafe_allow_html=True

    )

    # Cost comparison bars

    cost_cases = [

        ("Baseline", baseline_cost, "#A7B5C2"),

        ("Random Forest - 0.50", default_cost, "#5B8AA0"),

        (
            f"BizRescue - {threshold:.2f}",
            selected_cost,
            "#0F766E"
        )

    ]

    max_cost = max(
        baseline_cost,
        default_cost,
        selected_cost,
        1
    )

    cost_bars = ""

    for label, cost, color in cost_cases:

        width = cost / max_cost * 100

        cost_bars += (
            f'<div class="br-cost-row">'
            f'<div class="br-cost-label">'
            f'<span>{label}</span>'
            f'<strong>{cost:.0f}</strong>'
            f'</div>'
            f'<div class="br-cost-track">'
            f'<div class="br-cost-fill" '
            f'style="width:{width}%;background:{color}">'
            f'</div></div></div>'
        )

    st.markdown(
        f"""
<div class="br-dashboard-grid">

<div class="br-panel">
<div class="br-panel-title">Decision Cost Analysis</div>
{cost_bars}
<div class="br-muted">
Error costs use assumed weights: false positive = 1,
false negative = 5. Costs are not monetary amounts.
</div>
</div>

<div class="br-panel">
<div class="br-panel-title">Independent Test Outcomes</div>

<div class="br-detection">{tp} / {bankrupt}</div>
<div class="br-muted">Actual bankruptcies detected</div>

<div class="br-cost-track"
     style="margin-top:12px;margin-bottom:15px;">
<div class="br-cost-fill"
     style="width:{detection_rate}%;background:#0F766E;">
</div>
</div>

<div class="br-outcome">
<span>Test records</span><strong>{total}</strong>
</div>

<div class="br-outcome">
<span>Correct non-bankrupt classifications</span>
<strong>{tn}</strong>
</div>

<div class="br-outcome">
<span>False alerts</span><strong>{fp}</strong>
</div>

<div class="br-outcome">
<span>Missed bankruptcies</span><strong>{fn}</strong>
</div>

</div>

</div>
        """,
        unsafe_allow_html=True
    )


def render_risk_meter(score, threshold):

    score = max(0.0, min(float(score), 1.0))

    color = (
        "#D97706" if score >= threshold else "#0F766E"
    )

    st.markdown(
        f"""
<div class="br-risk-panel">

<div class="br-panel-title">Model Risk Score</div>

<div style="display:flex;justify-content:space-between;">
<strong style="font-size:29px;color:{color};">
{score:.4f}
</strong>
<span class="br-muted">
Decision threshold: {threshold:.2f}
</span>
</div>

<div class="br-risk-track"
     role="img"
     aria-label="Risk score {score:.4f}, threshold {threshold:.2f}">

<div class="br-risk-fill"
     style="width:{score * 100}%;background:{color};">
</div>

<div class="br-threshold-marker"
     style="left:{threshold * 100}%;">
</div>

</div>

<div class="br-scale">
<span>0.00</span>
<span>1.00</span>
</div>

<div class="br-muted" style="margin-top:12px;">
The dark marker represents the fixed decision threshold.
The model score is not a calibrated bankruptcy probability.
</div>

</div>
        """,
        unsafe_allow_html=True
    )