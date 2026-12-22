from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from predictor import load_model, predict_companies, FEATURES
from ui import apply_style, render_dashboard, render_risk_meter


# ==================== PAGE CONFIGURATION ====================

st.set_page_config(
    page_title="BizRescue",
    page_icon="📊",
    layout="wide"
)
apply_style()

# ==================== LOAD PROJECT RESOURCES ====================

@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_dictionary():

    return pd.read_csv(
        ROOT / "docs" / "feature_dictionary.csv"
    )


@st.cache_data
def get_training_data():

    return pd.read_csv(
        ROOT / "data" / "train.csv"
    )


@st.cache_data
def get_final_metrics():

    return pd.read_csv(
        ROOT / "results" / "final_test" / "final_metrics.csv"
    )


try:

    model, config = get_model()
    dictionary = get_dictionary()
    metrics = get_final_metrics()

except Exception as error:

    st.error(f"Unable to load project resources: {error}")
    st.stop()


THRESHOLD = float(config["threshold"])

final_metrics = metrics.loc[
    metrics["Model"] == f"Random Forest - {THRESHOLD:.2f}"
].iloc[0]


# ==================== SIDEBAR ====================

with st.sidebar:

    st.title("BizRescue")

    st.caption("Corporate Bankruptcy Decision Support")

    st.divider()

    page = st.radio(

        "Navigation",

        [
            "Dashboard",
            "Company Analysis",
            "Batch Prediction",
            "Model Performance",
            "Data Dictionary"
        ]

    )

    st.divider()

    st.subheader("Model Configuration")

    st.write("**Model:** Random Forest")

    st.write("**Features:** 64")

    st.write(f"**Threshold:** {THRESHOLD:.2f}")

    st.write("**Prediction horizon:** One year")

    st.divider()

    st.caption(
        "Academic Machine Learning Project"
    )


# ==================== HELPER FUNCTIONS ====================

def show_image(relative_path):

    image_path = ROOT / relative_path

    if image_path.exists():

        st.image(
            str(image_path),
            width="stretch"
        )


def show_disclaimer():

    st.caption(
        "Academic decision-support prototype. "
        "Risk scores are not calibrated bankruptcy "
        "probabilities. Decisions require human review."
    )


def show_prediction(result):

    score = float(result["Risk_Score"])

    prediction = int(result["Predicted_Class"])

    st.divider()

    st.subheader("Assessment Result")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Model Risk Score",
            f"{score:.4f}"
        )

    with col2:

        st.metric(
            "Decision Threshold",
            f"{THRESHOLD:.2f}"
        )

    with col3:

        st.metric(
            "Predicted Class",
            prediction
        )

    render_risk_meter(score, THRESHOLD)

    if prediction == 1:

        st.warning(
            "Review Required — The company is flagged "
            "for further financial assessment."
        )

    else:

        st.success(
            "No Alert — The model score is below "
            "the selected decision threshold."
        )

    missing = int(result["Missing_Features"])

    st.write(
        f"Missing financial features: {missing} / 64"
    )

    if missing / 64 > 0.20:

        st.warning(
            "High missingness may reduce prediction "
            "reliability. Verify the financial inputs."
        )

    show_disclaimer()


# ==================== DASHBOARD ====================

# ==================== DASHBOARD ====================

if page == "Dashboard":

    render_dashboard(
        metrics,
        final_metrics,
        THRESHOLD
    )

    show_disclaimer()

# ==================== SINGLE COMPANY ANALYSIS ====================

elif page == "Company Analysis":

    st.title("Company Risk Assessment")

    st.write(
        "Enter the company's financial indicators "
        "using the original dataset definitions."
    )

    mode = st.radio(

        "Input source",

        [
            "Manual entry",
            "Training example - Class 0",
            "Training example - Class 1"
        ],

        horizontal=True

    )

    if mode == "Manual entry":

        initial_values = pd.Series(
            np.nan,
            index=FEATURES
        )

    else:

        example_class = (
            0 if mode.endswith("0") else 1
        )

        train = get_training_data()

        initial_values = train.loc[
            train["class"] == example_class,
            FEATURES
        ].iloc[0]

        st.info(
            "This is a training-data example for "
            "demonstration only, not an independent test."
        )

    st.caption(
        "Enter decimal ratios as provided by the dataset. "
        "Leave unavailable values blank."
    )

    categories = dictionary["Category"].unique()

    with st.form("company_analysis_form"):

        tabs = st.tabs(list(categories))

        entered_values = {}

        for category, tab in zip(categories, tabs):

            with tab:

                table = dictionary.loc[
                    dictionary["Category"] == category,
                    ["Feature", "Name", "Formula"]
                ].copy()

                table["Value"] = table["Feature"].map(
                    initial_values
                ).astype(float)

                edited = st.data_editor(

                    table,

                    hide_index=True,

                    disabled=[
                        "Feature",
                        "Name",
                        "Formula"
                    ],

                    num_rows="fixed",

                    width="stretch",

                    column_config={

                        "Value": st.column_config.NumberColumn(
                            "Financial value",
                            format="%.8g"
                        )

                    },

                    key=f"{mode}_{category}"

                )

                entered_values.update(

                    dict(
                        zip(
                            edited["Feature"],
                            edited["Value"]
                        )
                    )

                )

        submitted = st.form_submit_button(

            "Analyze Company",

            type="primary"

        )

    if submitted:

        try:

            input_data = pd.DataFrame(
                [entered_values],
                columns=FEATURES
            )

            result = predict_companies(
                input_data,
                model,
                config
            )

            show_prediction(result.iloc[0])

        except ValueError as error:

            st.error(str(error))


# ==================== BATCH PREDICTION ====================

elif page == "Batch Prediction":

    st.title("Batch Company Analysis")

    st.write(
        "Upload a CSV containing financial indicators "
        "for multiple companies."
    )

    st.caption(
        "The file must contain Attr1 through Attr64. "
        "Do not include the class column."
    )

    col1, col2 = st.columns(2)

    template = pd.DataFrame(
        [{feature: np.nan for feature in FEATURES}]
    )

    with col1:

        st.download_button(

            "Download CSV Template",

            data=template.to_csv(index=False),

            file_name="bizrescue_template.csv",

            mime="text/csv"

        )

    with col2:

        train = get_training_data()

        example = pd.concat(
            [
                train.loc[train["class"] == 0, FEATURES].head(3),
                train.loc[train["class"] == 1, FEATURES].head(2)
            ],
            ignore_index=True
        )

        st.download_button(
            "Download Training Demo",
            data=example.to_csv(index=False),
            file_name="bizrescue_demo.csv",
            mime="text/csv"
        )

    uploaded = st.file_uploader(
        "Upload company data",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            data = pd.read_csv(
                uploaded,
                dtype=str
            )

            results = predict_companies(
                data,
                model,
                config
            )

            flagged = int(
                results["Predicted_Class"].sum()
            )

            a, b, c = st.columns(3)

            a.metric(
                "Companies Analyzed",
                len(results)
            )

            b.metric(
                "Review Required",
                flagged
            )

            c.metric(
                "No Alert",
                len(results) - flagged
            )

            if (
                results["Missing_Features"] / 64 > 0.20
            ).any():

                st.warning(
                    "Some companies have high missingness. "
                    "Review these records carefully."
                )

            st.subheader("Prediction Results")

            st.dataframe(
                results,
                hide_index=True,
                width="stretch"
            )

            st.download_button(

                "Download Prediction Results",

                data=results.to_csv(index=False),

                file_name="bizrescue_predictions.csv",

                mime="text/csv",

                type="primary"

            )

            show_disclaimer()

        except Exception as error:

            st.error(f"Unable to process file: {error}")


# ==================== MODEL PERFORMANCE ====================

elif page == "Model Performance":

    st.title("Model Performance and Experiments")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(

        [
            "Final Evaluation",
            "Model Comparison",
            "Feature Selection",
            "Model Complexity",
            "Robustness"
        ]

    )

    with tab1:

        st.subheader("Independent Test Results")

        st.dataframe(
            metrics.round(4),
            hide_index=True,
            width="stretch"
        )

        show_image(
            "results/final_test/confusion_matrices.png"
        )

        show_image(
            "results/final_test/roc_pr_curves.png"
        )

        show_image(
            "results/final_test/cost_comparison.png"
        )

    with tab2:

        st.subheader("Initial Classifier Comparison")

        show_image(
            "results/model_comparison/model_comparison.png"
        )

        show_image(
            "results/scaling/scaling_comparison.png"
        )

        show_image(
            "results/threshold/cost_comparison.png"
        )

    with tab3:

        st.subheader("Feature Selection Experiments")

        show_image(
            "results/feature_selection/"
            "feature_selection_comparison.png"
        )

    with tab4:

        st.subheader("Overfitting and Underfitting")

        show_image(
            "results/complexity/"
            "decision_tree_complexity.png"
        )

        show_image(
            "results/complexity/knn_complexity.png"
        )

    with tab5:

        st.subheader("Robustness Under Data Corruption")

        show_image(
            "results/robustness/robustness_comparison.png"
        )

        show_image(
            "results/robustness/robustness_cost.png"
        )

    show_disclaimer()


# ==================== DATA DICTIONARY ====================

elif page == "Data Dictionary":

    st.title("Financial Feature Dictionary")

    st.write(
        "Explore all 64 financial features used "
        "by the prediction model."
    )

    category = st.selectbox(

        "Financial category",

        ["All"] + list(
            dictionary["Category"].unique()
        )

    )

    query = st.text_input(
        "Search financial features"
    )

    filtered = dictionary.copy()

    if category != "All":

        filtered = filtered.loc[
            filtered["Category"] == category
        ]

    if query:

        mask = (

            filtered["Feature"].str.contains(
                query, case=False, regex=False
            )

            |

            filtered["Name"].str.contains(
                query, case=False, regex=False
            )

        )

        filtered = filtered.loc[mask]

    st.dataframe(

        filtered,

        hide_index=True,

        width="stretch"

    )

    with st.expander("Financial Abbreviations and Dataset Source"):

        documentation = (
            ROOT / "docs" / "data_dictionary.md"
        ).read_text(encoding="utf-8")

        st.markdown(documentation)

    st.download_button(

        "Download Feature Dictionary",

        data=dictionary.to_csv(index=False),

        file_name="feature_dictionary.csv",

        mime="text/csv"

    )