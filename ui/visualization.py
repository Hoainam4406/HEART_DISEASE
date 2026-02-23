"""
Visualization utilities for Explainable AI (XAI) using SHAP values.
Includes:
- SHAP bar chart (feature impact & direction)
- SHAP waterfall plot (decision mechanism)
- SHAP pie / donut chart (relative dominance)
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------
# Helper: convert SHAP dict to DataFrame
# ---------------------------------------------------------------------
def _shap_dict_to_df(feature_contribution: dict) -> pd.DataFrame:
    rows = []
    for k, v in feature_contribution.items():

        # 🔒 Defensive: ensure scalar
        if isinstance(v, (list, np.ndarray)):
            v = float(np.array(v).flatten()[0])
        else:
            v = float(v)

        rows.append({
            "Feature": k,
            "SHAP": v,
            "AbsSHAP": abs(v),
            "Direction": "Increase risk" if v > 0 else "Decrease risk",
        })

    return pd.DataFrame(rows)

# ---------------------------------------------------------------------
# 1. SHAP BAR CHART (What matters & direction)
# ---------------------------------------------------------------------
def plot_shap_bar(
    feature_contribution: dict,
    title: str = "Feature Impact (SHAP)",
) -> None:
    """
    Horizontal bar chart of SHAP values.
    - Length: strength of impact
    - Color: direction (increase vs decrease risk)
    """
    if not feature_contribution:
        st.warning("No SHAP data available.")
        return

    df = _shap_dict_to_df(feature_contribution)
    df = df.sort_values("AbsSHAP", ascending=True)

    fig = px.bar(
        df,
        x="SHAP",
        y="Feature",
        orientation="h",
        color="Direction",
        title=title,
        color_discrete_map={
            "Increase risk": "#ef4444",
            "Decrease risk": "#22c55e",
        },
    )

    fig.update_traces(
        hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>"
    )
    fig.update_layout(
        xaxis_title="SHAP value (→ increase | ← decrease risk)",
        yaxis_title="",
        height=420,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📊 View SHAP values"):
        st.dataframe(
            df[["Feature", "SHAP", "Direction"]].style.format(
                {"SHAP": "{:.5f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------
# 2. SHAP PIE / DONUT CHART (Which feature dominates)
# ---------------------------------------------------------------------
def plot_shap_pie(
    feature_contribution: dict,
    title: str = "Relative Feature Contribution (SHAP)",
) -> None:
    """
    Donut chart based on |SHAP| values.
    Shows relative dominance of features in the prediction.
    """
    if not feature_contribution:
        st.warning("No SHAP data available.")
        return

    df = _shap_dict_to_df(feature_contribution)
    total = df["AbsSHAP"].sum()
    df["Percent"] = df["AbsSHAP"] / total * 100

    fig = px.pie(
        df,
        names="Feature",
        values="Percent",
        hole=0.45,
        title=title,
    )

    fig.update_traces(
        texttemplate="%{label}<br>%{value:.1f}%",
        hovertemplate="<b>%{label}</b><br>%{value:.2f}%<extra></extra>",
    )
    fig.update_layout(
        height=420,
        showlegend=True,
    )

    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------
# 3. SHAP WATERFALL (How the decision is made)
# ---------------------------------------------------------------------
def plot_shap_waterfall(
    feature_contribution: dict,
    base_value: float,
    title: str = "SHAP Waterfall Explanation",
) -> None:
    """
    Waterfall plot explaining how each feature moves the prediction
    from the base value to the final output.
    """
    if not feature_contribution:
        st.warning("No SHAP data available.")
        return

    df = _shap_dict_to_df(feature_contribution)
    df = df.sort_values("AbsSHAP", ascending=False)

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=["relative"] * len(df),
            y=df["Feature"],
            x=df["SHAP"],
            base=base_value,
            increasing={"marker": {"color": "#ef4444"}},
            decreasing={"marker": {"color": "#22c55e"}},
            connector={"line": {"color": "rgba(0,0,0,0.3)"}},
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="SHAP contribution",
        yaxis_title="",
        height=460,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)
