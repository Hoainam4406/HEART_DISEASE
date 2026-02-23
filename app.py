import streamlit as st

from services.heart_service import predict_heart
from services.stroke_service import map_heart_to_stroke, predict_stroke
from services.diabetes_service import map_heart_to_diabetes, predict_diabetes
from services.xai_text import explain_risk, explain_recommendation, build_xai_summary
from ui import visualization as ui_viz

# -----------------------------------------------------------------------------
# Page config (must be first Streamlit command)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Hệ thống Đánh giá Nguy cơ Y tế",
    page_icon="🏥",
    layout="wide",
)

# -----------------------------------------------------------------------------
# Session state: single init so results and toggles persist across reruns
# -----------------------------------------------------------------------------
def _init_session_state():
    defaults = {
        "heart_result": None,
        "stroke_result": None,
        "diabetes_result": None,
        "stroke_input": None,
        "diabetes_input": None,
        "show_stroke_extra": False,
        "show_diabetes_extra": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_session_state()

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <h1 style="text-align:center">🏥 Hệ thống Đánh giá Nguy cơ Y tế</h1>
    <p style="text-align:center">Tim mạch • Đột quỵ • Tiểu đường</p>
    """,
    unsafe_allow_html=True,
)
st.divider()

# -----------------------------------------------------------------------------
# Sidebar: patient and heart inputs only (no processing here)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("📋 Thông tin Bệnh nhân")

    age = st.number_input("Tuổi", 18, 100, 50, key="sidebar_age")
    sex = st.selectbox("Giới tính", ["Nam", "Nữ"], key="sidebar_sex")

    st.subheader("❤️ Tim mạch")

    chest_pain_type = st.selectbox("Loại đau ngực", ["TA", "ATA", "NAP", "ASY"], key="sidebar_cp")
    resting_bp = st.number_input("Huyết áp nghỉ", 80, 200, 120, key="sidebar_resting_bp")
    cholesterol = st.number_input("Cholesterol", 100, 400, 200, key="sidebar_chol")
    fasting_bs = st.selectbox("Đường huyết đói > 120 mg/dl", ["Không", "Có"], key="sidebar_fbs")
    resting_ecg = st.selectbox("ECG nghỉ", ["Normal", "ST", "LVH"], key="sidebar_restecg")
    max_hr = st.number_input("Nhịp tim tối đa", 60, 220, 150, key="sidebar_max_hr")
    exercise_angina = st.selectbox("Đau khi gắng sức", ["N", "Y"], key="sidebar_exang")
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0, key="sidebar_oldpeak")
    st_slope = st.selectbox("ST slope", ["Up", "Flat", "Down"], key="sidebar_slope")
    ca = st.number_input("Số mạch máu chính (ca)", 0, 4, 0, key="sidebar_ca")
    thal = st.selectbox("Thalassemia (thal)", ["Normal", "Fixed defect", "Reversible defect"], key="sidebar_thal")

# -----------------------------------------------------------------------------
# Build heart input dict from sidebar values
# -----------------------------------------------------------------------------
heart_input = {
    "age": age,
    "sex": 1 if sex == "Nam" else 0,
    "cp": ["TA", "ATA", "NAP", "ASY"].index(chest_pain_type),
    "trestbps": resting_bp,
    "chol": cholesterol,
    "fbs": 1 if fasting_bs == "Có" else 0,
    "restecg": ["Normal", "ST", "LVH"].index(resting_ecg),
    "thalach": max_hr,
    "exang": 0 if exercise_angina == "N" else 1,
    "oldpeak": oldpeak,
    "slope": ["Up", "Flat", "Down"].index(st_slope),
    "ca": ca,
    "thal": ["Normal", "Fixed defect", "Reversible defect"].index(thal),
}

# -----------------------------------------------------------------------------
# Prediction: button only toggles "run"; computation runs once per click
# Results stored in session_state so they persist and do not disappear on rerun
# -----------------------------------------------------------------------------
if st.button("🚀 Đánh giá nguy cơ", type="primary", key="btn_run_prediction"):
    st.session_state.heart_result = predict_heart(heart_input)
    st.session_state.stroke_input = map_heart_to_stroke(
        heart_input,
        st.session_state.heart_result["risk"],
    )
    st.session_state.stroke_result = predict_stroke(st.session_state.stroke_input)
    st.session_state.diabetes_input = map_heart_to_diabetes(heart_input)
    st.session_state.diabetes_result = predict_diabetes(st.session_state.diabetes_input)

# -----------------------------------------------------------------------------
# Render: results only when present; clear hierarchy per condition
# -----------------------------------------------------------------------------

if st.session_state.heart_result:
    r = st.session_state.heart_result

    st.markdown("### ❤️ Nguy cơ Tim mạch")
    st.metric("Xác suất", f"{r['risk']*100:.1f}%")
    st.write(f"**Mức độ:** {r['risk_level']}")
    st.write(explain_recommendation(r["risk"], "tim mạch"))

    xai_summary = build_xai_summary(r, "tim mạch")
    with st.expander("📝 Diễn giải XAI dễ hiểu", expanded=False):
        st.info(xai_summary.get("patient_status", ""))

    # ===== XAI =====
    xai = r.get("xai") or {}
    contrib = xai.get("feature_contribution")
    base_value = xai.get("base_value")

    if not contrib:
        st.info("ℹ️ Chưa có dữ liệu giải thích mô hình (SHAP).")
    else:
        st.subheader("🔍 Explainable AI (SHAP)")

        with st.expander("📊 Feature impact (SHAP Bar Chart)", expanded=False):
            ui_viz.plot_shap_bar(
                contrib,
                title="Feature impact on Heart Disease Prediction (SHAP)"
            )
            st.caption(xai_summary.get("chart_explanations", {}).get("bar", ""))
            st.info(xai_summary.get("chart_summaries", {}).get("bar", ""))

        with st.expander("🥧 Relative Feature Contribution (SHAP Pie Chart)", expanded=False):
            ui_viz.plot_shap_pie(
                contrib,
                title="Relative Feature Contribution"
            )
            st.caption(xai_summary.get("chart_explanations", {}).get("pie", ""))
            st.info(xai_summary.get("chart_summaries", {}).get("pie", ""))

        with st.expander("🌊 Feature impact (SHAP Waterfall)", expanded=False):
            if base_value is not None:
                ui_viz.plot_shap_waterfall(
                    contrib,
                    base_value,
                    title="SHAP Waterfall – Prediction Explanation"
                )
            st.caption(xai_summary.get("chart_explanations", {}).get("waterfall", ""))
            st.info(xai_summary.get("chart_summaries", {}).get("waterfall", ""))

    st.divider()


if st.session_state.stroke_result:
    r = st.session_state.stroke_result
    st.markdown("### 🧠 Nguy cơ Đột quỵ")
    st.metric("Xác suất", f"{r['risk']*100:.1f}%")
    st.write(explain_risk(r, "đột quỵ"))
    st.write(explain_recommendation(r["risk"], "đột quỵ"))

    xai_summary = build_xai_summary(r, "đột quỵ")
    with st.expander("📝 Diễn giải XAI dễ hiểu", expanded=False):
        st.info(xai_summary.get("patient_status", ""))
    
    xai = r.get("xai", {})
    contrib = xai.get("feature_contribution")
    base_value = xai.get("base_value")

    if contrib:
        with st.expander("📊 Stroke – Feature impact (SHAP Bar)", expanded=False):
            ui_viz.plot_shap_bar(
                contrib,
                title="Stroke – SHAP Feature Impact"
            )
            st.caption(xai_summary.get("chart_explanations", {}).get("bar", ""))
            st.info(xai_summary.get("chart_summaries", {}).get("bar", ""))

        with st.expander("📊 Stroke – Relative Feature Contribution", expanded=False):
            ui_viz.plot_shap_pie(
                contrib,
                title="Stroke – Relative Contribution"
            )
            st.caption(xai_summary.get("chart_explanations", {}).get("pie", ""))
            st.info(xai_summary.get("chart_summaries", {}).get("pie", ""))

        with st.expander("📊 Stroke – SHAP Waterfall", expanded=False):
            if base_value is not None:
                ui_viz.plot_shap_waterfall(
                    contrib,
                    base_value,
                    title="Stroke – SHAP Waterfall Explanation"
                )
            st.caption(xai_summary.get("chart_explanations", {}).get("waterfall", ""))
            st.info(xai_summary.get("chart_summaries", {}).get("waterfall", ""))

    if r.get("missing_features"):
        st.warning(
            "⚠️ Để kết quả dự đoán chính xác hơn, hãy bổ sung thêm: "
            + ", ".join(r["missing_features"])
        )
        if st.button("➕ Nhập thêm thông tin đột quỵ", key="btn_show_stroke_extra"):
            st.session_state.show_stroke_extra = True
            st.rerun()
    st.divider()

# Stroke extra input: toggle state only; no recompute until "Cập nhật" is clicked
if st.session_state.show_stroke_extra:
    with st.expander("🧠 Thông tin bổ sung cho Đột quỵ", expanded=True):
        st.info("💡 Chọn **-1** cho các trường bạn không biết hoặc không muốn nhập")
        
        hypertension = st.selectbox("Tăng huyết áp", [-1, 0, 1], key="stroke_hypertension")
        heart_disease = st.selectbox("Bệnh tim", [-1, 0, 1], key="stroke_heart_disease")
        bmi = st.number_input("BMI (-1 nếu không biết)", -1.0, 60.0, -1.0, key="stroke_bmi")
        avg_glucose = st.number_input("Glucose TB (-1 nếu không biết)", -1.0, 300.0, -1.0, key="stroke_avg_glucose")
        smoking_status = st.selectbox(
            "Tình trạng hút thuốc",
            ["never smoked", "formerly smoked", "smokes", "Unknown"],
            key="stroke_smoking"
        )

        ever_married = st.selectbox(
            "Tình trạng hôn nhân",
            ["No", "Yes"],
            key="stroke_married"
        )

        work_type = st.selectbox(
            "Loại công việc",
            ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
            key="stroke_work_type"
        )

        residence_type = st.selectbox(
            "Nơi cư trú",
            ["Rural", "Urban"],
            key="stroke_residence"
        )


        if st.button("🔄 Cập nhật dự đoán Đột quỵ", key="btn_update_stroke"):
            if st.session_state.stroke_input is None:
                st.session_state.stroke_input = {}
            st.session_state.stroke_input.update({
                "hypertension": hypertension,
                "heart_disease": heart_disease,
                "bmi": bmi,
                "avg_glucose_level": avg_glucose,
                "ever_married": ever_married,
                "work_type": work_type,
                "Residence_type": residence_type,
                "smoking_status": smoking_status,
            })
            st.session_state.stroke_result = predict_stroke(st.session_state.stroke_input)
            st.success("✅ Đã cập nhật dự đoán đột quỵ")
            st.rerun()

if st.session_state.diabetes_result:
    r = st.session_state.diabetes_result

    st.markdown("### 🩸 Nguy cơ Tiểu đường")
    st.metric("Xác suất", f"{r['risk']*100:.1f}%")
    st.write(explain_risk(r, "tiểu đường"))
    st.write(explain_recommendation(r["risk"], "tiểu đường"))

    xai_summary = build_xai_summary(r, "tiểu đường")
    with st.expander("📝 Diễn giải XAI dễ hiểu", expanded=False):
        st.info(xai_summary.get("patient_status", ""))

    xai = r.get("xai", {})
    contrib = xai.get("feature_contribution")
    base_value = xai.get("base_value")



    if contrib:
        with st.expander("📊 Feature impact (SHAP Bar Chart)", expanded=False):
            ui_viz.plot_shap_bar(
                contrib,
                title="Diabetes – SHAP Feature Impact"
            )
            st.caption(xai_summary.get("chart_explanations", {}).get("bar", ""))
            st.info(xai_summary.get("chart_summaries", {}).get("bar", ""))

        with st.expander("📊 Relative Feature Contribution", expanded=False):
            ui_viz.plot_shap_pie(
                contrib,
                title="Diabetes – Relative Contribution"
            )
            st.caption(xai_summary.get("chart_explanations", {}).get("pie", ""))
            st.info(xai_summary.get("chart_summaries", {}).get("pie", ""))

        with st.expander("📊 SHAP Waterfall", expanded=False):
            if base_value is not None:
                ui_viz.plot_shap_waterfall(
                    contrib,
                    base_value,
                    title="Diabetes – SHAP Waterfall Explanation"
                )
            st.caption(xai_summary.get("chart_explanations", {}).get("waterfall", ""))
            st.info(xai_summary.get("chart_summaries", {}).get("waterfall", ""))
    
    if r.get("missing_features"):
        st.warning(
            "⚠️ Để kết quả dự đoán chính xác hơn, hãy bổ sung thêm: "
            + ", ".join(r["missing_features"])
        )
        if st.button("➕ Nhập thêm thông tin tiểu đường", key="btn_show_diabetes_extra"):
            st.session_state.show_diabetes_extra = True
            st.rerun()
    st.divider()

# Diabetes extra input: guard against None before .update()
if st.session_state.show_diabetes_extra:
    with st.expander("🩸 Thông tin bổ sung cho Tiểu đường", expanded=True):
        st.info("💡 Nhập **-1** cho các trường bạn không biết hoặc không muốn nhập")
        
        pregnancies = st.number_input("Pregnancies (-1 nếu không biết)", -1, 20, -1, key="diabetes_pregnancies")
        glucose = st.number_input("Glucose (-1 nếu không biết)", -1, 300, -1, key="diabetes_glucose")
        bp = st.number_input("BloodPressure (-1 nếu không biết)", -1, 140, -1, key="diabetes_bp")
        skin = st.number_input("SkinThickness (-1 nếu không biết)", -1, 100, -1, key="diabetes_skin")
        insulin = st.number_input("Insulin (-1 nếu không biết)", -1, 900, -1, key="diabetes_insulin")
        bmi = st.number_input("BMI (-1 nếu không biết)", -1.0, 60.0, -1.0, key="diabetes_bmi")
        dpf = st.number_input("DiabetesPedigreeFunction (-1 nếu không biết)", -1.0, 3.0, -1.0, key="diabetes_dpf")

        if st.button("🔄 Cập nhật dự đoán Tiểu đường", key="btn_update_diabetes"):
            if st.session_state.diabetes_input is None:
                st.session_state.diabetes_input = {}
            st.session_state.diabetes_input.update({
                "Pregnancies": pregnancies,
                "Glucose": glucose,
                "BloodPressure": bp,
                "SkinThickness": skin,
                "Insulin": insulin,
                "BMI": bmi,
                "DiabetesPedigreeFunction": dpf,
            })
            st.session_state.diabetes_result = predict_diabetes(st.session_state.diabetes_input)
            st.success("✅ Đã cập nhật dự đoán tiểu đường")
            st.rerun()
