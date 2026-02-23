"""
Text explanations for risk and recommendations.
Supports feature_contribution at top level or under result["xai"].
Includes human-readable XAI summaries and chart explanations.
"""
# disease_name used for display only (e.g. "tim mạch", "đột quỵ", "tiểu đường")


def _get_feature_contribution(result: dict) -> dict:
    """Extract feature_contribution from result or result["xai"]."""
    out = result.get("feature_contribution") or {}
    if not out and result.get("xai"):
        out = (result["xai"] or {}).get("feature_contribution") or {}
    return out if isinstance(out, dict) else {}


_FEATURE_LABELS = {
    "heart": {
        "age": "Tuổi",
        "sex": "Giới tính",
        "cp": "Loại đau ngực",
        "trestbps": "Huyết áp nghỉ",
        "chol": "Cholesterol",
        "fbs": "Đường huyết đói",
        "restecg": "ECG nghỉ",
        "thalach": "Nhịp tim tối đa",
        "exang": "Đau khi gắng sức",
        "oldpeak": "Oldpeak",
        "slope": "ST slope",
        "ca": "Số mạch lớn (ca)",
        "thal": "Thal",
    },
    "stroke": {
        "gender": "Giới tính",
        "age": "Tuổi",
        "hypertension": "Tăng huyết áp",
        "heart_disease": "Bệnh tim",
        "ever_married": "Tình trạng hôn nhân",
        "work_type": "Loại công việc",
        "Residence_type": "Nơi cư trú",
        "avg_glucose_level": "Glucose trung bình",
        "bmi": "BMI",
        "smoking_status": "Tình trạng hút thuốc",
    },
    "diabetes": {
        "Pregnancies": "Số lần mang thai",
        "Glucose": "Đường huyết",
        "BloodPressure": "Huyết áp",
        "SkinThickness": "Độ dày da",
        "Insulin": "Insulin",
        "BMI": "BMI",
        "DiabetesPedigreeFunction": "Tiền sử gia đình (DPF)",
        "Age": "Tuổi",
    },
}


def _humanize_feature(feature: str, disease_key: str | None = None) -> str:
    if disease_key and disease_key in _FEATURE_LABELS:
        return _FEATURE_LABELS[disease_key].get(feature, feature)
    return feature


def _get_inputs(result: dict) -> dict:
    inputs = result.get("inputs_used") or {}
    return inputs if isinstance(inputs, dict) else {}


def _safe_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _format_value(feature: str, value, disease_key: str | None = None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    val = _safe_float(value)
    if val is None:
        return None
    if feature.lower().endswith("bmi") or feature == "BMI":
        return f"{val:.1f}"
    if feature in {"chol", "Glucose", "avg_glucose_level"}:
        return f"{val:.0f}"
    if feature in {"trestbps", "BloodPressure"}:
        return f"{val:.0f}"
    if feature in {"age", "Age"}:
        return f"{val:.0f}"
    return f"{val:.2f}"


def _top_contributors(shap_values: dict, top_k: int = 3, positive: bool = True):
    items = [(k, _safe_float(v) or 0.0) for k, v in shap_values.items()]
    items = [i for i in items if i[1] != 0.0]
    items.sort(key=lambda x: abs(x[1]), reverse=True)
    if positive:
        return [(k, v) for k, v in items if v > 0][:top_k]
    return [(k, v) for k, v in items if v < 0][:top_k]


def explain_chart_meaning() -> dict:
    return {
        "bar": (
            "Biểu đồ thanh cho biết yếu tố nào tác động mạnh nhất và "
            "tác động đó làm tăng hay giảm nguy cơ."
        ),
        "pie": (
            "Biểu đồ tròn thể hiện tỉ trọng tương đối của từng yếu tố trong "
            "tổng mức ảnh hưởng."
        ),
        "waterfall": (
            "Biểu đồ waterfall giải thích cách từng yếu tố kéo dự đoán "
            "từ giá trị nền tới kết quả cuối cùng."
        ),
    }


def generate_bar_chart_summary(shap_values: dict, disease_key: str | None = None) -> str:
    """Generate a narrative summary of what the bar chart shows."""
    if not shap_values:
        return ""
    
    top_inc = _top_contributors(shap_values, top_k=3, positive=True)
    top_dec = _top_contributors(shap_values, top_k=2, positive=False)
    
    lines = []
    if top_inc:
        factors = []
        for f, v in top_inc:
            label = _humanize_feature(f, disease_key)
            factors.append(label)
        factors_str = ", ".join(factors)
        lines.append(f"Yếu tố tăng nguy cơ mạnh nhất: {factors_str}.")
    
    if top_dec:
        factors = []
        for f, v in top_dec:
            label = _humanize_feature(f, disease_key)
            factors.append(label)
        factors_str = ", ".join(factors)
        lines.append(f"Yếu tố giảm nguy cơ: {factors_str}.")
    
    return " ".join(lines)


def generate_pie_chart_summary(shap_values: dict, disease_key: str | None = None) -> str:
    """Generate a narrative summary of what the pie chart shows (dominance)."""
    if not shap_values:
        return ""
    
    items = [(k, _safe_float(v) or 0.0) for k, v in shap_values.items()]
    items = [(k, v) for k, v in items if v != 0.0]
    items.sort(key=lambda x: abs(x[1]), reverse=True)
    
    if not items:
        return ""
    
    top_feature, top_value = items[0]
    top_label = _humanize_feature(top_feature, disease_key)
    
    lines = [f"Yếu tố chiếm ưu thế nhất là '{top_label}'."]
    
    if len(items) > 1:
        total = sum(abs(v) for _, v in items)
        if total > 0:
            top_pct = abs(top_value) / total * 100
            lines.append(f"Nó chiếm khoảng {top_pct:.1f}% tổng mức ảnh hưởng.")
    
    return " ".join(lines)


def generate_waterfall_summary(shap_values: dict, base_value: float, disease_key: str | None = None) -> str:
    """Generate a narrative summary of what the waterfall chart shows."""
    if not shap_values:
        return ""
    
    top_inc = _top_contributors(shap_values, top_k=2, positive=True)
    top_dec = _top_contributors(shap_values, top_k=2, positive=False)
    
    lines = [f"Dự đoán bắt đầu từ giá trị nền ({base_value:.3f})."]
    
    if top_inc:
        pushes = []
        for f, v in top_inc:
            label = _humanize_feature(f, disease_key)
            pushes.append(f"'{label}' (+{v:.4f})")
        push_str = ", ".join(pushes)
        lines.append(f"Các yếu tố kéo tăng: {push_str}.")
    
    if top_dec:
        pulls = []
        for f, v in top_dec:
            label = _humanize_feature(f, disease_key)
            pulls.append(f"'{label}' ({v:.4f})")
        pull_str = ", ".join(pulls)
        lines.append(f"Các yếu tố kéo giảm: {pull_str}.")
    
    return " ".join(lines)


def summarize_patient_status(result: dict, disease_name: str = "bệnh") -> str:
    risk_level = result.get("risk_level")
    risk = result.get("risk")
    if not risk_level and isinstance(risk, (int, float)):
        risk_level = "Cao" if risk >= 0.6 else "Trung bình" if risk >= 0.3 else "Thấp"

    inputs = _get_inputs(result)
    age = _safe_float(inputs.get("age", inputs.get("Age")))
    bmi = _safe_float(inputs.get("bmi", inputs.get("BMI")))
    glucose = _safe_float(inputs.get("Glucose", inputs.get("avg_glucose_level")))
    bp = _safe_float(inputs.get("trestbps", inputs.get("BloodPressure")))

    notes = []
    if age is not None:
        notes.append(f"Tuổi {age:.0f}")
    if bmi is not None:
        if bmi >= 30:
            notes.append("BMI cao (béo phì)")
        elif bmi >= 25:
            notes.append("BMI vượt ngưỡng an toàn")
        else:
            notes.append("BMI trong ngưỡng chấp nhận được")
    if glucose is not None:
        if glucose >= 126:
            notes.append("đường huyết cao")
        elif glucose >= 100:
            notes.append("đường huyết hơi cao")
        else:
            notes.append("đường huyết ổn định")
    if bp is not None:
        if bp >= 140:
            notes.append("huyết áp cao")
        elif bp >= 120:
            notes.append("huyết áp hơi cao")
        else:
            notes.append("huyết áp ổn định")

    note_text = "; ".join(notes) if notes else "Chưa đủ dữ liệu để mô tả chi tiết."
    if risk_level:
        return f"Tình trạng {disease_name} hiện ở mức {risk_level.lower()}. {note_text}."
    return f"{note_text}."


def explain_risk(result: dict, disease_name: str = "bệnh") -> str:
    """
    Human-readable explanation from SHAP-style feature contributions.
    result: service output dict (risk, optional feature_contribution in result or result["xai"]).
    """
    shap_values = _get_feature_contribution(result)
    if not shap_values:
        return f"Không đủ dữ liệu để giải thích nguy cơ {disease_name}."

    sorted_feats = sorted(
        shap_values.items(),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    increase = [(f, v) for f, v in sorted_feats if v > 0]
    decrease = [(f, v) for f, v in sorted_feats if v < 0]
    texts = []

    if increase:
        top_inc = increase[:3]
        inc_feats = ", ".join([f for f, _ in top_inc])
        texts.append(f"Nguy cơ {disease_name} của bạn tăng chủ yếu do: {inc_feats}.")

    if decrease:
        top_dec = decrease[:2]
        dec_feats = ", ".join([f for f, _ in top_dec])
        texts.append(f"Một số yếu tố giúp giảm nguy cơ bao gồm: {dec_feats}.")

    return " ".join(texts)


def explain_recommendation(risk: float, disease_name: str = "bệnh") -> str:
    """Recommendation text by risk level (thresholds: 0.6 high, 0.3 medium)."""
    if risk >= 0.6:
        return (
            f"⚠️ Nguy cơ {disease_name} ở mức cao. "
            "Bạn nên thăm khám chuyên khoa để được tư vấn và kiểm tra chi tiết."
        )
    if risk >= 0.3:
        return (
            f"ℹ️ Nguy cơ {disease_name} ở mức trung bình. "
            "Nên theo dõi sức khỏe và duy trì lối sống lành mạnh."
        )
    return (
        f"✅ Nguy cơ {disease_name} hiện tại ở mức thấp. "
        "Hãy tiếp tục duy trì thói quen sinh hoạt tích cực."
    )


def build_xai_summary(result: dict, disease_name: str = "bệnh") -> dict:
    """
    Build a structured, human-readable XAI summary.
    Output includes risk_level, main_risk_factors, protective_factors, recommendation,
    patient_status, chart_explanations, and chart_summaries.
    """
    shap_values = _get_feature_contribution(result)
    disease_key = result.get("disease")
    inputs = _get_inputs(result)
    base_value = result.get("xai", {}).get("base_value", 0.0)

    risk_level = result.get("risk_level") or "Không rõ"
    recommendation = explain_recommendation(result.get("risk", 0.0), disease_name)

    main_risk_factors = []
    protective_factors = []

    if shap_values:
        top_inc = _top_contributors(shap_values, top_k=3, positive=True)
        top_dec = _top_contributors(shap_values, top_k=2, positive=False)

        for f, _ in top_inc:
            label = _humanize_feature(f, disease_key)
            val = _format_value(f, inputs.get(f), disease_key)
            if val is not None:
                main_risk_factors.append(f"{label} ({val}) có xu hướng làm tăng nguy cơ")
            else:
                main_risk_factors.append(f"{label} có xu hướng làm tăng nguy cơ")

        for f, _ in top_dec:
            label = _humanize_feature(f, disease_key)
            val = _format_value(f, inputs.get(f), disease_key)
            if val is not None:
                protective_factors.append(f"{label} ({val}) có tác động giảm nguy cơ")
            else:
                protective_factors.append(f"{label} có tác động giảm nguy cơ")

    if not main_risk_factors:
        main_risk_factors = ["Chưa đủ dữ liệu SHAP để xác định yếu tố rủi ro chính."]
    if not protective_factors:
        protective_factors = ["Chưa đủ dữ liệu SHAP để xác định yếu tố bảo vệ."]

    # Generate chart-specific summaries
    bar_summary = generate_bar_chart_summary(shap_values, disease_key) if shap_values else ""
    pie_summary = generate_pie_chart_summary(shap_values, disease_key) if shap_values else ""
    waterfall_summary = generate_waterfall_summary(shap_values, base_value, disease_key) if shap_values else ""

    return {
        "risk_level": risk_level,
        "main_risk_factors": main_risk_factors,
        "protective_factors": protective_factors,
        "recommendation": recommendation,
        "patient_status": summarize_patient_status(result, disease_name),
        "chart_explanations": explain_chart_meaning(),
        "chart_summaries": {
            "bar": bar_summary,
            "pie": pie_summary,
            "waterfall": waterfall_summary,
        },
    }
