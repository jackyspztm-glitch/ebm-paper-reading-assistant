import re
import html
import glob
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# =========================
# Page setup
# =========================
st.set_page_config(
    page_title="EBM Paper Reading Assistant",
    page_icon="📄",
    layout="wide"
)


# =========================
# Load model
# =========================
@st.cache_resource
def load_model():
    model_files = glob.glob("*.joblib") + glob.glob("*.pkl")

    if len(model_files) == 0:
        st.error("No model file found. Please put your .joblib or .pkl model file in the same folder as app.py.")
        st.stop()

    model_path = model_files[0]
    return joblib.load(model_path), model_path


model, model_path = load_model()


# =========================
# Label settings
# =========================
LABEL_ORDER = [
    "BACKGROUND",
    "OBJECTIVE",
    "METHODS",
    "RESULTS",
    "CONCLUSIONS"
]

LABEL_COLORS = {
    "BACKGROUND": "#E8F0FE",
    "OBJECTIVE": "#FFF4CC",
    "METHODS": "#E6F4EA",
    "RESULTS": "#FCE8E6",
    "CONCLUSIONS": "#F3E8FD"
}

LABEL_DESCRIPTIONS = {
    "BACKGROUND": "研究背景",
    "OBJECTIVE": "研究目的",
    "METHODS": "研究方法",
    "RESULTS": "研究結果",
    "CONCLUSIONS": "研究結論"
}


# =========================
# Core functions
# =========================
def split_abstract_into_sentences(abstract):
    sentences = re.split(r'(?<=[.!?])\s+', abstract.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 0]
    return sentences


def classify_abstract(abstract):
    sentences = split_abstract_into_sentences(abstract)

    if len(sentences) == 0:
        return pd.DataFrame(columns=["Sentence", "Predicted Label"])

    predictions = model.predict(sentences)

    result_df = pd.DataFrame({
        "Sentence": sentences,
        "Predicted Label": predictions
    })

    return result_df


def make_highlighted_html(result_df):
    output = "<div style='font-family: Arial; line-height: 1.6;'>"

    for _, row in result_df.iterrows():
        label = row["Predicted Label"]
        sentence = html.escape(row["Sentence"])
        color = LABEL_COLORS.get(label, "#FFFFFF")
        description = LABEL_DESCRIPTIONS.get(label, "")

        output += f"""
        <div style="
            background-color: {color};
            padding: 14px;
            margin-bottom: 12px;
            border-radius: 12px;
            border-left: 7px solid #555;
        ">
            <div style="font-weight: 700; margin-bottom: 6px;">
                {label}｜{description}
            </div>
            <div>{sentence}</div>
        </div>
        """

    output += "</div>"
    return output


def make_structured_summary(result_df):
    output = ""

    for label in LABEL_ORDER:
        selected = result_df[result_df["Predicted Label"] == label]["Sentence"].tolist()
        output += f"\n## {label} - {LABEL_DESCRIPTIONS[label]}\n"

        if len(selected) == 0:
            output += "- No sentence classified as this section.\n"
        else:
            for sentence in selected:
                output += f"- {sentence}\n"

    return output


def make_pico_hint(result_df):
    labels = result_df["Predicted Label"].tolist()

    output = """
## PICO / EBM Reading Guide

| PICO element | Where to look |
|---|---|
| Patient / Population | METHODS |
| Intervention | METHODS |
| Comparison | METHODS |
| Outcome | RESULTS |
| Clinical takeaway | CONCLUSIONS |

### Practical reading suggestion

1. Read **OBJECTIVE** first to understand the research question.  
2. Read **METHODS** to identify population, intervention, comparison, and study design.  
3. Read **RESULTS** to check the main outcome.  
4. Read **CONCLUSIONS** last, but do not rely on it alone.  
"""

    warnings = []

    if "METHODS" not in labels:
        warnings.append("No METHODS sentence detected. It may be difficult to identify PICO details.")

    if "RESULTS" not in labels:
        warnings.append("No RESULTS sentence detected. Main outcome information may be missing.")

    if "CONCLUSIONS" not in labels:
        warnings.append("No CONCLUSIONS sentence detected. Author interpretation may be missing.")

    if warnings:
        output += "\n### Reading warnings\n"
        for warning in warnings:
            output += f"- {warning}\n"

    return output


def make_reading_priority(result_df):
    labels = set(result_df["Predicted Label"].tolist())

    has_methods = "METHODS" in labels
    has_results = "RESULTS" in labels
    has_conclusions = "CONCLUSIONS" in labels

    if has_methods and has_results and has_conclusions:
        return "High", "This abstract contains Methods, Results, and Conclusions. It is suitable for structured EBM reading."
    elif has_results or has_conclusions:
        return "Medium", "This abstract contains some outcome-related information, but some key study structure may be incomplete."
    else:
        return "Low", "This abstract may not provide enough structured information for EBM screening."


def make_markdown_export(result_df):
    priority, reason = make_reading_priority(result_df)

    markdown = f"""# EBM Paper Reading Note

## Reading Priority

**{priority}**

{reason}

---

{make_structured_summary(result_df)}

---

{make_pico_hint(result_df)}

---

## Disclaimer

This tool is designed for medical literature screening and educational use only.  
It does not provide diagnosis, treatment recommendations, or clinical decision-making advice.
"""

    return markdown


# =========================
# Sidebar
# =========================
with st.sidebar:
    st.title("📄 EBM Assistant")

    st.markdown("""
This tool classifies each sentence in a PubMed RCT abstract into:

- Background
- Objective
- Methods
- Results
- Conclusions
""")

    st.divider()

    st.markdown("### Model file")
    st.code(model_path)

    st.divider()

    st.markdown("### Suggested workflow")
    st.markdown("""
1. Paste a PubMed abstract  
2. Click **Analyze Abstract**  
3. Check **Methods / Results / Conclusions**  
4. Use the PICO guide  
5. Export the reading note  
""")


# =========================
# Main app
# =========================
st.title("EBM Paper Reading Assistant")
st.caption("Machine learning–based sentence classification for PubMed RCT abstracts")

st.warning(
    "This tool is for educational and literature-screening purposes only. "
    "It does not provide diagnosis or treatment recommendations."
)

sample_abstract = """Diabetes is associated with increased cardiovascular risk.
We aimed to evaluate whether lifestyle intervention reduces HbA1c in adults with type 2 diabetes.
Patients were randomly assigned to lifestyle intervention or usual care for 12 months.
The intervention group showed a greater reduction in HbA1c compared with the control group.
Lifestyle intervention may improve glycemic control in adults with type 2 diabetes."""

abstract = st.text_area(
    "Paste a PubMed RCT abstract",
    value=sample_abstract,
    height=260,
    placeholder="Paste your medical abstract here..."
)

analyze_button = st.button("Analyze Abstract", type="primary")


if analyze_button:
    result_df = classify_abstract(abstract)

    if result_df.empty:
        st.error("Please paste a valid abstract.")
    else:
        priority, reason = make_reading_priority(result_df)

        st.subheader("Reading Priority")

        col1, col2 = st.columns([1, 4])

        with col1:
            st.metric("Priority", priority)

        with col2:
            st.write(reason)

        st.divider()

        tab1, tab2, tab3, tab4 = st.tabs([
            "Highlighted Abstract",
            "Classification Table",
            "EBM Summary",
            "Export"
        ])

        with tab1:
            st.subheader("Highlighted Abstract")
            components.html(
                make_highlighted_html(result_df),
                height=700,
                scrolling=True
            )

        with tab2:
            st.subheader("Sentence Classification Table")
            st.dataframe(result_df, use_container_width=True)

            st.subheader("Label Counts")
            label_counts = result_df["Predicted Label"].value_counts().reset_index()
            label_counts.columns = ["Label", "Count"]
            st.dataframe(label_counts, use_container_width=True)

        with tab3:
            st.subheader("Structured Reading Summary")
            st.markdown(make_structured_summary(result_df))

            st.subheader("PICO / EBM Reading Guide")
            st.markdown(make_pico_hint(result_df))

        with tab4:
            st.subheader("Download Results")

            csv_data = result_df.to_csv(index=False).encode("utf-8")
            markdown_data = make_markdown_export(result_df)

            st.download_button(
                label="Download classification table as CSV",
                data=csv_data,
                file_name="sentence_classification_results.csv",
                mime="text/csv"
            )

            st.download_button(
                label="Download EBM reading note as Markdown",
                data=markdown_data,
                file_name="ebm_reading_note.md",
                mime="text/markdown"
            )
else:
    st.info("Paste an abstract and click Analyze Abstract.")
