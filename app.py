# Streamlit UI.  Run- streamlit run app.py

import pandas as pd
import streamlit as st
from evaluate import evaluate_split
from extractor import extract_metadata

st.set_page_config(page_title="Agreement Metadata Extractor", page_icon="📄")
st.title("📄 Rental Agreement Metadata Extractor")
st.caption("Upload a scanned image (.png/.jpg) or a Word file (.docx). Powered by Gemini (multimodal LLM).")

st.header("Test set evaluation")
st.caption("This sends every document in data/test to Gemini and calculates per-field recall.")
if st.button("Run test-set evaluation"):
    st.session_state.pop("test_evaluation", None)
    with st.spinner("Evaluating test documents..."):
        try:
            st.session_state["test_evaluation"] = evaluate_split("test")
        except Exception as e:
            st.error(f"Evaluation failed: {e}")

if "test_evaluation" in st.session_state:
    predictions, metrics = st.session_state["test_evaluation"]
    st.subheader("Per-field recall")
    st.table(metrics)
    st.subheader("Test predictions")
    st.dataframe(predictions)
    st.download_button(
        "Download test predictions CSV",
        predictions.to_csv(index=False).encode("utf-8"),
        file_name="test_predictions.csv",
        mime="text/csv",
    )
    st.caption("A copy is also saved to outputs/test_predictions.csv.")

file = st.file_uploader("Upload agreement", type=["docx", "png", "jpg", "jpeg"])

if file:
    if file.name.lower().endswith(("png", "jpg", "jpeg")):
        st.image(file, caption="Uploaded document", use_container_width=True)

    if st.button("Extract metadata"):
        with st.spinner("Reading the document..."):
            try:
                result = extract_metadata(file.getvalue(), file.name)
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()
        labels = {
            "agreement_value": "Agreement Value",
            "start_date": "Agreement Start Date",
            "end_date": "Agreement End Date",
            "renewal_notice_days": "Renewal Notice (Days)",
            "party_one": "Party One",
            "party_two": "Party Two",
        }
        table = pd.DataFrame(
            {"Field": list(labels.values()),
             "Value": [str(result.get(k)) if result.get(k) is not None else "Not found" for k in labels]}
        )
        st.table(table)
        st.download_button("Download JSON", pd.Series(result).to_json(indent=2), "metadata.json")
