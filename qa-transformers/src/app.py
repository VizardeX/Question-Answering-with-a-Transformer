import streamlit as st
from pathlib import Path
from transformers import pipeline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = str(ROOT / "models" / "distilbert-squad")

st.set_page_config(page_title="SQuAD QA Demo", page_icon="🤖", layout="wide")
st.title("🤖 Question Answering with Transformers")

with st.sidebar:
    st.header("Model")
    model_path = st.text_input("Model path or HF id", value=DEFAULT_MODEL)
    st.caption("Point this to ./models/distilbert-squad after training, or try a hub model like 'distilbert-base-uncased-distilled-squad'.")
    run = st.button("Load / Reload")

if 'qa' not in st.session_state or run:
    try:
        st.session_state.qa = pipeline("question-answering", model=model_path, tokenizer=model_path)
        st.success(f"Loaded model: {model_path}")
    except Exception as e:
        st.error(f"Could not load model: {e}")

col1, col2 = st.columns(2)
with col1:
    context = st.text_area(
        "Context / Passage",
        height=300,
        value=(
            "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
            "It is named after the engineer Gustave Eiffel, whose company designed and built the tower."
        ),
    )
with col2:
    question = st.text_input("Question", value="Who designed the Eiffel Tower?")
    if st.button("Answer") and 'qa' in st.session_state:
        try:
            out = st.session_state.qa(question=question, context=context)
            st.subheader("Answer")
            st.write(out.get("answer", ""))
            st.write(f"Score: {out.get('score', 0):.3f}")
            st.write(f"Start: {out.get('start', '-')}, End: {out.get('end', '-')}")
        except Exception as e:
            st.error(f"Error: {e}")
