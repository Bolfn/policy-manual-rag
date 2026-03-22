import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from chat import MODEL_NAME, generate_answer


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    return tokenizer, model


def main() -> None:
    st.set_page_config(page_title="Policy Manual RAG", page_icon="📄")
    st.title("Policy Manual RAG")

    question = st.text_input("Ask a question about the policy manual")

    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question.")
            return

        tokenizer, model = load_model()

        with st.spinner("Generating answer..."):
            answer, retrieved_chunks = generate_answer(question, tokenizer, model)

        st.subheader("Answer")
        st.write(answer)

        if retrieved_chunks:
            st.subheader("Sources")
            seen_sources = set()
            for chunk in retrieved_chunks:
                metadata = chunk["metadata"]
                source_label = f"{metadata['section_title']} (pages {metadata['page_numbers']})"
                if source_label in seen_sources:
                    continue
                seen_sources.add(source_label)
                st.write(f"- {source_label}")


if __name__ == "__main__":
    main()
