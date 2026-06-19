import streamlit as st
import time
import os
import tempfile
from query import QASystem

st.set_page_config(page_title="Defence Q&A System", page_icon="🛡️", layout="wide")

# Initialize System in Session State to prevent reloading
if "qa_system" not in st.session_state:
    with st.spinner("Loading Inverted Index and initializing models..."):
        st.session_state.qa_system = QASystem()

st.title("🛡️ Document Q&A Beyond RAG")
st.markdown("This Q&A system answers questions over the Defence corpus **without using vector embeddings**. It uses a local BM25 inverted index for 0-cost retrieval, and LLM re-ranking to synthesize accurate citations.")

with st.sidebar:
    st.header("Dynamic Upload")
    st.markdown("Upload a single PDF to dynamically update the BM25 index on the fly.")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_file is not None:
        if st.button("Index Document"):
            with st.spinner("Extracting text and updating BM25 index..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name
                try:
                    num_chunks = st.session_state.qa_system.add_document(tmp_path)
                    st.success(f"Successfully chunked and indexed into {num_chunks} chunks!")
                except Exception as e:
                    st.error(f"Error indexing document: {e}")
                finally:
                    os.unlink(tmp_path)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("metadata"):
            with st.expander("View Usage & Cost Metrics"):
                st.json(message["metadata"])

# Chat Input
if prompt := st.chat_input("Ask a policy question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving via BM25 and processing via LLM..."):
            start_time = time.time()
            try:
                history_for_llm = st.session_state.messages[:-1] 
                result = st.session_state.qa_system.answer_question(prompt, chat_history=history_for_llm)
                latency = time.time() - start_time
                answer = result['answer']
                
                # Format Metadata
                usage = result['usage']
                metadata = {
                    "Latency (sec)": round(latency, 2),
                    "Total Tokens": usage["total_tokens"],
                    "Estimated Cost (USD)": f"${(usage['total_tokens'] / 1000) * 0.00015:.6f}",
                    "RAG Retrieval Cost": "$0.000000 (BM25 Local)",
                    "Sources": result['sources']
                }
                
                st.markdown(answer)
                with st.expander("View Usage & Cost Metrics"):
                    st.json(metadata)
                    
                st.session_state.messages.append({"role": "assistant", "content": answer, "metadata": metadata})
            except Exception as e:
                st.error(f"Error generating answer: {e}")
