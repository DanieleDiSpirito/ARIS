import streamlit as st
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
rag_folder_path = os.path.join(current_dir, "..", "rag_pipeline")
sys.path.append(rag_folder_path)

try:
    import rag_pipeline_hybrid
    import rag_pipeline_rerank
    import rag_pipeline_graph
    from rag_pipeline_hybrid import get_db_path, get_embeddings
except ImportError as e:
    st.error(f"❌ Unable to load RAG modules: {e}")
    st.stop()

from langchain_chroma import Chroma

COLLECTION_NAME = "langchain"

PROJECT_ROOT = os.path.abspath(os.path.join(current_dir, "..", ".."))


@st.cache_resource
def init_rag_chain(env: str, chunk_size: int, rag_type: str):
    """Initialize the full RAG chain (retriever + LLM).
    Cached to avoid recreating the LLM and Reranker on every rerun.
    """
    db_path = os.path.join(PROJECT_ROOT, get_db_path(env, chunk_size))

    if not os.path.exists(db_path):
        st.error(f"❌ Vector database not found at: {db_path}")
        st.stop()

    embedder = get_embeddings(env)
    lc_chroma = Chroma(
        persist_directory=db_path,
        collection_name=COLLECTION_NAME,
        embedding_function=embedder,
    )

    if rag_type == "puro":
        retriever = lc_chroma.as_retriever(search_kwargs={"k": 3})
        return rag_pipeline_hybrid.setup_rag_chain(retriever, env=env)
    elif rag_type == "ibrido":
        retriever = rag_pipeline_hybrid.build_hybrid_retriever(lc_chroma, k=3)
        return rag_pipeline_hybrid.setup_rag_chain(retriever, env=env)
    elif rag_type == "rerank":
        ensemble = rag_pipeline_rerank.build_hybrid_retriever(lc_chroma, k=6)
        retriever = rag_pipeline_rerank.HybridRerankRetriever(ensemble, top_n=3)
        return rag_pipeline_rerank.setup_rag_chain(retriever, env=env)
    elif rag_type == "graph":
        retriever = rag_pipeline_graph.build_graph_retriever(lc_chroma, k_base=3, top_n=4)
        return rag_pipeline_graph.setup_rag_chain(retriever, env=env)
    else:
        st.error(f"❌ Unrecognized RAG algorithm: {rag_type}")
        st.stop()


st.set_page_config(page_title="ARIS - FANUC Assistant", page_icon="🤖", layout="wide")

st.sidebar.title("⚙️ System Configuration")
st.sidebar.markdown("---")

ENV_LABELS = {
    "cloud": "Cloud",
    "locale": "Local",
}

RAG_LABELS = {
    "puro": "Pure Vector",
    "ibrido": "Hybrid (BM25 + Vector)",
    "rerank": "Rerank (Cross-Encoder)",
    "graph": "GraphRAG",
}

scelta_env = st.sidebar.radio(
    "Select LLM Engine:",
    ["cloud", "locale"],
    index=0,
    format_func=lambda x: ENV_LABELS[x],
    help="Cloud uses OpenRouter (requires API key in .env). Local uses LM Studio on your machine.",
)

scelta_rag_type = st.sidebar.radio(
    "RAG Algorithm:",
    ["puro", "ibrido", "rerank", "graph"],
    index=2,
    format_func=lambda x: RAG_LABELS[x],
    help="Pure = Vector Search only. Hybrid = BM25 + Vector Search. Rerank = Hybrid + Cross-Encoder Reranking. GraphRAG = Lightweight relational graph expansion.",
)

scelta_chunk_size = st.sidebar.selectbox(
    "Chunk Size:",
    [300, 700, 1000],
    index=1,
    help="Must match the chunk size used during ingestion into the Vector DB.",
)

voice_lang = st.sidebar.selectbox(
    "Voice Input Language:",
    ["en-US", "it-IT"],
    index=0,
    help="Language used for speech-to-text transcription.",
)

st.sidebar.markdown("---")
db_label = get_db_path(scelta_env, scelta_chunk_size)
embedding_label = (
    "bge-m3 (1024d, local)"
    if scelta_env == "locale"
    else "text-embedding-3-small (1536d, OpenRouter)"
)
retriever_label = {
    "puro": "Pure Vector Search (k=3)",
    "ibrido": "Hybrid BM25 + Vector Search (k=3)",
    "rerank": "Hybrid + Cross-Encoder Rerank (k=12 -> top 3)",
    "graph": "Lightweight GraphRAG (k=3 base -> k=4 graph-expanded)",
}[scelta_rag_type]

st.sidebar.info(f"""
**System Status:**
- DB: `{db_label}`
- Collection: `{COLLECTION_NAME}`
- Chunk Size: `{scelta_chunk_size} tokens`
- Embedding: `{embedding_label}`
- Retriever: `{retriever_label}`
""")

st.title("🤖 ARIS: Industrial Maintenance Assistant")
st.caption("RAG-powered technical support for FANUC R-30iB Mate robots")

# Initialize retriever + chain (cached per env + chunk_size + rag_type)
try:
    rag_chain = init_rag_chain(scelta_env, scelta_chunk_size, scelta_rag_type)
except Exception as e:
    st.error(f"Pipeline configuration error: {e}")
    st.stop()

# --- CHAT MANAGEMENT ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

with st.bottom:
    audio_value = st.audio_input("🎤 Record voice message", label_visibility="collapsed")
    prompt = st.chat_input("Ask about an error code or procedure (e.g., SRVO-004)...")


if audio_value is not None and st.session_state.get("last_audio_value") != audio_value:
    st.session_state["last_audio_value"] = audio_value
    with st.spinner("Transcribing audio..."):
        try:
            import speech_recognition as sr
            r = sr.Recognizer()
            with sr.AudioFile(audio_value) as source:
                audio_data = r.record(source)
            testo_vocale = r.recognize_google(audio_data, language=voice_lang)
            prompt = testo_vocale  # Override prompt with transcription
        except sr.UnknownValueError:
            st.error("❌ Could not understand the audio. Please try again.")
        except Exception as e:
            st.error(f"❌ Speech recognition error: {e}")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(f"AI ({ENV_LABELS[scelta_env]}) is consulting the manuals..."):
            try:
                # Build conversation history of the last 3 turns (6 messages)
                # excluding the message just appended
                history_msgs = st.session_state.messages[:-1][-6:]
                history_str = "\n".join(
                    f"{m['role'].upper()}: {m['content']}"
                    for m in history_msgs
                ) if history_msgs else "(no previous conversation)"

                response_stream = rag_chain.stream({
                    "question": prompt,
                    "history": history_str,
                })

                # Pull the first chunk to trigger loading and retrieval inside the spinner
                try:
                    first_chunk = next(response_stream)
                except StopIteration:
                    first_chunk = ""
            except Exception as e:
                msg_errore = f"❌ Error during generation ({ENV_LABELS[scelta_env]}). "
                if scelta_env == "locale":
                    msg_errore += "Make sure the LM Studio server is running on port 1234."
                else:
                    msg_errore += "Verify that OPENAI_API_KEY is set in your .env file."
                st.error(f"{msg_errore}\n\nDetails: {e}")
                st.stop()

        def stream_generator():
            if first_chunk:
                yield first_chunk
            for chunk in response_stream:
                yield chunk

        full_response = st.write_stream(stream_generator())
        st.session_state.messages.append({"role": "assistant", "content": full_response})
