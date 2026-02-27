"""Streamlit web UI for Legal Research RAG system."""

import streamlit as st
import requests
from pathlib import Path

# Configuration
API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Legal Research RAG",
    page_icon="⚖️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .stAlert {margin-top: 1rem;}
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("⚖️ Legal Research RAG System")
st.markdown("*Agentic RAG for Legal Research Papers with Hybrid Search*")

# Sidebar for document upload
with st.sidebar:
    st.header("📄 Document Management")

    # File upload
    uploaded_file = st.file_uploader(
        "Upload Legal Research Paper (PDF)",
        type=["pdf"],
        help="Upload a PDF of a legal research paper to index"
    )

    if uploaded_file and st.button("🚀 Process Document", type="primary"):
        with st.spinner("Processing document... This may take a few minutes."):
            try:
                # Send file to API
                files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
                response = requests.post(f"{API_BASE_URL}/api/ingest/", files=files)

                if response.status_code == 200:
                    result = response.json()
                    st.success(f"✅ Successfully processed: {uploaded_file.name}")

                    st.info(f"""
                    **Paper ID:** `{result['paper_id']}`
                    **Chunks Created:** {result['num_chunks']}
                    **Entities Extracted:** {result['num_entities']}
                    """)
                else:
                    st.error(f"❌ Processing failed: {response.text}")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

    st.divider()

    # System stats
    if st.button("📊 View System Stats"):
        try:
            response = requests.get(f"{API_BASE_URL}/api/query/stats")
            if response.status_code == 200:
                stats = response.json()

                st.subheader("System Statistics")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Papers", stats["falkordb"]["num_papers"])
                    st.metric("Sections", stats["falkordb"]["num_sections"])

                with col2:
                    st.metric("Entities", stats["falkordb"]["num_entities"])
                    st.metric("Chunks", stats["milvus"]["num_entities"])

        except Exception as e:
            st.error(f"Failed to load stats: {e}")

# Main chat interface
st.header("💬 Ask Questions")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show sources if available
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("📚 View Sources"):
                for idx, source in enumerate(message["sources"][:5], 1):
                    st.markdown(f"""
                    <div class="source-box">
                    <b>Source {idx}:</b> {source['paper_id']} - {source['section_name']}<br>
                    <em>Score: {source['score']:.3f}</em><br>
                    {source['text'][:200]}...
                    </div>
                    """, unsafe_allow_html=True)

            # Show entities if available
            if message.get("entities"):
                with st.expander("🔍 Related Entities"):
                    for entity in message["entities"][:10]:
                        st.markdown(f"**{entity.get('name', 'Unknown')}** ({entity.get('type', 'Unknown')})")
                        st.caption(entity.get('description', 'No description'))

# Chat input
if prompt := st.chat_input("Ask about legal research papers..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # Query the API
    with st.chat_message("assistant"):
        with st.spinner("Searching and analyzing..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/api/query/",
                    json={"query": prompt, "top_k": 10}
                )

                if response.status_code == 200:
                    result = response.json()

                    # Display response
                    st.markdown(result["response"])

                    # Store assistant message with metadata
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["response"],
                        "sources": result.get("sources", []),
                        "entities": result.get("graph_context", [])
                    })

                    # Show sources
                    with st.expander("📚 View Sources"):
                        for idx, source in enumerate(result.get("sources", [])[:5], 1):
                            st.markdown(f"""
                            <div class="source-box">
                            <b>Source {idx}:</b> {source['paper_id']} - {source['section_name']}<br>
                            <em>Score: {source['score']:.3f}</em><br>
                            {source['text'][:200]}...
                            </div>
                            """, unsafe_allow_html=True)

                    # Show related entities
                    if result.get("graph_context"):
                        with st.expander("🔍 Related Entities"):
                            for entity in result["graph_context"][:10]:
                                st.markdown(f"**{entity.get('name', 'Unknown')}** ({entity.get('type', 'Unknown')})")
                                st.caption(entity.get('description', 'No description'))

                else:
                    error_msg = f"Query failed: {response.text}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })

            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })

# Footer
st.divider()
st.caption("🤖 Powered by Google Gemini, Milvus, FalkorDB, and LangGraph")
