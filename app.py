import streamlit as st
import faiss
import pickle
import ollama
from sentence_transformers import SentenceTransformer

# Set up page styling for Asha and the support team
st.set_page_config(page_title="Financial Complaint AI Assistant", page_icon="💼", layout="wide")

@st.cache_resource
def load_resources():
    """Cache resources to ensure the model and index load exactly once."""
    index = faiss.read_index("vector_store/complaints_faiss.index")
    with open("vector_store/metadata.pkl", "rb") as f:
        data = pickle.load(f)
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    return index, data["chunks"], data["metadata"], embedding_model

try:
    index, chunks, metadata, embed_model = load_resources()
    resources_loaded = True
except Exception as e:
    st.error(f"⚠️ Error loading local vector store resources: {e}")
    resources_loaded = False

# UI Headers
st.title("💼 Customer Complaint AI Assistant")
st.markdown("""
This assistant helps support agents and compliance teams rapidly research historical precedents.
Type a customer's issue below to retrieve matching past records and generate an optimized resolution roadmap.
""")

# User Query Input
user_query = st.text_input("Enter the incoming customer complaint scenario:", 
                           placeholder="e.g., My credit card statement shows an unexpected late fee even though I paid on time.")

if user_query and resources_loaded:
    with st.spinner("Searching historical database and generating resolution advice..."):
        
        # 1. RETRIEVAL LAYER (Task 3)
        query_vector = embed_model.encode([user_query], convert_to_numpy=True)
        distances, indices = index.search(query_vector, k=3)
        
        context_str = ""
        retrieved_records = []
        
        for i, idx in enumerate(indices[0]):
            if idx != -1:
                match_meta = metadata[idx]
                match_text = chunks[idx]
                retrieved_records.append((match_text, match_meta, distances[0][i]))
                
                # Format block to feed directly into the LLM context envelope
                context_str += f"\n--- HISTORICAL PRECEDENT DOCUMENT {i+1} ---\n"
                context_str += f"Product Category: {match_meta['product_category']}\n"
                context_str += f"Core Issue: {match_meta['issue']}\n"
                context_str += f"Complaint Narrative Log: {match_text}\n"

        # 2. GENERATION LAYER & PROMPT MATRIX (Task 4 & 5)
        system_prompt = (
            "You are an expert financial compliance and customer support AI assistant. Your role is to help "
            "support agents like Asha research historical customer issues and resolve them consistently.\n\n"
            "INSTRUCTIONS:\n"
            "1. Synthesize the historical precedents provided below to answer the user's scenario.\n"
            "2. Rely strictly on the provided factual context. Do not invent facts, policies, or case IDs.\n"
            "3. Provide a clear, actionable resolution path for the support team.\n"
            "4. Keep the tone professional, objective, and clear."
        )
        
        user_prompt = f"User Scenario:\n'{user_query}'\n\nRetrieved Historical Context:\n{context_str}"
        
        try:
            response = ollama.chat(
                model='llama3', # or 'mistral'
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt}
                ]
            )
            ai_summary = response['message']['content']
        except Exception as e:
            ai_summary = f"⚠️ Could not complete generation via Ollama: {e}\n(Ensure Ollama is running locally via terminal)"

        # 3. RENDER UI RESULTS SPLIT-VIEW
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("🤖 Recommended Resolution Path")
            st.markdown(ai_summary)
            
        with col2:
            st.subheader("🔍 Retrieved Historical Precedents")
            for i, (text, meta, dist) in enumerate(retrieved_records):
                with st.expander(f"Precedent #{i+1}: {meta['product_category']} (Distance: {dist:.3f})"):
                    st.markdown(f"**Issue:** {meta['issue']}")
                    st.markdown(f"**Complaint ID:** {meta['complaint_id']}")
                    st.caption(f"**Text Snippet:** {text}")