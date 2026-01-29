"""
RAG Chatbot UI - Streamlit Application
A user-friendly interface for the RAG application with:
- PDF upload and indexing
- Azure OpenAI configuration
- Interactive chat interface
"""

import os
import json
import hashlib
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from openai import AzureOpenAI

# Load environment variables from .env file
load_dotenv()


# Page configuration
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .stChatMessage {
        padding: 10px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    .upload-section {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .config-section {
        background-color: #e8f4f8;
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 15px;
    }
    .status-success {
        color: #28a745;
        font-weight: bold;
    }
    .status-error {
        color: #dc3545;
        font-weight: bold;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


class StreamlitRAGApplication:
    """RAG Application adapted for Streamlit with session state management."""
    
    def __init__(self, db_path: str, azure_endpoint: str, azure_api_key: str, 
                 chat_deployment: str, embedding_deployment: str):
        """Initialize the RAG application with provided configuration."""
        self.collection_name = "pdf_documents"
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.index_tracker_path = self.db_path / "indexed_files.json"
        
        # Azure OpenAI clients
        self.embedding_client = AzureOpenAI(
            api_version="2024-02-01",
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
        )
        self.embedding_deployment = embedding_deployment
        self.embedding_dim = 1536
        
        self.openai_client = AzureOpenAI(
            api_version="2024-12-01-preview",
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
        )
        self.chat_deployment = chat_deployment
        
        # Qdrant client - use cached singleton to avoid multiple access issues
        self.qdrant_client = get_qdrant_client(str(self.db_path))
        
        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Load indexed files tracker
        self.indexed_files = self._load_indexed_files()
        
        # Create collection if needed
        self._create_collection()
        
        # Get next point ID
        self.next_point_id = self._get_next_point_id()
    
    def _load_indexed_files(self) -> Dict[str, str]:
        """Load the tracker of indexed files."""
        if self.index_tracker_path.exists():
            try:
                with open(self.index_tracker_path, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}
    
    def _save_indexed_files(self):
        """Save the tracker of indexed files."""
        try:
            with open(self.index_tracker_path, 'w') as f:
                json.dump(self.indexed_files, f, indent=2)
        except Exception as e:
            st.error(f"Error saving index tracker: {e}")
    
    def _get_file_hash(self, file_content: bytes) -> str:
        """Calculate MD5 hash of file content."""
        return hashlib.md5(file_content).hexdigest()
    
    def _get_next_point_id(self) -> int:
        """Get the next available point ID."""
        try:
            collection_info = self.qdrant_client.get_collection(self.collection_name)
            return collection_info.points_count
        except Exception:
            return 0
    
    def _create_collection(self):
        """Create Qdrant collection if it doesn't exist."""
        try:
            collections = self.qdrant_client.get_collections()
            collection_names = [c.name for c in collections.collections]
            
            if self.collection_name not in collection_names:
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dim,
                        distance=Distance.COSINE
                    )
                )
        except Exception as e:
            st.error(f"Error with collection: {e}")
    
    def get_collection_info(self) -> dict:
        """Get information about the current collection."""
        try:
            info = self.qdrant_client.get_collection(self.collection_name)
            return {
                "points_count": info.points_count,
                "indexed_files": list(self.indexed_files.keys())
            }
        except Exception:
            return {"points_count": 0, "indexed_files": []}
    
    def extract_text_from_pdf(self, pdf_content: bytes) -> str:
        """Extract text from PDF content."""
        text = ""
        try:
            import io
            reader = PdfReader(io.BytesIO(pdf_content))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            st.error(f"Error reading PDF: {e}")
        return text
    
    def is_file_indexed(self, file_name: str, file_hash: str) -> bool:
        """Check if a file is already indexed."""
        if file_name in self.indexed_files:
            return self.indexed_files[file_name] == file_hash
        return False
    
    def remove_file_from_index(self, file_name: str):
        """Remove a file from the index."""
        try:
            self.qdrant_client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="source",
                            match=MatchValue(value=file_name)
                        )
                    ]
                )
            )
            if file_name in self.indexed_files:
                del self.indexed_files[file_name]
                self._save_indexed_files()
        except Exception as e:
            st.error(f"Error removing file from index: {e}")
    
    def get_embeddings(self, texts: List[str], progress_callback=None) -> List[List[float]]:
        """Generate embeddings using Azure OpenAI."""
        batch_size = 16
        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = i // batch_size + 1
            
            if progress_callback:
                progress_callback(batch_num / total_batches, f"Generating embeddings (batch {batch_num}/{total_batches})...")
            
            response = self.embedding_client.embeddings.create(
                input=batch,
                model=self.embedding_deployment
            )
            
            batch_embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def index_pdf(self, file_name: str, file_content: bytes, progress_callback=None) -> dict:
        """Index a single PDF file."""
        file_hash = self._get_file_hash(file_content)
        
        # Check if already indexed
        if self.is_file_indexed(file_name, file_hash):
            return {"status": "skipped", "message": f"'{file_name}' is already indexed"}
        
        # Remove old version if exists
        if file_name in self.indexed_files:
            self.remove_file_from_index(file_name)
        
        # Extract text
        if progress_callback:
            progress_callback(0.1, "Extracting text from PDF...")
        text = self.extract_text_from_pdf(file_content)
        
        if not text.strip():
            return {"status": "error", "message": f"No text could be extracted from '{file_name}'"}
        
        # Split into chunks
        if progress_callback:
            progress_callback(0.2, "Splitting text into chunks...")
        chunks = self.text_splitter.split_text(text)
        
        if not chunks:
            return {"status": "error", "message": f"No chunks created from '{file_name}'"}
        
        # Generate embeddings
        texts = [chunk for chunk in chunks]
        embeddings = self.get_embeddings(texts, progress_callback)
        
        # Create points
        if progress_callback:
            progress_callback(0.9, "Storing in vector database...")
        
        points = [
            PointStruct(
                id=self.next_point_id + i,
                vector=embedding,
                payload={
                    "text": chunk,
                    "source": file_name,
                    "chunk_id": i
                }
            )
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        
        # Upsert to Qdrant
        self.qdrant_client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        
        # Update tracking
        self.next_point_id += len(points)
        self.indexed_files[file_name] = file_hash
        self._save_indexed_files()
        
        if progress_callback:
            progress_callback(1.0, "Complete!")
        
        return {
            "status": "success", 
            "message": f"Successfully indexed '{file_name}'",
            "chunks": len(chunks)
        }
    
    def search(self, query: str, top_k: int = 5) -> List[dict]:
        """Perform vector search."""
        query_embedding = self.get_embeddings([query])[0]
        
        results = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k
        )
        
        search_results = []
        for result in results.points:
            search_results.append({
                "text": result.payload["text"],
                "source": result.payload["source"],
                "score": result.score
            })
        
        return search_results
    
    def generate_response(self, query: str, context_chunks: List[dict]) -> str:
        """Generate response using Azure OpenAI."""
        context = "\n\n---\n\n".join([
            f"Source: {chunk['source']}\n{chunk['text']}"
            for chunk in context_chunks
        ])
        
        system_prompt = """You are a precise assistant that ONLY answers questions using the exact information provided in the context.

STRICT RULES:
1. ONLY use information that is explicitly stated in the provided context.
2. DO NOT add any external knowledge, assumptions, or creative interpretations.
3. DO NOT elaborate beyond what is in the context.
4. If the exact answer is NOT found in the context, respond with: "Data not found in the provided documents."
5. Quote or paraphrase directly from the context when answering.
6. Always cite the source document name for each piece of information.
7. If only partial information is available, state what is found and mention that complete information is not available.
8. Be concise and factual."""
        
        user_prompt = f"""Context from PDF documents:
{context}

Question: {query}

Answer ONLY using the information from the context above. If the answer is not in the context, respond with "Data not found in the provided documents."
"""
        
        try:
            response = self.openai_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_completion_tokens=16384,
                # temperature=0.0,
                model=self.chat_deployment
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {e}"
    
    def query(self, question: str, top_k: int = 5) -> tuple:
        """Complete RAG pipeline."""
        context_chunks = self.search(question, top_k=top_k)
        
        if not context_chunks:
            return "No relevant documents found to answer your question.", []
        
        response = self.generate_response(question, context_chunks)
        return response, context_chunks


@st.cache_resource
def get_qdrant_client(db_path: str):
    """Get a cached Qdrant client instance to avoid multiple access issues."""
    return QdrantClient(path=db_path)


def initialize_rag_app():
    """Initialize RAG application from session state configuration."""
    if not all([
        st.session_state.get("azure_endpoint"),
        st.session_state.get("azure_api_key"),
        st.session_state.get("chat_deployment"),
        st.session_state.get("embedding_deployment")
    ]):
        return None
    
    try:
        db_path = Path(__file__).parent.parent / "qdrant_data_streamlit"
        return StreamlitRAGApplication(
            db_path=str(db_path),
            azure_endpoint=st.session_state.azure_endpoint,
            azure_api_key=st.session_state.azure_api_key,
            chat_deployment=st.session_state.chat_deployment,
            embedding_deployment=st.session_state.embedding_deployment
        )
    except Exception as e:
        st.error(f"Error initializing RAG application: {e}")
        return None


def main():
    """Main Streamlit application."""
    
    # Initialize session state with values from .env file
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_initialized" not in st.session_state:
        st.session_state.rag_initialized = False
    if "azure_endpoint" not in st.session_state:
        st.session_state.azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    if "azure_api_key" not in st.session_state:
        st.session_state.azure_api_key = os.getenv("AZURE_OPENAI_API_KEY", "")
    if "chat_deployment" not in st.session_state:
        st.session_state.chat_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5")
    if "embedding_deployment" not in st.session_state:
        st.session_state.embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
    
    # Header
    st.title("🤖 RAG Chatbot")
    st.markdown("*Ask questions about your PDF documents*")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Azure OpenAI Configuration
        st.subheader("Azure OpenAI Settings")
        
        azure_endpoint = st.text_input(
            "Azure OpenAI Endpoint",
            value=st.session_state.azure_endpoint,
            placeholder="https://your-resource.openai.azure.com/",
            type="default"
        )
        
        azure_api_key = st.text_input(
            "Azure OpenAI API Key",
            value=st.session_state.azure_api_key,
            type="password",
            placeholder="Enter your API key"
        )
        
        chat_deployment = st.text_input(
            "Chat Model Deployment",
            value=st.session_state.chat_deployment,
            placeholder="gpt-5"
        )
        
        embedding_deployment = st.text_input(
            "Embedding Model Deployment",
            value=st.session_state.embedding_deployment,
            placeholder="text-embedding-3-small"
        )
        
        # Save configuration button
        if st.button("💾 Save Configuration", use_container_width=True):
            st.session_state.azure_endpoint = azure_endpoint
            st.session_state.azure_api_key = azure_api_key
            st.session_state.chat_deployment = chat_deployment
            st.session_state.embedding_deployment = embedding_deployment
            st.session_state.rag_initialized = False
            st.success("Configuration saved!")
            st.rerun()
        
        st.divider()
        
        # Connection status
        st.subheader("📊 Status")
        if all([azure_endpoint, azure_api_key, chat_deployment, embedding_deployment]):
            try:
                rag_app = initialize_rag_app()
                if rag_app:
                    info = rag_app.get_collection_info()
                    st.success("✅ Connected")
                    st.metric("Indexed Chunks", info["points_count"])
                    st.metric("Indexed Files", len(info["indexed_files"]))
                    
                    if info["indexed_files"]:
                        with st.expander("📁 Indexed Files"):
                            for f in info["indexed_files"]:
                                st.text(f"• {f}")
                else:
                    st.warning("⚠️ Not connected")
            except Exception as e:
                st.error(f"❌ Connection error: {str(e)[:50]}...")
        else:
            st.warning("⚠️ Please configure Azure OpenAI settings")
        
        st.divider()
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    # PDF Upload Section
    with col1:
        st.header("📄 Upload PDFs")
        
        uploaded_files = st.file_uploader(
            "Choose PDF files to index",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload PDF files to add them to the knowledge base"
        )
        
        if uploaded_files:
            if st.button("📥 Index Uploaded PDFs", use_container_width=True):
                if not all([azure_endpoint, azure_api_key, chat_deployment, embedding_deployment]):
                    st.error("Please configure Azure OpenAI settings first!")
                else:
                    rag_app = initialize_rag_app()
                    if rag_app:
                        for uploaded_file in uploaded_files:
                            with st.status(f"Processing {uploaded_file.name}...", expanded=True) as status:
                                progress_bar = st.progress(0)
                                status_text = st.empty()
                                
                                def update_progress(progress, text):
                                    progress_bar.progress(progress)
                                    status_text.text(text)
                                
                                file_content = uploaded_file.read()
                                result = rag_app.index_pdf(
                                    uploaded_file.name,
                                    file_content,
                                    progress_callback=update_progress
                                )
                                
                                if result["status"] == "success":
                                    status.update(label=f"✅ {result['message']} ({result['chunks']} chunks)", state="complete")
                                elif result["status"] == "skipped":
                                    status.update(label=f"⏭️ {result['message']}", state="complete")
                                else:
                                    status.update(label=f"❌ {result['message']}", state="error")
                        
                        st.success("Indexing complete!")
                        st.rerun()
    
    # Chat Section
    with col2:
        st.header("💬 Chat")
        
        # Check if configured
        if not all([
            st.session_state.azure_endpoint,
            st.session_state.azure_api_key,
            st.session_state.chat_deployment,
            st.session_state.embedding_deployment
        ]):
            st.info("👈 Please configure Azure OpenAI settings in the sidebar to start chatting.")
        else:
            # Chat container
            chat_container = st.container(height=400)
            
            with chat_container:
                # Display chat messages
                for message in st.session_state.messages:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])
                        if "sources" in message and message["sources"]:
                            with st.expander("📚 Sources"):
                                for i, source in enumerate(message["sources"], 1):
                                    st.markdown(f"**{i}. {source['source']}** (relevance: {source['score']:.2%})")
                                    st.text(source["text"][:200] + "..." if len(source["text"]) > 200 else source["text"])
                                    st.divider()
            
            # Chat input
            if prompt := st.chat_input("Ask a question about your documents..."):
                # Add user message
                st.session_state.messages.append({"role": "user", "content": prompt})
                
                # Generate response
                rag_app = initialize_rag_app()
                if rag_app:
                    info = rag_app.get_collection_info()
                    if info["points_count"] == 0:
                        response = "No documents have been indexed yet. Please upload and index some PDFs first."
                        sources = []
                    else:
                        with st.spinner("Searching and generating response..."):
                            response, sources = rag_app.query(prompt, top_k=5)
                    
                    # Add assistant message
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response,
                        "sources": sources
                    })
                else:
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": "Error: Could not initialize RAG application. Please check your configuration."
                    })
                
                st.rerun()
    
    # Footer
    st.divider()
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <small>RAG Chatbot - Powered by Azure OpenAI & Qdrant</small>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
