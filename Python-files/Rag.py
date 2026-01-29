"""
RAG (Retrieval-Augmented Generation) Application
This application:
1. Loads PDFs from a specified folder
2. Extracts and chunks text using LangChain
3. Stores embeddings in Qdrant vector database (persistent local storage)
4. Performs vector search for queries
5. Uses Azure OpenAI for response generation
6. Tracks indexed files to avoid re-indexing
"""

import os
import json
import hashlib
from pathlib import Path
from typing import List, Set, Dict
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# PDF Processing
from pypdf import PdfReader

# LangChain for text splitting
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Qdrant for vector storage
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

# Azure OpenAI
from openai import AzureOpenAI


class RAGApplication:
    """A simple RAG application using Qdrant and Azure OpenAI with persistent storage."""
    
    def __init__(self, pdf_folder: str, db_path: str = None, collection_name: str = "pdf_documents"):
        """
        Initialize the RAG application.
        
        Args:
            pdf_folder: Path to the folder containing PDF files
            db_path: Path to the local Qdrant database folder
            collection_name: Name of the Qdrant collection
        """
        self.pdf_folder = Path(pdf_folder)
        self.collection_name = collection_name
        
        # Set up database path (default to qdrant_data folder in project root)
        if db_path is None:
            self.db_path = Path(__file__).parent.parent / "qdrant_data"
        else:
            self.db_path = Path(db_path)
        
        # Create database directory if it doesn't exist
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        # Path for tracking indexed files
        self.index_tracker_path = self.db_path / "indexed_files.json"
        
        # Initialize Azure OpenAI client for embeddings
        print("Initializing Azure OpenAI embedding client...")
        self.embedding_client = AzureOpenAI(
            api_version=os.getenv("AZURE_OPENAI_EMBEDDING_API_VERSION", "2024-02-01"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        )
        self.embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
        self.embedding_dim = 1536  # Dimension for text-embedding-3-small
        
        # Initialize Qdrant client with persistent local storage
        print(f"Initializing Qdrant client (persistent storage at: {self.db_path})...")
        self.qdrant_client = QdrantClient(path=str(self.db_path))
        
        # Initialize Azure OpenAI client for chat
        print("Initializing Azure OpenAI chat client...")
        self.openai_client = AzureOpenAI(
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        )
        self.deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5")
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Load indexed files tracker
        self.indexed_files = self._load_indexed_files()
        
        # Create or verify Qdrant collection
        self._create_collection()
        
        # Get next available point ID
        self.next_point_id = self._get_next_point_id()
    
    def _load_indexed_files(self) -> Dict[str, str]:
        """Load the tracker of indexed files from disk."""
        if self.index_tracker_path.exists():
            try:
                with open(self.index_tracker_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading index tracker: {e}")
        return {}
    
    def _save_indexed_files(self):
        """Save the tracker of indexed files to disk."""
        try:
            with open(self.index_tracker_path, 'w') as f:
                json.dump(self.indexed_files, f, indent=2)
        except Exception as e:
            print(f"Error saving index tracker: {e}")
    
    def _get_file_hash(self, file_path: Path) -> str:
        """Calculate MD5 hash of a file to detect changes."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def _get_next_point_id(self) -> int:
        """Get the next available point ID for Qdrant."""
        try:
            # Check if collection exists and has points
            collection_info = self.qdrant_client.get_collection(self.collection_name)
            return collection_info.points_count
        except Exception:
            return 0
    
    def _create_collection(self):
        """Create Qdrant collection if it doesn't exist."""
        try:
            # Check if collection already exists
            collections = self.qdrant_client.get_collections()
            collection_names = [c.name for c in collections.collections]
            
            if self.collection_name in collection_names:
                print(f"Collection '{self.collection_name}' already exists, using existing collection")
                collection_info = self.qdrant_client.get_collection(self.collection_name)
                print(f"  Current points in collection: {collection_info.points_count}")
            else:
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dim,
                        distance=Distance.COSINE
                    )
                )
                print(f"Created new collection: {self.collection_name}")
        except Exception as e:
            print(f"Error with collection: {e}")
    
    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as string
        """
        text = ""
        try:
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            print(f"Error reading {pdf_path}: {e}")
        return text
    
    def _is_file_indexed(self, pdf_path: Path) -> bool:
        """Check if a file has already been indexed (and hasn't changed)."""
        file_name = pdf_path.name
        current_hash = self._get_file_hash(pdf_path)
        
        if file_name in self.indexed_files:
            stored_hash = self.indexed_files[file_name]
            if stored_hash == current_hash:
                return True
            else:
                print(f"  File '{file_name}' has been modified, will re-index")
                # Remove old entries for this file
                self._remove_file_from_index(file_name)
        return False
    
    def _remove_file_from_index(self, file_name: str):
        """Remove all indexed entries for a specific file."""
        try:
            # Delete points with matching source from Qdrant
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
            # Remove from tracker
            if file_name in self.indexed_files:
                del self.indexed_files[file_name]
                self._save_indexed_files()
            print(f"  Removed old index entries for '{file_name}'")
        except Exception as e:
            print(f"  Error removing old entries: {e}")
    
    def process_pdfs(self) -> List[dict]:
        """
        Process all PDFs in the folder, skipping already indexed files.
        
        Returns:
            List of document chunks with metadata (only for new/modified files)
        """
        all_chunks = []
        pdf_files = list(self.pdf_folder.glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {self.pdf_folder}")
            return all_chunks
        
        print(f"Found {len(pdf_files)} PDF files")
        
        # Track statistics
        skipped = 0
        processed = 0
        
        for pdf_path in pdf_files:
            # Check if file is already indexed
            if self._is_file_indexed(pdf_path):
                print(f"Skipping (already indexed): {pdf_path.name}")
                skipped += 1
                continue
            
            print(f"Processing: {pdf_path.name}")
            processed += 1
            
            # Extract text
            text = self.extract_text_from_pdf(pdf_path)
            
            if not text.strip():
                print(f"  No text extracted from {pdf_path.name}")
                continue
            
            # Split into chunks
            chunks = self.text_splitter.split_text(text)
            print(f"  Created {len(chunks)} chunks")
            
            # Calculate file hash for tracking
            file_hash = self._get_file_hash(pdf_path)
            
            # Add metadata
            for i, chunk in enumerate(chunks):
                all_chunks.append({
                    "text": chunk,
                    "source": pdf_path.name,
                    "chunk_id": i,
                    "file_hash": file_hash
                })
        
        print(f"\nSummary: {processed} new files to index, {skipped} files already indexed")
        return all_chunks
    
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings using Azure OpenAI text-embedding-3-small.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        # Azure OpenAI has a limit on batch size, process in batches
        batch_size = 16
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            print(f"  Generating embeddings for batch {i//batch_size + 1}...")
            
            response = self.embedding_client.embeddings.create(
                input=batch,
                model=self.embedding_deployment
            )
            
            # Sort by index to maintain order
            batch_embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def index_documents(self, chunks: List[dict]):
        """
        Index document chunks into Qdrant and track indexed files.
        
        Args:
            chunks: List of document chunks with metadata
        """
        if not chunks:
            print("No new chunks to index")
            return
        
        print(f"Indexing {len(chunks)} chunks...")
        
        # Generate embeddings using Azure OpenAI
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.get_embeddings(texts)
        
        # Create points for Qdrant with unique IDs
        points = [
            PointStruct(
                id=self.next_point_id + i,
                vector=embedding,
                payload={
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "chunk_id": chunk["chunk_id"]
                }
            )
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        
        # Upsert to Qdrant
        self.qdrant_client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        
        # Update next point ID
        self.next_point_id += len(points)
        
        # Track indexed files
        files_indexed = set()
        for chunk in chunks:
            source = chunk["source"]
            if source not in files_indexed:
                self.indexed_files[source] = chunk.get("file_hash", "")
                files_indexed.add(source)
        
        # Save the tracker
        self._save_indexed_files()
        
        print(f"Successfully indexed {len(points)} chunks from {len(files_indexed)} files")
        print(f"Total points in collection: {self.next_point_id}")
    
    def search(self, query: str, top_k: int = 5) -> List[dict]:
        """
        Perform vector search for the query.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of search results with text and metadata
        """
        # Generate query embedding using Azure OpenAI
        query_embedding = self.get_embeddings([query])[0]
        
        # Search in Qdrant (using query method for newer versions)
        results = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k
        )
        
        # Format results
        search_results = []
        for result in results.points:
            search_results.append({
                "text": result.payload["text"],
                "source": result.payload["source"],
                "score": result.score
            })
        
        return search_results
    
    def generate_response(self, query: str, context_chunks: List[dict]) -> str:
        """
        Generate response using Azure OpenAI with retrieved context.
        
        Args:
            query: User query
            context_chunks: Retrieved context chunks
            
        Returns:
            Generated response
        """
        # Build context string
        context = "\n\n---\n\n".join([
            f"Source: {chunk['source']}\n{chunk['text']}"
            for chunk in context_chunks
        ])
        
        # Create strict prompt - only answer from provided context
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
                # temperature=0.1,  # Set to 0 for deterministic, factual responses
                model=self.deployment
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {e}"
    
    def query(self, question: str, top_k: int = 5) -> str:
        """
        Complete RAG pipeline: search and generate response.
        
        Args:
            question: User question
            top_k: Number of context chunks to retrieve
            
        Returns:
            Generated response
        """
        print(f"\nSearching for relevant documents...")
        context_chunks = self.search(question, top_k=top_k)
        
        if not context_chunks:
            return "No relevant documents found to answer your question."
        
        print(f"Found {len(context_chunks)} relevant chunks")
        for i, chunk in enumerate(context_chunks, 1):
            print(f"  {i}. {chunk['source']} (score: {chunk['score']:.4f})")
        
        print("\nGenerating response...")
        response = self.generate_response(question, context_chunks)
        
        return response


def main():
    """Main function to run the RAG application."""
    # Configuration
    PDF_FOLDER = r"Datasets"
    DB_PATH = r"qdrant_data"
    
    # Initialize RAG application
    print("=" * 60)
    print("RAG Application - PDF Question Answering")
    print("=" * 60)
    
    rag = RAGApplication(pdf_folder=PDF_FOLDER, db_path=DB_PATH)
    
    # Process and index PDFs (only new/modified files)
    print("\n--- Checking PDFs ---")
    chunks = rag.process_pdfs()
    
    if chunks:
        print("\n--- Indexing New Documents ---")
        rag.index_documents(chunks)
    else:
        # Check if we have any indexed documents
        try:
            collection_info = rag.qdrant_client.get_collection(rag.collection_name)
            if collection_info.points_count > 0:
                print(f"\nAll files already indexed. {collection_info.points_count} chunks available for querying.")
            else:
                print("\nNo documents to index. Please add PDF files to the Datasets folder.")
                return
        except Exception:
            print("\nNo documents to index. Please add PDF files to the Datasets folder.")
            return
    
    # Interactive query loop
    print("\n" + "=" * 60)
    print("Ready to answer questions! Type 'quit' to exit.")
    print("=" * 60)
    
    while True:
        print("\n")
        question = input("Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not question:
            continue
        
        response = rag.query(question, top_k=5)
        print("\n--- Answer ---")
        print(response)


if __name__ == "__main__":
    main()
