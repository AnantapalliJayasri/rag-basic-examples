"""
RAG System with ChromaDB - Retrieval-Augmented Generation
Fetches content from URLs and stores retrieved chunks in ChromaDB vector database
"""

import requests
from bs4 import BeautifulSoup
import chromadb
import re
from datetime import datetime

class ChromaDBRAG:
    def __init__(self, collection_name="rag_collection"):
        """Initialize ChromaDB client and collection"""
        print("\n📦 Initializing ChromaDB...")
        
        # Initialize ChromaDB (persistent storage in ./chroma_data)
        self.client = chromadb.PersistentClient(path="./chroma_data")
        
        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        self.source_url = None
        print("✅ ChromaDB initialized successfully\n")
    
    def fetch_and_parse_url(self, url):
        """Fetch content from URL and parse into chunks"""
        try:
            print(f"📡 Fetching content from: {url}")
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            print("✅ Content fetched successfully")
            print("🔍 Parsing and chunking content...")
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script, style, nav elements
            for element in soup(["script", "style", "nav", "footer"]):
                element.decompose()
            
            # Extract text from paragraphs, headers, and divs
            paragraphs = []
            for tag in soup.find_all(['p', 'h1', 'h2', 'h3', 'li', 'span']):
                text = tag.get_text(strip=True)
                if text and len(text) > 30:
                    paragraphs.append(text)
            
            # Store chunks in ChromaDB
            self.store_chunks_in_chromadb(paragraphs, url)
            self.source_url = url
            
            return True
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error fetching URL: {e}\n")
            return False
    
    def store_chunks_in_chromadb(self, paragraphs, url):
        """Store document chunks in ChromaDB"""
        print(f"💾 Storing {len(paragraphs)} chunks in ChromaDB...")
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        
        for i, para in enumerate(paragraphs, 1):
            # Clean up text
            para = re.sub(r'\s+', ' ', para).strip()
            
            if len(para) > 50:  # Store only meaningful chunks
                ids.append(f"chunk_{i}")
                documents.append(para)
                metadatas.append({
                    "source": url,
                    "chunk_id": i,
                    "timestamp": datetime.now().isoformat()
                })
        
        # Add to ChromaDB
        if ids:
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
            print(f"✅ Stored {len(ids)} chunks in ChromaDB\n")
    
    def retrieve_relevant_chunks(self, query, top_k=5):
        """Retrieve relevant chunks from ChromaDB using semantic search"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                where={"source": self.source_url} if self.source_url else None
            )
            
            return {
                'ids': results['ids'][0] if results['ids'] else [],
                'documents': results['documents'][0] if results['documents'] else [],
                'distances': results['distances'][0] if results['distances'] else [],
                'metadatas': results['metadatas'][0] if results['metadatas'] else []
            }
        except Exception as e:
            print(f"❌ Error retrieving from ChromaDB: {e}")
            return {'ids': [], 'documents': [], 'distances': [], 'metadatas': []}
    
    def generate_answer(self, query, retrieved_data):
        """Generate answer from retrieved chunks"""
        documents = retrieved_data['documents']
        distances = retrieved_data['distances']
        
        if not documents:
            return "❌ No relevant information found in the database. Try a different query or add more content."
        
        # Build context from retrieved chunks - FULL CONTENT
        context = ""
        for i, (doc, distance) in enumerate(zip(documents, distances), 1):
            similarity = 1 - distance  # Convert distance to similarity (0-1)
            context += f"\n{'='*78}\n[Result {i}] (Similarity: {similarity:.2%})\n{'='*78}\n{doc}\n"
        
        answer = f"""
{'='*80}
🔍 Query: {query}
{'='*80}

📚 Retrieved {len(documents)} relevant sections from ChromaDB:
{context}

{'='*80}
✨ Summary: The information above is retrieved from the stored documents using
semantic similarity search in ChromaDB.
{'='*80}
"""
        return answer
    
    def answer_query(self, query, top_k=5):
        """Complete RAG pipeline: Retrieve + Generate"""
        print(f"\n🔎 Processing query: '{query}'")
        
        # Retrieve relevant chunks
        retrieved_data = self.retrieve_relevant_chunks(query, top_k=top_k)
        
        # Generate answer
        answer = self.generate_answer(query, retrieved_data)
        print(answer)
        
        return answer
    
    def get_collection_stats(self):
        """Get statistics about the ChromaDB collection"""
        count = self.collection.count()
        print(f"\n📊 Collection Statistics:")
        print(f"   - Total chunks stored: {count}")
        print(f"   - Collection name: {self.collection.name}")
        return count
    
    def list_sources(self):
        """List all sources in the collection"""
        try:
            # Get all items to extract unique sources
            data = self.collection.get(include=["metadatas"])
            sources = set()
            for metadata in data['metadatas']:
                if 'source' in metadata:
                    sources.add(metadata['source'])
            
            print(f"\n📚 Sources in database:")
            for source in sources:
                print(f"   - {source}")
            return list(sources)
        except Exception as e:
            print(f"Error listing sources: {e}")
            return []


def main():
    """Main function to run ChromaDB-based RAG system"""
    print("\n" + "="*80)
    print("🚀 RAG System with ChromaDB - Persistent Vector Database")
    print("="*80)
    
    rag = ChromaDBRAG()
    
    # Show menu
    while True:
        print("\n" + "="*80)
        print("MENU:")
        print("="*80)
        print("1. Add new URL to database")
        print("2. Ask question about stored content")
        print("3. View database statistics")
        print("4. List all sources")
        print("5. Clear database")
        print("6. Exit")
        print("="*80)
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == "1":
            print("\nEnter the website URL to extract and store:")
            print("Examples:")
            print("  - https://en.wikipedia.org/wiki/Artificial_intelligence")
            print("  - https://en.wikipedia.org/wiki/Python_(programming_language)")
            
            url = input("\n🔗 Enter URL: ").strip()
            
            if not url.startswith('http'):
                url = 'https://' + url
            
            success = rag.fetch_and_parse_url(url)
            if success:
                print("✅ URL content added to ChromaDB!")
            else:
                print("❌ Failed to fetch URL")
        
        elif choice == "2":
            print("\n" + "-"*80)
            print("Ask questions about the stored content")
            print("(type 'back' to return to menu)")
            print("-"*80)
            
            # Ask for number of results
            try:
                top_k_input = input("\nHow many results to retrieve? (default: 5): ").strip()
                top_k = int(top_k_input) if top_k_input else 5
            except ValueError:
                top_k = 5
            
            while True:
                query = input("\n❓ Your question: ").strip()
                
                if query.lower() == 'back':
                    break
                
                if query:
                    rag.answer_query(query, top_k=top_k)
                else:
                    print("⚠️  Please enter a valid question.")
        
        elif choice == "3":
            rag.get_collection_stats()
        
        elif choice == "4":
            rag.list_sources()
        
        elif choice == "5":
            confirm = input("\n⚠️  Delete all data from ChromaDB? (yes/no): ").strip().lower()
            if confirm == "yes":
                rag.client.delete_collection(name=rag.collection.name)
                rag.collection = rag.client.get_or_create_collection(
                    name="rag_collection",
                    metadata={"hnsw:space": "cosine"}
                )
                print("✅ Database cleared!")
            else:
                print("❌ Operation cancelled")
        
        elif choice == "6":
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
