"""
RAG System - Retrieval-Augmented Generation from Website URLs
Fetches content from URLs and generates answers based on retrieved information
"""

import requests
from bs4 import BeautifulSoup
import re

class URLBasedRAG:
    def __init__(self):
        self.knowledge_base = {}
        self.source_url = None
        
    def fetch_and_parse_url(self, url):
        """Fetch content from URL and parse into chunks"""
        try:
            print(f"\n📡 Fetching content from: {url}")
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            print("✅ Content fetched successfully")
            print("🔍 Parsing and chunking content...")
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script, style, and nav elements
            for element in soup(["script", "style", "nav", "footer"]):
                element.decompose()
            
            # Extract text from paragraphs, headers, and divs
            paragraphs = []
            for tag in soup.find_all(['p', 'h1', 'h2', 'h3', 'li', 'span']):
                text = tag.get_text(strip=True)
                if text and len(text) > 30:  # Only meaningful chunks
                    paragraphs.append(text)
            
            # Create knowledge base from paragraphs
            self.knowledge_base = {}
            for i, para in enumerate(paragraphs, 1):
                # Clean up text
                para = re.sub(r'\s+', ' ', para).strip()
                if len(para) > 50:  # Store meaningful paragraphs
                    self.knowledge_base[f"Section_{i}"] = para
            
            self.source_url = url
            print(f"✅ Extracted {len(self.knowledge_base)} sections from URL\n")
            return True
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error fetching URL: {e}\n")
            return False
    
    def retrieve_relevant_sections(self, query, top_k=3):
        """Find most relevant sections based on query"""
        if not self.knowledge_base:
            return []
        
        query_words = set(query.lower().split())
        scores = {}
        
        for section_id, content in self.knowledge_base.items():
            content_words = set(content.lower().split())
            # Calculate similarity score
            matching_words = len(query_words & content_words)
            scores[section_id] = matching_words
        
        # Sort by relevance and return top-k
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [section_id for section_id, _ in ranked[:top_k] if scores[section_id] > 0]
    
    def generate_answer(self, query, retrieved_sections):
        """Generate answer from retrieved sections"""
        if not retrieved_sections:
            return "❌ No relevant information found in the source. Try a different query."
        
        # Build context from retrieved sections
        context = ""
        for i, section_id in enumerate(retrieved_sections, 1):
            context += f"\n[Excerpt {i}]: {self.knowledge_base[section_id][:500]}..."
        
        answer = f"""
{'='*70}
📌 Query: {query}
{'='*70}

📚 Retrieved Information from: {self.source_url}
{context}

{'='*70}
✨ Summary: Based on the information retrieved from the website, 
the relevant sections have been provided above.
{'='*70}
"""
        return answer
    
    def answer_query(self, query):
        """Complete RAG pipeline: Retrieve + Generate"""
        print(f"\n🔎 Processing query: '{query}'")
        
        # Retrieve relevant sections
        relevant_sections = self.retrieve_relevant_sections(query, top_k=3)
        
        # Generate answer
        answer = self.generate_answer(query, relevant_sections)
        print(answer)
        
        return answer


def main():
    """Main function to run URL-based RAG system"""
    print("\n" + "="*70)
    print("🚀 RAG System - Website-Based Knowledge Retrieval")
    print("="*70)
    
    rag = URLBasedRAG()
    
    # Step 1: Get URL from user
    print("\nEnter the website URL to extract knowledge from:")
    print("Examples:")
    print("  - https://en.wikipedia.org/wiki/Artificial_intelligence")
    print("  - https://en.wikipedia.org/wiki/Python_(programming_language)")
    print("  - https://en.wikipedia.org/wiki/Machine_learning")
    
    url = input("\n🔗 Enter URL: ").strip()
    
    if not url.startswith('http'):
        url = 'https://' + url
    
    # Fetch and parse URL
    success = rag.fetch_and_parse_url(url)
    
    if not success:
        print("❌ Failed to fetch content. Please check the URL and try again.")
        return
    
    # Step 2: Interactive query loop
    print("\n" + "="*70)
    print("📝 Ask questions about the content (type 'quit' to exit)")
    print("="*70)
    
    while True:
        query = input("\n❓ Your question: ").strip()
        
        if query.lower() == 'quit':
            print("\n👋 Goodbye!")
            break
        
        if query:
            rag.answer_query(query)
        else:
            print("⚠️  Please enter a valid question.")


if __name__ == "__main__":
    main()
