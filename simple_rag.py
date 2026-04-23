"""
Simple RAG Example - Retrieval-Augmented Generation
Demonstrates the basic concept of RAG with a small knowledge base
"""

# Step 1: Create a simple knowledge base (documents)
knowledge_base = {
    "Python": "Python is a high-level programming language created in 1991. It's known for being easy to learn and read. Used for web development, data science, and automation.",
    "JavaScript": "JavaScript is a programming language primarily used for web development. It runs in browsers and can create interactive web pages. Also used for backend with Node.js.",
    "RAG": "RAG (Retrieval-Augmented Generation) combines information retrieval with AI generation. It retrieves relevant documents first, then uses them to generate accurate answers.",
    "Machine Learning": "Machine Learning is a subset of AI that enables computers to learn from data without explicit programming. Used in image recognition, recommendations, and predictions.",
}

# Step 2: Simple Retrieval Function - Find the most relevant document
def retrieve_relevant_docs(query, docs=knowledge_base, top_k=1):
    """Find documents relevant to the query"""
    scores = {}
    query_words = set(query.lower().split())
    
    for topic, content in docs.items():
        # Count matching words between query and document
        doc_words = set(content.lower().split())
        matching_words = len(query_words & doc_words)
        scores[topic] = matching_words
    
    # Return top-k most relevant documents
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc[0] for doc in ranked[:top_k]]

# Step 3: Generation Function - Generate answer based on retrieved info
def generate_answer(query, retrieved_docs):
    """Generate answer using retrieved documents"""
    context = "\n".join([f"- {doc}: {knowledge_base[doc]}" for doc in retrieved_docs])
    
    answer = f"""
Question: {query}

Retrieved Information:
{context}

Answer: Based on the information above, {query.lower().rstrip('?')} is covered in: {', '.join(retrieved_docs)}
"""
    return answer.strip()

# Step 4: RAG Pipeline - Tie it all together
def rag_pipeline(query):
    """Complete RAG pipeline: Retrieve + Generate"""
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print('='*60)
    
    # Retrieve
    print("\n[RETRIEVAL] Searching knowledge base...")
    relevant_docs = retrieve_relevant_docs(query)
    print(f"Found: {relevant_docs}")
    
    # Generate
    print("\n[GENERATION] Generating answer...")
    answer = generate_answer(query, relevant_docs)
    print(answer)

# Run Examples
if __name__ == "__main__":
    print("🚀 Simple RAG Example\n")
    
    # Example 1
    rag_pipeline("What is Python used for?")
    
    # Example 2
    rag_pipeline("Tell me about machine learning")
    
    # Example 3
    rag_pipeline("How does RAG work?")
