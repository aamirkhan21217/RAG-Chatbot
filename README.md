Custom Multi-Website AI Chatbot

A Python-based chatbot that answers questions strictly using content scraped and indexed from a curated list of technical websites—covering Python, Artificial Intelligence, and Machine Learning.

🎯 Project Goal

To build a focused, reliable Q&A assistant that retrieves answers directly from trusted technical documentation rather than relying on generic web searches or unverified LLM responses.

🌐 Curated Knowledge Sources

The chatbot builds its knowledge base from specific documentation and tutorial pages across these core domains:
• Python Official Docs (python.org)
• Wikipedia (wikipedia.org — AI & ML concepts)
• IBM (ibm.com — AI & Data Science guides)
• Scikit-Learn (scikit-learn.org — Machine Learning documentation)
• Google Machine Learning (google.com — ML crash courses & guides)

🏗️ How It Works (System Architecture)


1. Web Scraping & Text Extraction

• Crawls the predefined list of duplicate-free URLs.
• Extracts clean, readable text and strips out HTML boilerplate.

2. Preprocessing & Indexing

• Chunking & Tokenization: Breaks long articles into manageable, overlapping text chunks.
• Vectorization / Embeddings: Converts text chunks into numerical representations (using dense embeddings with ChromaDB or TF-IDF vectorization) to capture semantic meaning.

3. Retrieval & Answer Generation

• Similarity Search: When a user asks a question, the system compares the query against stored website chunks (via cosine similarity / vector search) to find the top matching passages.
• Grounded Response: Passes the retrieved website context to the LLM (Gemini via LangChain) to generate a clear, accurate answer based solely on those sources.

🛠️ Tech Stack

• Language: Python 3.10+
• Orchestration & LLM: LangChain & Google Gemini API
• Vector Database: ChromaDB
• NLP & Text Matching: NLTK, Scikit-Learn (TF-IDF / Cosine Similarity)
• Web Scraping: BeautifulSoup4 / WebBaseLoader

🗺️ Development Roadmap


Phase 1: Repository & URL Curation

• [x] Initialize GitHub repository and project plan
• [x] Compile and deduplicate target URLs (python.org, scikit-learn.org, ibm.com, wikipedia.org, google.com)
• [ ] Set up local Python environment and dependencies

Phase 2: Data Ingestion Pipeline

• [ ] Build scraper script to fetch and clean text from all target URLs
• [ ] Implement text chunking and embedding generation
• [ ] Store processed vectors locally in ChromaDB

Phase 3: Chatbot & Retrieval Engine

• [ ] Build query retriever to fetch top-k relevant website chunks
• [ ] Connect retriever to Gemini with strict prompt guardrails (answer only from provided context)
• [ ] Add source URL citations to every chatbot response

Phase 4: Interface & Deployment

• [ ] Create an interactive chat interface (CLI or Streamlit)
• [ ] Test accuracy across Python and ML questions
• [ ] Deploy demo (e.g., Hugging Face Spaces)

📂 Planned Project Structure
![Project Structure](Diagram.png)