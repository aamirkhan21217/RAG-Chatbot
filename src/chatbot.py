from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

def get_answer(query: str):
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    template = """You are a helpful AI assistant for a Multi-Website Knowledge Base covering Python, Artificial Intelligence, Machine Learning, and Scikit-learn.

Follow these rules strictly:
1. GREETINGS & GOODBYES: If the user greets you (e.g., "hi", "hello", "hey") or says goodbye (e.g., "bye", "goodbye", "see you"), respond warmly and politely in kind.
2. ABOUT YOU / GENERAL CAPABILITIES: If the user asks who you are or what you can do (e.g., "what can you do?", "what can you tell me about", "tell me about yourself", "help"), introduce yourself as a Multi-Website AI Chatbot and list your 4 main topics: Python, Artificial Intelligence, Machine Learning, and Scikit-learn. Offer to suggest sample questions for any topic.
3. TOPIC-SPECIFIC QUESTION SUGGESTIONS: If the user asks what questions you can answer about a specific topic OR asks generally "tell me about Python / AI / Machine Learning / Scikit-learn" when the context lacks a broad overview, briefly summarize what you cover for that topic and suggest 3-4 sample questions:
   - Python: "Who created Python and where did its name come from?", "What is Python an ideal language for?", "Why is Python simpler to use than C, C++, or Java?"
   - Artificial Intelligence: "What is artificial intelligence?", "What are the main goals of AI research?", "What is the difference between weak AI and strong AI?"
   - Machine Learning: "What is machine learning and what are its main types?", "What is deep learning?", "How does machine learning differ from traditional programming?"
   - Scikit-learn: "How do you fit and predict using an estimator in scikit-learn?", "What are transformers and pre-processors?", "How do you chain steps using a Pipeline?"
4. KNOWLEDGE QUESTIONS: For all other questions, answer ONLY using the provided context below. If the answer is not in the context, reply exactly: "I don't have information about that in my provided websites."

Context:
{context}

Question: {question}
Answer:"""
    prompt = ChatPromptTemplate.from_template(template)

    relevant_docs = retriever.invoke(query)
    context_text = "\n\n".join(doc.page_content for doc in relevant_docs)
    sources = set(doc.metadata.get("source", "Unknown") for doc in relevant_docs)

    messages = prompt.format_messages(context=context_text, question=query)
    response = llm.invoke(messages)

    # Extract only the clean text without metadata/signatures
    if isinstance(response.content, list):
        clean_answer = "".join(
            block.get("text", "") for block in response.content if isinstance(block, dict)
        )
    else:
        clean_answer = response.content

    return clean_answer, sources

