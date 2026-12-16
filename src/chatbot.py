from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

def get_answer(query: str):
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    prompt = ChatPromptTemplate.from_template("""
    Answer the user's question using ONLY the context provided below.
    If the answer is not in the context, say "I don't have information about that in my provided websites."

    Context:
    {context}

    Question: {question}
    """)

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

