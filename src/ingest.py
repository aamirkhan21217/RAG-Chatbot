import time
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from src.scraper import load_websites

load_dotenv()

def build_database():
    docs = load_websites()
    print("Splitting text into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    print(f"Creating embeddings for {len(chunks)} chunks...")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    # Add in small batches to stay within free API rate limits
    batch_size = 5
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        while True:
            try:
                vectorstore.add_documents(batch)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print("Rate limit hit, waiting 60 seconds...")
                    time.sleep(60)
                else:
                    raise e
        time.sleep(10)

    print(f"Done! Saved {len(chunks)} chunks to chroma_db.")

if __name__ == "__main__":
    build_database()
