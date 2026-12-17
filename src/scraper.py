import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from data.urls import URLS

def load_websites():
    print("Loading content from websites...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    docs = []
    for url in URLS:
        try:
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Extract clean text from headings, paragraphs, and list items
            paragraphs = [
                tag.get_text(" ", strip=True)
                for tag in soup.find_all(["h1", "h2", "h3", "p", "li"])
                if len(tag.get_text(strip=True)) > 30
            ]
            clean_text = "\n\n".join(paragraphs)
            if clean_text:
                docs.append(Document(page_content=clean_text, metadata={"source": url}))
                print(f"Loaded {url}: {len(clean_text)} chars")
        except Exception as e:
            print(f"Failed to load {url}: {e}")
    return docs
