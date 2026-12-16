from langchain_community.document_loaders import WebBaseLoader
from data.urls import URLS

def load_websites():
    print("Loading content from websites...")
    loader = WebBaseLoader(URLS)
    return loader.load()
