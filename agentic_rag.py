import os
import logging
from pathlib import Path
from tkinter import filedialog, Tk
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from smolagents import Tool, InferenceClientModel, CodeAgent

from huggingface_hub import login
login()

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    def __init__(self):
        self.documents = []
        self.vector_store = None
        self.embeddings = None
        self.document_chunks = []

    def upload_and_process(self, pdf_paths=None):
        # If no paths provided, open file dialog
        if pdf_paths is None:
            root = Tk()
            root.withdraw()  # Hide the root window
            pdf_paths = filedialog.askopenfilenames(
                title="Select PDF files",
                filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")]
            )
            root.destroy()
            
            if not pdf_paths:
                logger.warning("No PDF files selected.")
                return self
        
        for path in pdf_paths:
            loader = PyPDFLoader(path)
            self.documents.extend(loader.load())
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        self.document_chunks = text_splitter.split_documents(self.documents)
        self.embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
        self.vector_store = FAISS.from_documents(self.document_chunks, self.embeddings)
        return self

class RetrieverTool(Tool):
    name = "retriever"
    description = "Uses semantic search to retrieve relevant parts of the document."
    inputs = {"query": {"type": "string", "description": "Search query in affirmative form."}}
    output_type = "string"

    def __init__(self, doc_processor, **kwargs):
        super().__init__(**kwargs)
        self.retriever = doc_processor.vector_store.as_retriever(search_kwargs={'k': 4})

    def forward(self, query: str) -> str:
        docs = self.retriever.invoke(query)
        return "\\nRetrieved documents:\\n" + "".join([f"\\n\\n===== Doc {i} =====\\n{d.page_content}" for i, d in enumerate(docs)])

def run_agent(question):


    doc = DocumentProcessor().upload_and_process()
    retriever_tool = RetrieverTool(doc)
    agent = CodeAgent(
        tools=[retriever_tool],
        model=InferenceClientModel(model_id='meta-llama/Llama-3.3-70B-Instruct'),
        max_steps=2 # specify how many steps the agent should take to answer the question
    )
    return agent.run(question)

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run the Agentic RAG script locally')
    parser.add_argument('question', nargs='?', help='Question to ask the agent. If omitted, you will be prompted.')
    args = parser.parse_args()

    if args.question:
        q = args.question
    else:
        q = input('Enter your question: ')

    print(run_agent(q))