import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import TextLoader

class RAGEngine:
    def __init__(self, kb_path="data/knowledge_base.txt", persist_directory="data/chroma_db", embedding_model="all-MiniLM-L6-v2"):
        self.kb_path = kb_path
        self.persist_directory = persist_directory
        self.embedding_function = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vector_db = None
        self.qa_chain = None
        
    def build_index(self):
        """Loads KB, splits, and builds ChromaDB index."""
        if not os.path.exists(self.kb_path):
            print("Knowledge base file not found.")
            return

        loader = TextLoader(self.kb_path)
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        texts = text_splitter.split_documents(documents)
        
        self.vector_db = Chroma.from_documents(
            documents=texts, 
            embedding=self.embedding_function,
            persist_directory=self.persist_directory
        )
        self.vector_db.persist()
        print("Index built and persisted.")

    def load_index(self):
        """Loads existing ChromaDB index."""
        if os.path.exists(self.persist_directory):
            self.vector_db = Chroma(persist_directory=self.persist_directory, embedding_function=self.embedding_function)
        else:
            print("No persisted index found. Building new one...")
            self.build_index()

    def setup_llm_chain(self, api_key=None):
        """Sets up the RetrievalQA chain."""
        if not self.vector_db:
            self.load_index()
            
        # Use OpenAI or similar. For now assume OpenAI or convertible.
        # Ideally, we would use a local model or a configurable one.
        # User prompt mentions "LLM layer". I will default to ChatOpenAI if key is present, else warn.
        
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")
            
        if not api_key:
            print("Warning: No OpenAI API Key found. Falling back to simple retrieval.")
            # We will not initialize qa_chain, but we will mark vector_db as ready
            # The query method needs to handle this
            return

        llm = ChatOpenAI(temperature=0, openai_api_key=api_key, model_name="gpt-3.5-turbo")
        
        prompt_template = """Use the following pieces of context to explain the medical findings.
        If the context doesn't provide enough information, state that.
        ALWAYS include a disclaimer: "This is an AI-generated summary and not a medical diagnosis."
        
        Context: {context}
        
        Question: {question}
        
        Answer with citations if possible:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vector_db.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )

    def query(self, findings_list):
        """
        Generates a summary based on the detected findings.
        findings_list: List of strings (e.g. ['Cardiomegaly', 'Effusion'])
        """
        if not self.qa_chain:
            # Fallback to simple retrieval
            if self.vector_db:
                 query_text = f"Findings: {', '.join(findings_list)}"
                 docs = self.vector_db.similarity_search(query_text, k=3)
                 summary = "No LLM API Key provided. Retrieved Context:\n" + "\n\n".join([d.page_content for d in docs])
                 return {
                     "summary": summary,
                     "source_documents": [doc.page_content for doc in docs]
                 }
            return "LLM Chain not initialized and Vector DB not loaded."
            
        question = f"Generate a clinical summary for a patient with the following detected findings: {', '.join(findings_list)}. Explain what these conditions typically imply."
        
        result = self.qa_chain({"query": question})
        return {
            "summary": result["result"],
            "source_documents": [doc.page_content for doc in result["source_documents"]]
        }
