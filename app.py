import os
import tempfile
from dotenv import load_dotenv
import streamlit as st

from langsmith import traceable
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

@traceable(name="load_pdf")
def load_pdf(path: str):
    return PyPDFLoader(path).load()

@traceable(name="split_documents")
def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(docs)

@traceable(name="build_vectorstore")
def build_vectorstore(splits):
    emb = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(splits, emb)

@traceable(name="setup_pipeline")
def setup_pipeline(pdf_path: str):
    docs = load_pdf(pdf_path)
    splits = split_documents(docs)
    vs = build_vectorstore(splits)
    return vs

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a medical assistant helping a patient understand their lab report.
Answer ONLY based on the provided context.
If the answer is not in the context, say "I don't have that information in the report."
Keep your answer clear and simple."""),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
])

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

@st.cache_resource
def initialize_chain(path):
    vectorstore = setup_pipeline(path)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    parallel = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    chain = parallel | prompt | llm | StrOutputParser()
    return chain

st.set_page_config(page_title="Medical RAG Assistant", page_icon="🩺", layout="centered")

st.title("🩺 Medical Report Assistant")
st.caption("Upload your lab report PDF and ask questions")

uploaded_file = st.file_uploader("Upload your medical report (PDF)", type="pdf")

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    chain = initialize_chain(tmp_path)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    query = st.chat_input("Ask a question about your report")

    if query:
        st.chat_message("user").write(query)
        st.session_state.messages.append({"role": "user", "content": query})

        with st.spinner("Analyzing report..."):
            response = chain.invoke(query, config={"run_name": "pdf_rag_query"})

        st.chat_message("assistant").write(response)
        st.session_state.messages.append({"role": "assistant", "content": response})