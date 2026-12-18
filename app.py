import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# ====================== LOAD ENVIRONMENT ======================
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ====================== PAGE CONFIG ======================
st.set_page_config(
    page_title="Enterprise RAG Document Intelligence Platform",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Enterprise RAG Document Intelligence Platform")
st.markdown("Upload PDFs → Ask questions → Get answers with citations")
st.markdown("---")

# ====================== SIDEBAR ======================
with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown("### Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )
    
    chunk_size = st.slider("Chunk Size", 300, 1500, 800, 50)
    chunk_overlap = st.slider("Chunk Overlap", 50, 300, 150, 10)
    top_k = st.slider("Top K Chunks", 2, 10, 4)

    st.markdown("---")
    st.markdown("**Inspired by:** Microsoft Copilot, Google NotebookLM, Glean")
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# ====================== SESSION STATE ======================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# ====================== HELPER FUNCTIONS ======================
def process_documents(uploaded_files, chunk_size, chunk_overlap):
    """Load PDFs, split into chunks, create vector store"""
    documents = []
    
    for uploaded_file in uploaded_files:
        temp_path = f"./temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        loader = PyPDFLoader(temp_path)
        docs = loader.load()
        
        for doc in docs:
            doc.metadata["source"] = uploaded_file.name
        
        documents.extend(docs)
        os.remove(temp_path)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    return vectorstore, len(chunks)

def get_rag_chain(vectorstore, top_k):
    """Create a conversational RAG chain with history awareness"""
    
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.1,
        api_key=OPENAI_API_KEY
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given a chat history and the latest user question which might reference context in the chat history, "
                   "formulate a standalone question which can be understood without the chat history. "
                   "Do NOT answer the question, just reformulate it if needed and otherwise return it as is."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are a helpful document assistant. Use the following pieces of retrieved context to answer the question. "
         "If you don't know the answer based on the context, just say that you don't know. "
         "Always cite the source document name at the end of your answer.\n\n"
         "Context:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    
    return rag_chain

# ====================== MAIN LOGIC ======================
if uploaded_files:
    with st.spinner("Processing documents... Please wait"):
        try:
            vectorstore, num_chunks = process_documents(uploaded_files, chunk_size, chunk_overlap)
            st.session_state.vectorstore = vectorstore
            st.success(f"✅ Successfully processed {len(uploaded_files)} file(s) into {num_chunks} chunks.")
        except Exception as e:
            st.error(f"Error while processing documents: {e}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    if st.session_state.vectorstore is None:
        with st.chat_message("assistant"):
            st.warning("Please upload at least one PDF document first.")
        st.session_state.messages.append({"role": "assistant", "content": "Please upload at least one PDF document first."})
    else:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    rag_chain = get_rag_chain(st.session_state.vectorstore, top_k)
                    
                    chat_history = []
                    for msg in st.session_state.messages[:-1]:
                        if msg["role"] == "user":
                            chat_history.append(HumanMessage(content=msg["content"]))
                        else:
                            chat_history.append(AIMessage(content=msg["content"]))
                    
                    response = rag_chain.invoke({
                        "input": prompt,
                        "chat_history": chat_history
                    })
                    
                    answer = response["answer"]
                    
                    sources = set()
                    if "context" in response:
                        for doc in response["context"]:
                            source = doc.metadata.get("source", "Unknown")
                            sources.add(source)
                    
                    if sources:
                        answer += "\n\n**Sources:** " + ", ".join(sources)
                    
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

st.markdown("---")
st.caption("Enterprise RAG Document Intelligence Platform | Inspired by Microsoft Copilot & Google NotebookLM")
