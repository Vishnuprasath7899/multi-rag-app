import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

# Load variables from the local .env file into the environment
load_dotenv()

# -------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & API KEY CHECK
# -------------------------------------------------------------------------
st.set_page_config(page_title="Multi-PDF RAG Assistant", page_icon="📚")
st.title("📚 Multi-PDF RAG Assistant with Sources")

# Requirement check: Read OpenAI API key from environment variable (loaded from .env)
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY not found! Please add it to your .env file before running Streamlit.")
    st.stop()

# -------------------------------------------------------------------------
# 2. MULTIPLE PDF UPLOADER
# -------------------------------------------------------------------------
# accept_multiple_files=True allows selecting a whole folder/batch of PDFs at once
uploaded_files = st.file_uploader(
    "Upload multiple PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

# -------------------------------------------------------------------------
# 3. INGESTION, CHUNKING & VECTOR INDEXING (WITH SESSION STATE)
# -------------------------------------------------------------------------
if uploaded_files:
    # Track the current list of uploaded file names so we only re-index if files change
    current_file_names = [f.name for f in uploaded_files]
    st.write(f"**Uploaded:** {', '.join(current_file_names)}")

    # Build the FAISS vector store only if it doesn't exist yet OR if user uploaded new files
    if "store" not in st.session_state or st.session_state.get("indexed_files") != current_file_names:
        with st.spinner("Reading PDFs, chunking text, and building FAISS vector index..."):
            all_chunks = []

            # Initialize text splitter:
            # chunk_size=1000 characters keeps complete ideas together without cramming 5 pages into 1 chunk.
            # chunk_overlap=150 preserves context across chunk boundaries.
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150
            )

            for uploaded_file in uploaded_files:
                # PyPDFLoader requires a physical file path on disk, so we write
                # Streamlit's in-memory upload to a temporary file first.
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name

                try:
                    # Load the PDF page by page (automatically attaches 'page' metadata)
                    loader = PyPDFLoader(tmp_path)
                    pages = loader.load()

                    # Replace the ugly temp path with the actual PDF filename
                    # and convert 0-indexed page numbers to human-readable 1-indexed pages.
                    for page_doc in pages:
                        page_doc.metadata["source"] = uploaded_file.name
                        page_doc.metadata["page"] = page_doc.metadata.get("page", 0) + 1

                    # Split pages into smaller chunks (metadata automatically carries over!)
                    file_chunks = text_splitter.split_documents(pages)
                    all_chunks.extend(file_chunks)

                finally:
                    # Clean up the temporary file from disk
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

            # Convert all chunks into OpenAI embeddings and store in a single FAISS database
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            st.session_state.store = FAISS.from_documents(all_chunks, embeddings)
            st.session_state.indexed_files = current_file_names
            st.session_state.chunk_count = len(all_chunks)

    # Requirement check: Report how many chunks were indexed
    st.success(f"Indexed {st.session_state.chunk_count} chunks.")

    # -------------------------------------------------------------------------
    # 4. QUESTION & ANSWER WITH SOURCE CITATIONS
    # -------------------------------------------------------------------------
    question = st.text_input("Ask a question across your uploaded PDFs:")

    if question:
        with st.spinner("Searching documents and generating answer..."):
            # Retrieve top 4 most relevant chunks across ALL uploaded PDFs
            retriever = st.session_state.store.as_retriever(search_kwargs={"k": 4})
            retrieved_docs = retriever.invoke(question)

            # Combine retrieved chunks along with their file & page labels into context
            context_blocks = []
            for doc in retrieved_docs:
                source_name = doc.metadata.get("source", "Unknown")
                page_num = doc.metadata.get("page", "?")
                context_blocks.append(f"[File: {source_name}, Page: {page_num}]\n{doc.page_content}")
            
            context_text = "\n\n---\n\n".join(context_blocks)

            # Prompt engineered to ground answers strictly in context AND flag contradictions
            prompt = ChatPromptTemplate.from_messages([
                ("system", 
                 "You are a precise document assistant. Answer the user's question using ONLY the provided context.\n"
                 "Rules:\n"
                 "1. If the answer is not in the context, say 'I cannot find this information in the uploaded documents.'\n"
                 "2. If two documents give conflicting or disagreeing information, explicitly state that the documents disagree, "
                 "explain both versions clearly, and mention which file says what.\n"
                 "3. Keep your answer concise, factual, and direct."),
                ("human", "Context:\n{context}\n\nQuestion: {question}")
            ])

            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            chain = prompt | llm
            response = chain.invoke({"context": context_text, "question": question})

            # Display Q&A and clean deduplicated Sources matching the assignment's final output
            st.markdown(f"**Q:** {question}")
            st.markdown(f"**A:** {response.content}")

            # Extract unique (filename, page) pairs in order of appearance
            unique_sources = []
            for doc in retrieved_docs:
                label = f"{doc.metadata['source']} - page {doc.metadata['page']}"
                if label not in unique_sources:
                    unique_sources.append(label)

            st.caption(f"**Sources:** {' | '.join(unique_sources)}")
else:
    st.info("Please upload two or more PDF files above to begin.")