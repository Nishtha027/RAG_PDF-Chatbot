import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import tempfile
import os

# TF-IDF (lightweight retrieval)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- LOAD API KEY ----------------
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# ---------------- STREAMLIT CONFIG ----------------
st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("📄 Chat With Your PDF")

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "texts" not in st.session_state:
    st.session_state.texts = None

if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None

if "tfidf_matrix" not in st.session_state:
    st.session_state.tfidf_matrix = None

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

# ---------------- PROCESS PDF ----------------
if uploaded_file and st.button("Process PDF"):

    with st.spinner("Processing PDF..."):

        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        # Load PDF
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(pages)

        # Convert to plain text
        texts = [doc.page_content for doc in chunks]

        # TF-IDF vectorization
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(texts)

        # Store in session
        st.session_state.texts = texts
        st.session_state.vectorizer = vectorizer
        st.session_state.tfidf_matrix = tfidf_matrix

    st.success(f"PDF processed! {len(texts)} chunks created.")

# ---------------- DISPLAY CHAT HISTORY ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- USER INPUT ----------------
question = st.chat_input("Ask something about your PDF...")

if question:

    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    # Check if PDF processed
    if st.session_state.texts is None:

        answer = "⚠️ Please upload and process a PDF first."

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    else:

        with st.spinner("Thinking..."):

            # TF-IDF retrieval
            query_vec = st.session_state.vectorizer.transform([question])
            similarities = cosine_similarity(
                query_vec,
                st.session_state.tfidf_matrix
            ).flatten()

            top_k_indices = similarities.argsort()[-3:][::-1]
            docs = [st.session_state.texts[i] for i in top_k_indices]

            context = "\n\n".join(docs)

            # Prompt
            prompt = PromptTemplate(
                input_variables=["context", "question"],
                template="""
                Answer the question based only on the context below.
                If the answer is not in the context, say "I don't know based on the provided PDF."

                Context:
                {context}

                Question:
                {question}

                Answer:
                """
            )

            # ✅ FINAL FIXED GEMINI MODEL
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=0
            )

            chain = prompt | llm

            response = chain.invoke({
                "context": context,
                "question": question
            })

            answer = response.content

        # Show assistant response
        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        # Show source chunks
        with st.expander("📚 Source Chunks"):
            for i, doc in enumerate(docs):
                st.markdown(f"**Chunk {i+1}:**")
                st.write(doc)
                st.markdown("---")