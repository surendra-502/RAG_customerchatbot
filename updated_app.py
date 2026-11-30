
import streamlit as st
import warnings

warnings.filterwarnings("ignore")

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# -------------------------------------------------------
# 1. Streamlit UI
# -------------------------------------------------------

st.set_page_config(
    page_title="Customer Support Chatbot",
    page_icon="💬"
)

st.title("💬 Customer Support Chatbot")

st.write(
    "Ask questions about your order, account, refunds, shipping, and more."
)


# -------------------------------------------------------
# 2. Groq API Key
# -------------------------------------------------------

groq_api_key = st.secrets["GROQ_API_KEY"]


# -------------------------------------------------------
# 3. Load PDF
# -------------------------------------------------------

loader = PyPDFLoader("customer_support.pdf")

docs = loader.load()


# -------------------------------------------------------
# 4. Split Documents into Chunks
# -------------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)


# -------------------------------------------------------
# 5. Create Embeddings
# -------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# -------------------------------------------------------
# 6. Create FAISS Vector Database
# -------------------------------------------------------

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)


# -------------------------------------------------------
# 7. Load Groq LLM
# -------------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=500,
    groq_api_key=groq_api_key
)


# -------------------------------------------------------
# 8. User Question
# -------------------------------------------------------

with st.form("question_form"):

    query = st.text_input(
        "Ask your question",
        max_chars=1000
    )

    submit_button = st.form_submit_button("Get Answer")


# -------------------------------------------------------
# 9. Generate Answer
# -------------------------------------------------------

if submit_button:

    if query.strip():

        # Retrieve similar chunks
        result_docs = vectorstore.similarity_search(
            query,
            k=3
        )

        # Combine retrieved chunks
        context = "\n\n".join(
            [doc.page_content for doc in result_docs]
        )

        # Create prompt
        prompt = f"""
You are a helpful customer support assistant.

Answer the user's question ONLY using the context below.

Do not use your outside knowledge.

If the answer is not available in the context, reply exactly:

I could not find that in our support documentation.
Please contact our support team for further help.

Context:
{context}

Question:
{query}

Answer:
"""

        # Generate response
        response = llm.invoke(prompt)

        # Display answer
        st.subheader("Answer")

        st.write(response.content)

    else:

        st.warning("Please enter a question.")


# -------------------------------------------------------
# 10. Footer
# -------------------------------------------------------

st.divider()

st.caption(
    "Powered by Streamlit, LangChain, HuggingFace, FAISS and Groq."
)
