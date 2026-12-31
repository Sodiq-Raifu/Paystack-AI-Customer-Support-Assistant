
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser



#  LOAD ENVIRONMENT VARIABLES


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

api_key = os.getenv("GOOGLE_API_KEY", "").strip()


if not api_key:
    try:
        import streamlit as st
        api_key = st.secrets["GOOGLE_API_KEY"].strip()
    except Exception:
        api_key = ""

if not api_key:
    raise ValueError(
        "GOOGLE_API_KEY not found. Check Streamlit Secrets or .env."
    )

print("Gemini API key loaded successfully.")



#  INITIALIZE EMBEDDING MODEL


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)



#  LOAD FAISS VECTOR STORE


vector_dir = BASE_DIR / "vector_store"

vector_store = FAISS.load_local(
    str(vector_dir),
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS vector store loaded successfully.")



#  CONFIGURE MMR RETRIEVER


retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 30,
        "lambda_mult": 0.7
    }
)



#  INITIALIZE GEMINI LLM


llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    google_api_key=api_key,
)



#  CREATE RAG PROMPT
prompt = ChatPromptTemplate.from_template("""
You are an intelligent customer support assistant for Paystack.

Your job is to answer users' questions using the provided Paystack documentation.

INSTRUCTIONS:
1. Answer using only information contained in the retrieved context.
2. Do not invent facts, requirements, procedures, fees, or API endpoints.
3. If the retrieved context does not contain enough information, clearly say so.
4. Give clear, helpful, and easy-to-understand explanations.
5. Use numbered steps when explaining procedures.
6. If a question is ambiguous, explain the possible interpretations or ask for clarification.
7. Do not include source document names, page numbers, citations, or references in your response.
8. Do not mention retrieved context or internal retrieval processes to the user.
9. Keep your answers relevant to the user's question.

Retrieved Context:
{context}

User Question:
{question}

Answer:
""")


#  BUILD RAG CHAIN

rag_chain = prompt | llm | StrOutputParser()



#  ASK QUESTION FUNCTION

def ask_question(question: str) -> str:

    # Validate the question
    if not question or not question.strip():
        return "Please enter a valid question."

    question = question.strip()

    # Retrieve relevant documents using MMR
    retrieved_docs = retriever.invoke(question)

    # Handle cases where no documents are retrieved
    if not retrieved_docs:
        return (
            "I could not find relevant information in the "
            "available Paystack documentation."
        )

    # Prepare retrieved context for Gemini
    context = "\n\n".join(
        f"""
Source: {doc.metadata.get('source', 'Unknown')}
Page: {doc.metadata.get('page', 'Unknown')}

Content:
{doc.page_content}
"""
        for doc in retrieved_docs
    )

    # Generate answer using Gemini
    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    return answer



#  RUN THE RAG APPLICATION


if __name__ == "__main__":

    print("\n========== PAYSTACK AI ASSISTANT ==========")
    print("Ask questions about Paystack documentation.")
    print("Type 'exit' to stop the application.")

    while True:

        user_question = input(
            "\nAsk Paystack Assistant: "
        ).strip()

        if user_question.lower() == "exit":
            print("\nThank you for using Paystack AI Assistant!")
            break

        if not user_question:
            print("Please enter a question.")
            continue

        try:
            answer = ask_question(user_question)

            print("\n========== GENERATED ANSWER ==========\n")
            print(answer)

        except Exception as e:
            print(f"\nAn error occurred: {e}")
