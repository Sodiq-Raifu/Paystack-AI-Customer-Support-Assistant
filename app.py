
import streamlit as st
from llm import ask_question


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Paystack AI Assistant",
    page_icon="💳",
    layout="centered"
)


# --------------------------------------------------
# 2. SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# --------------------------------------------------
# 3. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("💳 Paystack AI")

    st.markdown(
        "Your intelligent assistant for "
        "Paystack documentation."
    )

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.subheader("About")

    st.write(
        "This assistant uses Retrieval-Augmented Generation "
        "(RAG) to answer questions using Paystack documentation."
    )

    st.divider()

    st.caption(
        "Built with Python, Streamlit, FAISS and Gemini."
    )


# --------------------------------------------------
# 4. MAIN CHAT INTERFACE
# --------------------------------------------------

st.title("Paystack AI Assistant")

st.caption(
    "Ask questions about Paystack accounts, payments, "
    "transfers and other services."
)


# --------------------------------------------------
# 5. SUGGESTED QUESTIONS
# --------------------------------------------------

st.markdown("**Suggested questions**")

suggestions = [
    "How can I open a Paystack account?",
    "How can I receive payments?",
    "How do I make transfers?",
    "What are Dedicated Virtual Accounts?"
]


def select_question(question):
    st.session_state.pending_prompt = question


col1, col2 = st.columns(2)

for index, question in enumerate(suggestions):

    column = col1 if index % 2 == 0 else col2

    with column:
        st.button(
            question,
            key=f"suggestion_{index}",
            use_container_width=True,
            on_click=select_question,
            args=(question,)
        )


st.divider()


# --------------------------------------------------
# 6. DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# 7. PROCESS USER QUESTION
# --------------------------------------------------

prompt = st.chat_input("Ask me anything about Paystack...")

if st.session_state.pending_prompt is not None:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None


if prompt:

    # Save and display user's question

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)


    # Generate assistant response

    with st.chat_message("assistant"):

        with st.spinner("Searching Paystack documentation..."):

            try:
                answer = ask_question(prompt)

            except Exception as e:
                answer = f"An error occurred: {e}"

        st.markdown(answer)


    # Save assistant response

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
