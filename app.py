import streamlit as st
import html
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()


# ----------------------------------
# CUSTOM CSS
# ----------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #212121;
    color: #ececec;
}

/* Main container */
.block-container {
    max-width: 950px;
    padding-top: 2rem;
    padding-bottom: 120px;
}

/* Header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #171717;
    border-right: 1px solid #333333;
}

/* Sidebar buttons */
section[data-testid="stSidebar"] button {
    border-radius: 10px;
}

/* Main heading */
.main-heading {
    font-size: 27px;
    font-weight: 600;
    color: #ececec;
    margin-bottom: 5px;
}

/* Subtitle */
.sub-heading {
    color: #a0a0a0;
    font-size: 14px;
    margin-bottom: 30px;
}

/* User message */
.user-wrapper {
    display: flex;
    justify-content: flex-end;
    width: 100%;
    margin: 18px 0;
}

.user-bubble {
    background-color: #303030;
    color: #ececec;
    padding: 12px 18px;
    border-radius: 20px;
    max-width: 75%;
    width: fit-content;
    overflow-wrap: anywhere;
    font-size: 15px;
    line-height: 1.7;
}

/* AI response */
.ai-wrapper {
    color: #ececec;
    font-size: 16px;
    line-height: 1.8;
    padding: 12px 0;
    margin: 15px 0;
    overflow-wrap: anywhere;
}

/* Chat input */
div[data-testid="stChatInput"] {
    background-color: #303030;
    border: 1px solid #505050;
    border-radius: 25px;
}

div[data-testid="stChatInput"] textarea {
    color: #ffffff;
}

/* Sidebar text */
section[data-testid="stSidebar"] {
    color: #ececec;
}

/* Buttons */
.stButton button {
    border-radius: 10px;
}

/* Welcome screen */
.welcome {
    text-align: center;
    margin-top: 130px;
}

.welcome h1 {
    font-size: 34px;
    font-weight: 600;
    color: #ececec;
}

.welcome p {
    color: #a0a0a0;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------------
# INITIALIZE GEMINI MODEL
# ----------------------------------

@st.cache_resource
def initialize_model():

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )


model = initialize_model()


# ----------------------------------
# SESSION STATE
# ----------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# ----------------------------------
# SIDEBAR
# ----------------------------------

with st.sidebar:

    st.title("🤖 AI Chatbot")

    st.caption("Powered by LangChain + Gemini")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.markdown("### About")

    st.write(
        "A conversational AI chatbot built using "
        "Python, LangChain and Google Gemini."
    )

    st.divider()

    st.markdown("### Technologies")

    st.write("🐍 Python")
    st.write("🦜 LangChain")
    st.write("💎 Google Gemini")
    st.write("🎈 Streamlit")

    st.divider()

    st.caption(
        f"Messages: {len(st.session_state.messages)}"
    )


# ----------------------------------
# MAIN HEADER
# ----------------------------------

st.markdown(
    '<div class="main-heading">AI Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-heading">'
    'Ask anything. Learn anything.'
    '</div>',
    unsafe_allow_html=True
)


# ----------------------------------
# DISPLAY MESSAGE FUNCTION
# ----------------------------------

def display_message(role, content):

    if role == "user":

        safe_content = html.escape(content)

        st.markdown(
            f"""
            <div class="user-wrapper">
                <div class="user-bubble">
                    {safe_content}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            '<div class="ai-wrapper">',
            unsafe_allow_html=True
        )

        st.markdown(content)

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


# ----------------------------------
# EXTRACT TEXT FROM STREAM CHUNKS
# ----------------------------------

def extract_text(chunk):

    content = chunk.content

    if isinstance(content, str):

        return content

    elif isinstance(content, list):

        text_content = ""

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":

                    text_content += block.get("text", "")

        return text_content

    return ""


# ----------------------------------
# STREAMING RESPONSE GENERATOR
# ----------------------------------

def generate_response(chat_history):

    for chunk in model.stream(chat_history):

        text_content = extract_text(chunk)

        if text_content:

            yield text_content


# ----------------------------------
# WELCOME SCREEN
# ----------------------------------

if not st.session_state.messages:

    st.markdown("""
    <div class="welcome">
        <h1>What can I help with?</h1>
        <p>Ask a question or start a conversation.</p>
    </div>
    """, unsafe_allow_html=True)


# ----------------------------------
# DISPLAY PREVIOUS MESSAGES
# ----------------------------------

for message in st.session_state.messages:

    display_message(
        message["role"],
        message["content"]
    )


# ----------------------------------
# CHAT INPUT
# ----------------------------------

user_input = st.chat_input("Message AI Chatbot...")


if user_input:

    # Store user message

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Display user message on right

    display_message("user", user_input)


    # ----------------------------------
    # PREPARE CONVERSATION HISTORY
    # ----------------------------------

    chat_history = [

        SystemMessage(
            content=(
                "You are a helpful AI assistant. "
                "Give clear, accurate and well-structured answers. "
                "Use simple English whenever possible."
            )
        )

    ]

    for message in st.session_state.messages:

        if message["role"] == "user":

            chat_history.append(
                HumanMessage(content=message["content"])
            )

        else:

            chat_history.append(
                AIMessage(content=message["content"])
            )


    # ----------------------------------
    # GENERATE STREAMING RESPONSE
    # ----------------------------------

    try:

        # Create AI response area

        st.markdown(
            '<div class="ai-wrapper">',
            unsafe_allow_html=True
        )

        response_placeholder = st.empty()

        bot_response = ""

        # Show streaming response

        for text_chunk in generate_response(chat_history):

            bot_response += text_chunk

            response_placeholder.markdown(
                bot_response + "▌"
            )

        # Display final response

        response_placeholder.markdown(bot_response)

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


        # Store complete AI response

        st.session_state.messages.append({
            "role": "assistant",
            "content": bot_response
        })


    except Exception as e:

        st.error(f"Something went wrong: {e}")

        # Remove failed user message

        st.session_state.messages.pop()

