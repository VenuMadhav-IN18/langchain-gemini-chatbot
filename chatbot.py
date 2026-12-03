from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)
from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Initialize conversation history
chat_history = [
    SystemMessage(
        content="You are a helpful AI assistant. Explain concepts in simple English."
    )
]

print("Welcome to Gemini AI Chatbot!")
print("Type 'exit' or 'quit' to stop.\n")

while True:

    # Get user input
    user_input = input("\nYou: ").strip()

    if len(chat_history) > 7:

        chat_history = [
            chat_history[0]
        ] + chat_history[-6:]
        print("Exceeded message limit. Old messages have been removed from history.")

    # Exit condition
    if user_input.lower() in ["exit", "quit"]:
        print("Bot: Goodbye!")
        break

    # Ignore empty input
    if not user_input:
        continue

    # Store user message
    chat_history.append(
        HumanMessage(content=user_input)
    )

    print("Bot: ", end="", flush=True)

    # Initialize complete response
    bot_response = ""

    # Generate streaming response
    try:

        for chunk in model.stream(chat_history):

            content = chunk.content

            if isinstance(content, str):
                text_content = content

            elif isinstance(content, list):
                text_content = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                )

            else:
                text_content = ""

            if text_content:
                print(text_content, end="", flush=True)
                bot_response += text_content

        chat_history.append(
            AIMessage(content=bot_response)
        )
        print("\n")
    except Exception as e:

        print("\nSorry, something went wrong:", e)

        # Remove the failed user message from history
        chat_history.pop()

    # Store complete AI response
    chat_history.append(
        AIMessage(content=bot_response)
    )