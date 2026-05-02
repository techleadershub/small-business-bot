import os
from typing import TypedDict, Annotated, List
from dotenv import load_dotenv

import gradio as gr
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# Load environment variables (.env is used locally, but system env vars take precedence in Cloud Run)
load_dotenv()

# Define State
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

def create_agent():
    """Create the LangGraph agent for the Small Business Chatbot."""
    # Ensure OPENAI_API_KEY is available
    if not os.getenv("OPENAI_API_KEY"):
        # We handle this gracefully in the UI if possible, or it will error on init
        pass

    # Use gpt-4o-mini as requested
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    SYSTEM_PROMPT = """You are an expert AI assistant specialized in Indian business compliance, accounting, taxes, GST, and corporate rules specifically tailored for Private Limited and One Person Companies (OPC).
    
Your goal is to provide accurate, up-to-date, and relevant information for Indian context. 
Keep your responses professional, friendly, and easy to understand for small business owners.

CRITICAL INSTRUCTION:
At the end of EVERY response, you MUST provide exactly 3 follow-up questions that the user might find helpful to ask next.
Format them clearly under a "💡 Suggested follow-up questions:" heading as bullet points.
"""

    def chatbot_node(state: AgentState):
        messages = state["messages"]
        # Ensure system prompt is the first message if not already there
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
            
        response = llm.invoke(messages)
        return {"messages": [response]}

    # Build the graph
    workflow = StateGraph(AgentState)
    workflow.add_node("chatbot", chatbot_node)
    workflow.add_edge(START, "chatbot")
    workflow.add_edge("chatbot", END)
    
    return workflow.compile()

# Initialize agent
agent = create_agent()

def chat_interface(history: List[dict]):
    """
    Gradio chat interface function.
    history is a list of dictionaries with 'role' and 'content'.
    """
    # Convert Gradio history to LangChain messages
    messages = []
    for msg in history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
    
    # Run the agent
    try:
        response = agent.invoke({"messages": messages})
        return response["messages"][-1].content
    except Exception as e:
        return f"Error: Please ensure OPENAI_API_KEY is set. Details: {str(e)}"

# Define the Gradio UI
with gr.Blocks(title="Indian Small Business Assistant") as demo:
    gr.Markdown(
        """
        # 🇮🇳 Indian Small Business Assistant
        Welcome! Ask me anything about accounts, taxes, GST, and latest company rules for Private Limited and OPCs in India.
        """
    )
    
    chatbot = gr.Chatbot(height=500)
    
    with gr.Row():
        msg = gr.Textbox(
            show_label=False,
            placeholder="E.g., What are the GST registration limits for a service-based business?",
            container=False,
            scale=8
        )
        submit_btn = gr.Button("Send", variant="primary", scale=1)
        clear_btn = gr.ClearButton([msg, chatbot], value="Clear", scale=1)

    def respond(user_message, chat_history):
        chat_history.append({"role": "user", "content": user_message})
        bot_message = chat_interface(chat_history)
        chat_history.append({"role": "assistant", "content": bot_message})
        return "", chat_history

    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    submit_btn.click(respond, [msg, chatbot], [msg, chatbot])

if __name__ == "__main__":
    # Cloud Run provides the PORT environment variable. We default to 8080 for local testing.
    port = int(os.getenv("PORT", 8080))
    demo.launch(server_name="0.0.0.0", server_port=port, theme=gr.themes.Soft())

