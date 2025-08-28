import subprocess
from langchain_ollama import OllamaLLM
from langgraph.graph import StateGraph, END

# Define the state
class State(dict):
    user_input: str
    command: str | None
    confirmation: str | None
    result: str | None

# Initialize Ollama LLM
llm = OllamaLLM(model="llama3")

# Step 1: Get user input
def get_user_input(state: State):
    query = input("💬 You: ")
    return {"user_input": query}

# Step 2: Convert intention → command
def generate_command(state: State):
    query = state["user_input"]
    prompt = f"""
    You are a helpful CLI assistant.
    Convert this user request into a safe CLI command.
    User: {query}
    Answer with ONLY the command.
    """
    command = llm.invoke(prompt)
    print(f"🤖 Suggested command: {command.strip()}")
    return {"command": command.strip()}

# Step 3: Ask for confirmation
def ask_confirmation(state: State):
    choice = input("⚡ Do you want to execute this command? (yes/no): ")
    return {"confirmation": choice.lower()}

# Step 4: Execute command if confirmed
def execute_command(state: State):
    if state["confirmation"] == "yes":
        try:
            output = subprocess.getoutput(state["command"])
            print(f"✅ Command executed. Output:\n{output}")
            return {"result": output}
        except Exception as e:
            print(f"❌ Error: {e}")
            return {"result": str(e)}
    else:
        print("❌ Command execution canceled. Starting new chat...\n")
        return {"result": "canceled"}

# Build LangGraph flow
builder = StateGraph(State)
builder.add_node("input", get_user_input)
builder.add_node("generate", generate_command)
builder.add_node("confirm", ask_confirmation)
builder.add_node("execute", execute_command)

builder.set_entry_point("input")
builder.add_edge("input", "generate")
builder.add_edge("generate", "confirm")
builder.add_edge("confirm", "execute")
builder.add_edge("execute", END)

graph = builder.compile()

# Run loop
while True:
    graph.invoke({})
