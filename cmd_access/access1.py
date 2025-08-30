import os

# Set Windows environment variables for GPU optimization
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
os.environ['OLLAMA_GPU'] = '1'

from langchain.agents import create_react_agent, Tool, AgentExecutor
from langchain.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
import subprocess

# --- Tool for running commands ---
def run_command(cmd: str) -> str:
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.stdout if result.stdout else result.stderr
    except Exception as e:
        return str(e)

# --- Define Tool ---
tools = [
    Tool(
        name="CommandExecutor",
        func=run_command,
        description="Executes shell commands on the system and returns output."
    )
]

# --- Setup Ollama model with Windows GPU optimizations ---
llm = OllamaLLM(
    model="gpt-oss:20b",
    temperature=0.1,  # Lower temperature for more deterministic outputs
    num_ctx=1024,     # Smaller context for speed
    num_gpu=1,        # Force GPU usage
    num_thread=8,     # Adjust based on your CPU cores
    repeat_penalty=1.1,
    top_p=0.9
)

# --- Define ReAct Agent with improved prompt template ---
prompt = PromptTemplate.from_template("""
You are a helpful assistant that converts natural language requests into shell commands.

TOOLS:
{tools}

TOOL NAMES: {tool_names}

INSTRUCTIONS:
- Always follow this exact format when responding
- Think step by step about what command to run
- Use the CommandExecutor tool to run shell commands
- Provide clear explanations

FORMAT:
Question: {input}
Thought: I need to convert this request into a shell command and execute it.
Action: CommandExecutor
Action Input: [the shell command to run]
Observation: [tool output will appear here]
Thought: I now have the result and can provide the final answer.
Final Answer: [explain what was done and show the result]

Question: {input}
{agent_scratchpad}""")

agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=3
)

# --- Run Loop in CLI ---
print("System Assistant CLI - Type 'exit' or 'quit' to stop")
print("=" * 50)

while True:
    query = input(">> ")
    if query.lower() in ["exit", "quit"]:
        break
    try:
        result = agent_executor.invoke({"input": query})
        print("🤖:", result["output"])
    except Exception as e:
        print(f"Error: {e}")
    print("-" * 30)