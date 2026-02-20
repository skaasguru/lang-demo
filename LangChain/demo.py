"""
LangChain v1.2 Demo: Prompt Templates, Memory, Function Calling, Orchestration, and more.

This script demonstrates core LangChain concepts using Kimi K2.5 on AWS Bedrock:
- Demo 1: Simple chain (prompt template + LLM)
- Demo 2: Chain with in-prompt memory (history buffer)
- Demo 3: Agent with tools (create_agent), including Pydantic-validated tool args
- Demo 4: Agent with DuckDuckGo search tool (langchain_community)
- Demo 5: Short-term memory via checkpointer (thread-level persistence)
- Demo 6: Structured output (response_format with Pydantic model)

Prerequisites:
- AWS credentials configured (env vars or AWS_PROFILE)
- Bedrock access in us-east-1 or us-west-2 with Kimi K2.5 enabled
- pip install -r requirements.txt (includes langchain-community, duckduckgo-search)
"""

import os
from pydantic import BaseModel, Field
from langchain_aws import ChatBedrockConverse
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

# Optional: DuckDuckGo for Demo 4 (requires duckduckgo-search, langchain-community)
try:
    from langchain_community.tools import DuckDuckGoSearchRun
    HAS_DUCKDUCKGO = True
except ImportError:
    HAS_DUCKDUCKGO = False


# ---------------------------------------------------------------------------
# 1. LLM: Kimi K2.5 via AWS Bedrock Converse API
# ---------------------------------------------------------------------------
# ChatBedrockConverse uses the unified Bedrock Converse API (tool calling,
# streaming, etc.). Model ID format is provider.model-name.
KIMI_MODEL_ID = "moonshotai.kimi-k2.5"
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")


def get_llm():
    """Create the Bedrock chat model. Uses default AWS credentials (e.g. AWS_PROFILE)."""
    return ChatBedrockConverse(
        model=KIMI_MODEL_ID,
        region_name=AWS_REGION,
        temperature=0.3,
        max_tokens=1024,
    )


# ---------------------------------------------------------------------------
# 2. Prompt templates
# ---------------------------------------------------------------------------
# Templates let you parameterize system and user prompts (variables in {braces}).

SIMPLE_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Be concise."),
    ("human", "{input}"),
])

# Template that includes a placeholder for conversation history (for memory)
TEMPLATE_WITH_HISTORY = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly assistant. Use the conversation history if provided."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])


# ---------------------------------------------------------------------------
# 3. Tools (for function calling)
# ---------------------------------------------------------------------------
# Tools are Python functions exposed to the LLM. With create_agent, the model
# decides when to call them; the graph runs a ReAct loop (reason → act → observe).
# One tool uses Pydantic args_schema for validated, typed arguments.

@tool
def get_current_weather(location: str, unit: str = "celsius") -> str:
    """Get the current weather in a given location. Use this when the user asks about weather."""
    # In a real app you would call a weather API; here we simulate.
    return f"Weather in {location}: 22°{unit[0].upper()}, partly cloudy."


# Pydantic model for tool argument validation (Demo 3 + structured tool args)
class AddNumbersInput(BaseModel):
    """Input schema for adding two numbers."""
    a: float = Field(description="First number to add")
    b: float = Field(description="Second number to add")


@tool(args_schema=AddNumbersInput)
def add_numbers(a: float, b: float) -> str:
    """Add two numbers. Use when the user wants to add two numbers."""
    return str(a + b)


# List of tools passed to create_agent (Demo 3)
TOOLS = [get_current_weather, add_numbers]


# ---------------------------------------------------------------------------
# 3b. Structured output schema (Demo 6)
# ---------------------------------------------------------------------------
# Pydantic model for response_format: agent returns validated structured data
# in result["structured_response"]. See https://docs.langchain.com/oss/python/langchain/structured-output


class ContactInfo(BaseModel):
    """Contact information extracted from text."""
    name: str = Field(description="Full name of the person")
    email: str = Field(description="Email address")
    phone: str = Field(description="Phone number")


# ---------------------------------------------------------------------------
# 4. Memory: in-memory conversation buffer (for chain demo)
# ---------------------------------------------------------------------------
# We keep a list of (HumanMessage, AIMessage) pairs and inject them into
# the prompt as "history" so the model has context across turns.
# Note: create_agent maintains message state automatically when you pass
# previous messages in invoke(); no separate buffer needed for the agent.

class SimpleBufferMemory:
    """Minimal conversation buffer for the chain-with-memory demo."""

    def __init__(self, k: int = 6):
        self.k = k  # Keep last k message pairs
        self.messages = []

    def add(self, human: str, ai: str):
        self.messages.append(HumanMessage(content=human))
        self.messages.append(AIMessage(content=ai))
        if len(self.messages) > self.k * 2:
            self.messages = self.messages[-self.k * 2 :]

    def get_messages(self):
        return self.messages

    def clear(self):
        self.messages = []


# ---------------------------------------------------------------------------
# 5. Orchestration: LCEL chains + create_agent (v1.2)
# ---------------------------------------------------------------------------

def run_simple_chain():
    """Run a simple LCEL chain: prompt -> LLM -> output (no tools, no memory)."""
    print("\n" + "=" * 60)
    print("DEMO 1: Simple chain (prompt template + LLM)")
    print("=" * 60)

    llm = get_llm()
    chain = SIMPLE_TEMPLATE | llm

    response = chain.invoke({"input": "What is 2+2? Answer in one sentence."})
    print("User: What is 2+2? Answer in one sentence.")
    print("Assistant:", response.content)


def run_chain_with_memory():
    """Run a chain with conversation history (memory) for multi-turn dialogue."""
    print("\n" + "=" * 60)
    print("DEMO 2: Chain with memory (multi-turn)")
    print("=" * 60)

    llm = get_llm()
    memory = SimpleBufferMemory(k=3)
    chain = TEMPLATE_WITH_HISTORY | llm

    def chat(user_input: str):
        messages = memory.get_messages()
        response = chain.invoke({"input": user_input, "history": messages})
        memory.add(user_input, response.content)
        return response.content

    print("User: My name is Alice.")
    print("Assistant:", chat("My name is Alice."))
    print("\nUser: What is my name?")
    print("Assistant:", chat("What is my name?"))


def run_agent_with_tools():
    """
    Run the v1.2 graph-based agent with tool calling (create_agent).
    The agent uses a ReAct loop: call model -> if tool_calls, run tools -> repeat until done.
    Invocation uses state {"messages": [...]}; response is the full state with messages.
    """
    print("\n" + "=" * 60)
    print("DEMO 3: Agent with function calling (create_agent, v1.2)")
    print("=" * 60)

    model = get_llm()
    agent = create_agent(
        model,
        tools=TOOLS,
        system_prompt="You are a helpful assistant with access to tools. Use them when needed. Be brief.",
    )

    query = "What is the weather in Paris? Use Celsius."
    print("User:", query)
    # Invoke with messages; state follows the Graph API (messages list).
    result = agent.invoke({"messages": [HumanMessage(content=query)]})
    # Final response is the last message in state (AIMessage without tool_calls).
    messages = result["messages"]
    last = messages[-1]
    if hasattr(last, "content") and last.content:
        print("Assistant:", last.content)
    else:
        print("Assistant:", last)


def run_agent_duckduckgo_search():
    """
    Demo 4: Agent with DuckDuckGo search tool (langchain_community).
    Reference: https://docs.langchain.com/oss/python/integrations/tools/ddg
    Requires: pip install ddgs langchain-community
    """
    print("\n" + "=" * 60)
    print("DEMO 4: Agent with DuckDuckGo search tool")
    print("=" * 60)

    if not HAS_DUCKDUCKGO:
        print("Skipped: install langchain-community to run this demo.")
        return

    try:
        search_tool = DuckDuckGoSearchRun()
    except ImportError as e:
        print(f"Skipped: DuckDuckGo dependency missing. Install with: pip install ddgs langchain-community")
        print(f"  ({e})")
        return
    model = get_llm()
    agent = create_agent(
        model,
        tools=[search_tool],
        system_prompt="You are a helpful assistant. Use the search tool to find current information. Summarize briefly.",
    )

    query = "What is the capital of France? Search and answer in one sentence."
    print("User:", query)
    result = agent.invoke({"messages": [HumanMessage(content=query)]})
    last = result["messages"][-1]
    if hasattr(last, "content") and last.content:
        print("Assistant:", last.content[:500] + ("..." if len(last.content) > 500 else ""))
    else:
        print("Assistant:", last)


def run_agent_short_term_memory():
    """
    Demo 5: Short-term memory with checkpointer (thread-level persistence).
    State is persisted per thread_id so the agent remembers across invokes.
    Reference: https://docs.langchain.com/oss/python/langchain/short-term-memory
    """
    print("\n" + "=" * 60)
    print("DEMO 5: Short-term memory (checkpointer + thread_id)")
    print("=" * 60)

    checkpointer = MemorySaver()
    model = get_llm()
    agent = create_agent(
        model,
        tools=[],
        system_prompt="You are a friendly assistant. Remember what the user tells you.",
        checkpointer=checkpointer,
    )

    config = {"configurable": {"thread_id": "demo5-thread-1"}}

    print("User: Hi! My name is Bob.")
    agent.invoke(
        {"messages": [HumanMessage(content="Hi! My name is Bob.")]},
        config=config,
    )
    print("Assistant: (greeting stored in thread state)")

    print("\nUser: What is my name?")
    result = agent.invoke(
        {"messages": [HumanMessage(content="What is my name?")]},
        config=config,
    )
    last = result["messages"][-1]
    if hasattr(last, "content") and last.content:
        print("Assistant:", last.content)
    else:
        print("Assistant:", last)


def run_agent_structured_output():
    """
    Demo 6: Structured output via response_format (Pydantic model).
    The agent returns validated data in result["structured_response"].
    Uses Amazon Nova Lite (supports tool_choice); other demos use Kimi K2.5.
    Reference: https://docs.langchain.com/oss/python/langchain/structured-output
    """
    print("\n" + "=" * 60)
    print("DEMO 6: Structured output (response_format)")
    print("=" * 60)

    # Nova Lite supports tool_choice required for response_format (Kimi K2.5 does not)
    model = ChatBedrockConverse(
        model="us.amazon.nova-lite-v1:0",
        region_name=AWS_REGION,
        temperature=0.2,
        max_tokens=1024,
    )
    agent = create_agent(
        model,
        tools=[],
        system_prompt="Extract contact information from the user's message. Return only the requested structure.",
        response_format=ContactInfo,
    )

    query = "Extract contact info from: Jane Doe, jane@example.com, (555) 987-6543"
    print("User:", query)
    try:
        result = agent.invoke({"messages": [HumanMessage(content=query)]})
    except ValueError as e:
        if "tool_choice" in str(e).lower():
            print("Note: This Bedrock model does not support tool_choice (required for response_format).")
            print("Structured output works with models that support it (e.g. Claude, GPT).")
            print("Schema used for structured output:", ContactInfo.model_json_schema())
            return
        raise

    structured = result.get("structured_response")
    if structured is not None:
        print("Structured response:", structured)
    else:
        # Fallback: show last message if provider didn't support native structured output
        last = result["messages"][-1]
        print("Assistant:", getattr(last, "content", last))


def main():
    print("LangChain v1.2 Demo with Kimi K2.5 (AWS Bedrock)")
    run_simple_chain()
    run_chain_with_memory()
    run_agent_with_tools()
    run_agent_duckduckgo_search()
    run_agent_short_term_memory()
    run_agent_structured_output()
    print("\nDone.")


if __name__ == "__main__":
    main()
