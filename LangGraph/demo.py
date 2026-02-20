"""
LangGraph Demo: Stateful graph with nodes, conditional edges, and tools

This script demonstrates LangGraph concepts using Kimi K2.5 on AWS Bedrock:
- StateGraph: define state (e.g. messages) and nodes that read/write it
- Nodes: agent (LLM + tool-calling) and tools (execute tool calls)
- Conditional edges: route to "tools" node if LLM requested tool calls, else END
- Orchestration: the graph runs in a loop (agent -> tools -> agent) until the LLM responds without tools

Prerequisites:
- AWS credentials configured
- Bedrock access with Kimi K2.5 (e.g. us-east-1 or us-west-2)
- pip install langgraph langchain-aws langchain-core boto3
"""

import os
from typing import Annotated, TypedDict, Literal, Sequence
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool


# ---------------------------------------------------------------------------
# 1. LLM and model config
# ---------------------------------------------------------------------------
KIMI_MODEL_ID = "moonshotai.kimi-k2.5"
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")


def get_llm():
    return ChatBedrockConverse(
        model=KIMI_MODEL_ID,
        region_name=AWS_REGION,
        temperature=0.2,
        max_tokens=1024,
    )


# ---------------------------------------------------------------------------
# 2. State: what flows through the graph
# ---------------------------------------------------------------------------
# We use a TypedDict with a single key "messages". The reducer add_messages
# appends new messages instead of replacing, so the full conversation is kept.

class AgentState(TypedDict):
    """State for the agent graph. Only messages; ToolNode and agent append to it."""
    messages: Annotated[Sequence[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# 3. Tools (same idea as LangChain demo)
# ---------------------------------------------------------------------------
@tool
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get current weather for a city. Use when the user asks about weather."""
    return f"Weather in {city}: 18°{unit[0].upper()}, sunny."


@tool
def multiply(a: float, b: float) -> str:
    """Multiply two numbers. Use when the user asks to multiply."""
    return str(a * b)


TOOLS = [get_weather, multiply]


# ---------------------------------------------------------------------------
# 4. Agent node: call LLM with tools; returns updated state (new AIMessage)
# ---------------------------------------------------------------------------
def agent_node(state: AgentState) -> dict:
    """
    Node that invokes the LLM with the current messages and bound tools.
    The LLM may return content only, or content + tool_calls.
    We return the new AIMessage so the state gets updated via add_messages.
    """
    llm = get_llm().bind_tools(TOOLS)
    messages = list(state["messages"])
    # Optional: inject a system message for behavior
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content="You are a helpful assistant. Use tools when needed. Be concise.")] + messages
    response = llm.invoke(messages)
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# 5. Conditional routing: if last message has tool_calls -> tools, else -> END
# ---------------------------------------------------------------------------
def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Route to 'tools' node if the last message has tool calls, otherwise end the graph."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "end"


# ---------------------------------------------------------------------------
# 6. Build the graph: nodes + edges + compile
# ---------------------------------------------------------------------------
def build_graph():
    # ToolNode is a prebuilt node that executes tool_calls from the last AIMessage
    # and returns ToolMessages (which we add to state via add_messages).
    tool_node = ToolNode(TOOLS)

    graph = StateGraph(AgentState)

    # Add two nodes: agent (LLM) and tools (tool execution)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    # Start: first node is the agent
    graph.add_edge(START, "agent")

    # After agent: conditional edge based on whether the model requested tool calls
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})

    # After tools: always go back to the agent so it can process tool results
    graph.add_edge("tools", "agent")

    return graph.compile()


# ---------------------------------------------------------------------------
# 7. Run the demo
# ---------------------------------------------------------------------------
def main():
    print("LangGraph Demo with Kimi K2.5 (AWS Bedrock)")
    print("=" * 60)

    app = build_graph()

    # Example 1: question that may trigger a tool (weather)
    print("\n--- Example 1: Query that uses a tool (weather) ---")
    result = app.invoke({
        "messages": [HumanMessage(content="What's the weather in Berlin? Use Celsius.")]
    })
    for msg in result["messages"]:
        if hasattr(msg, "content") and msg.content:
            print(f"{type(msg).__name__}: {msg.content[:200]}{'...' if len(str(msg.content)) > 200 else ''}")
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            print(f"  (had {len(msg.tool_calls)} tool call(s))")

    # Example 2: simple question (no tool)
    print("\n--- Example 2: Simple query (no tool) ---")
    result2 = app.invoke({
        "messages": [HumanMessage(content="What is 3 times 7? Use your tool to multiply.")]
    })
    last = result2["messages"][-1]
    if hasattr(last, "content"):
        print("Assistant:", last.content)

    print("\nDone.")


if __name__ == "__main__":
    main()
