# LangChain, LangGraph & CrewAI Demos (Kimi K2.5 on AWS Bedrock)

Sample demo code for **LangChain**, **LangGraph**, and **CrewAI** using **Kimi K2.5** on **AWS Bedrock**. Each folder contains a self-contained Python demo with comments to support live explanation to participants.

## Prerequisites

- **Python 3.10+**
- **AWS credentials** with access to Amazon Bedrock (e.g. `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` or `~/.aws/credentials`)
- **Bedrock model access**: Enable **Kimi K2.5** (`moonshotai.kimi-k2.5`) in your AWS account (available in `us-east-1`, `us-west-2`)

## Quick start

```bash
# Option A: Install and run each demo in its folder
cd LangChain && pip install -r requirements.txt && python demo.py
cd LangGraph && pip install -r requirements.txt && python demo.py
cd CrewAI   && pip install -r requirements.txt && python demo.py

# Option B: Use a virtual environment and run all
python -m venv .venv
source .venv/bin/activate   # or: .venv\Scripts\activate on Windows
pip install -r LangChain/requirements.txt -r LangGraph/requirements.txt -r CrewAI/requirements.txt
python LangChain/demo.py
python LangGraph/demo.py
python CrewAI/demo.py
```

## What each demo covers

| Folder      | Concepts demonstrated |
|------------|------------------------|
| **LangChain** | Prompt templates, conversation memory (buffer), **function calling** (tools), **orchestration** with LCEL chains and a tool-calling agent |
| **LangGraph** | **StateGraph**, state (messages + reducer), **nodes** (agent, tools), **conditional edges** (route to tools vs end), **orchestration** loop (agent ↔ tools) |
| **CrewAI**    | **LLM** (Bedrock/Kimi), **agents** (role, goal, backstory, tools), **tasks** (description, expected output, context/dependencies), **Crew** orchestration, custom **tools** |

## Folder layout

```
langchaingraph/
├── README.md           # This file
├── LangChain/
│   ├── demo.py         # LangChain demo
│   └── requirements.txt
├── LangGraph/
│   ├── demo.py         # LangGraph demo
│   └── requirements.txt
└── CrewAI/
    ├── demo.py         # CrewAI demo
    └── requirements.txt
```

## Region

If Kimi K2.5 is in a different region, set:

```bash
export AWS_REGION=us-west-2   # or us-east-1
```

The demos read `AWS_REGION` from the environment.
