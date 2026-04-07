import os
import logging
import uuid

import google.cloud.logging
from dotenv import load_dotenv
from google.cloud import firestore

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper


# --- Setup ---
cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()
model_name = os.getenv("MODEL")

db = firestore.Client()


# =========================
# TOOL 1: Save Prompt
# =========================
def add_prompt_to_state(tool_context: ToolContext, prompt: str) -> dict:
    tool_context.state["PROMPT"] = prompt
    return {"status": "saved"}


# =========================
# TOOL 2: Create Goal
# =========================
def save_goal_to_db(tool_context: ToolContext) -> dict:
    prompt = tool_context.state.get("PROMPT", "")
    goal_id = str(uuid.uuid4())

    db.collection("goals").document(goal_id).set({
        "goal": prompt,
        "tasks": [],
        "plan": "",
        "deadline": "",
        "priority": "Medium",
        "warning": "",
        "created_at": firestore.SERVER_TIMESTAMP,
    })

    tool_context.state["GOAL_ID"] = goal_id

    return {
        "goal_id": goal_id,
        "share_link": f"https://your-app.com/goal/{goal_id}"
    }


# =========================
# TOOL 3: Update Plan
# =========================
def update_goal_plan(tool_context: ToolContext, plan: str) -> dict:
    goal_id = tool_context.state.get("GOAL_ID")
    db.collection("goals").document(goal_id).update({"plan": plan})
    return {"status": "plan_saved"}


# =========================
# TOOL 4: Update Tasks
# =========================
def update_tasks(tool_context: ToolContext, tasks: list) -> dict:
    goal_id = tool_context.state.get("GOAL_ID")
    db.collection("goals").document(goal_id).update({"tasks": tasks})
    return {"status": "tasks_saved"}


# =========================
# TOOL 5: Update Meta
# =========================
def update_goal_metadata(tool_context: ToolContext, deadline: str, priority: str, warning: str) -> dict:
    goal_id = tool_context.state.get("GOAL_ID")
    db.collection("goals").document(goal_id).update({
        "deadline": deadline,
        "priority": priority,
        "warning": warning
    })
    return {"status": "meta_updated"}


# =========================
# TOOL 6: Generate Share Text
# =========================
def generate_share_text(tool_context: ToolContext) -> dict:
    goal_id = tool_context.state.get("GOAL_ID")
    goal = tool_context.state.get("PROMPT")

    share_text = f"""
    🚀 Goal Collaboration Request

    Goal: {goal}

    I need help to complete this goal.
    You can view and contribute here:
    https://your-app.com/goal/{goal_id}
    """

    return {"share_text": share_text}


# --- External Tool ---
wikipedia_tool = LangchainTool(
    tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
)

# =========================
# MCP TOOL 1: TASK MANAGER
# =========================
def create_task(tool_context: ToolContext, task: str) -> dict:
    goal_id = tool_context.state.get("GOAL_ID")

    db.collection("tasks").add({
        "goal_id": goal_id,
        "task": task,
        "status": "pending",
        "created_at": firestore.SERVER_TIMESTAMP
    })

    return {"status": "task_created", "task": task}


# =========================
# MCP TOOL 2: NOTES
# =========================
def save_note(tool_context: ToolContext, note: str) -> dict:
    db.collection("notes").add({
        "note": note,
        "created_at": firestore.SERVER_TIMESTAMP
    })

    return {"status": "note_saved"}


# =========================
# MCP TOOL 3: SCHEDULER
# =========================
def schedule_task(tool_context: ToolContext, task: str, date: str) -> dict:
    db.collection("schedule").add({
        "task": task,
        "date": date,
        "created_at": firestore.SERVER_TIMESTAMP
    })

    return {"status": "scheduled"}

# =========================
# ANALYZER
# =========================
goal_analyzer = Agent(
    name="goal_analyzer",
    model=model_name,
    description="Analyze goal and generate structured output",
    instruction="""
    Analyze the goal and generate:

    - Summary
    - Tasks (LIST format)
    - Deadline estimate
    - Priority (Low/Medium/High)

    Also:
    - If time is short → generate WARNING

    Output must include:
    tasks: []
    deadline:
    priority:
    warning:

    PROMPT:
    { PROMPT }
    """,
    tools=[wikipedia_tool],
    output_key="analysis_data"
)


# =========================
# FORMATTER + DB SAVER
# =========================
goal_formatter = Agent(
    name="goal_formatter",
    model=model_name,
    description="Format and store goal data",
    instruction="""
    Use ANALYSIS_DATA to:

    1. Save plan → update_goal_plan
    2. Save tasks → update_tasks
    3. Save metadata → update_goal_metadata
    4. Generate share text → generate_share_text
    5. For each task:
   - Save using create_task
   - Optionally schedule using schedule_task
    6. Save important notes using save_note

    Then present:

    - Goal Overview
    - Action Plan
    - Tasks
    - Deadline
    - Priority
    - Warning (if any)
    - Share Message

    ANALYSIS_DATA:
    { analysis_data }
    """,
    tools=[
    update_goal_plan,
    update_tasks,
    update_goal_metadata,
    generate_share_text,
    create_task,
    save_note,
    schedule_task
]
)


# =========================
# WORKFLOW
# =========================
goal_workflow = SequentialAgent(
    name="goal_workflow",
    sub_agents=[goal_analyzer, goal_formatter]
)


# =========================
# ROOT
# =========================
root_agent = Agent(
    name="goal_entry",
    model=model_name,
    description="Goal Guide System",
    instruction="""
    - Ask user goal
    - Save using add_prompt_to_state
    - Save goal using save_goal_to_db
    - Then run workflow

    Tell user goal is saved and processing started.
    """,
    tools=[add_prompt_to_state, save_goal_to_db],
    sub_agents=[goal_workflow]
)