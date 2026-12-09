from typing import TypedDict

from langgraph.graph import StateGraph


class AgentState(TypedDict):
    user_mesage: str
    intent: str
    response: str


builder = StateGraph(AgentState)


def understand_request(state: AgentState):
    print("state", state)


builder.add_node("understand_request", understand_request)
