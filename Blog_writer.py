from langgraph.graph import StateGraph
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
import os
from tavily import TavilyClient
from typing import Optional
import os
from dotenv import load_dotenv
from prompts.topic_prompt import TOPIC_PROMPT
from prompts.research_prompt import RESEARCH_PROMPT
from prompts.writer_prompt import ARTICLE_PROMPT

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

class BlogState(TypedDict):
    topic: str
    title: str
    research: str
    article: str
    approved: bool

def suggest_topic(state):
    response = llm.invoke(TOPIC_PROMPT.format(topic=state["topic"]))
    state["title"] = response.content
    return state

def research_topic(state):
    query = state["title"]
    # Tavily enforces a maximum query length (400 chars). Truncate safely.
    def _truncate(q: Optional[str], max_len: int = 400) -> str:
        if not q:
            return ""
        q = str(q)
        if len(q) <= max_len:
            return q
        # Prefer to cut at the last whitespace before max_len to avoid mid-word truncation
        cut = q.rfind(" ", 0, max_len)
        if cut == -1:
            return q[:max_len]
        return q[:cut]

    safe_query = _truncate(query, 400)

    # Try the search with the safe/truncated query. If it still fails for some reason,
    # fall back to using the original (shorter) topic or an empty query to avoid crashing.
    try:
        search_result = tavily.search(
            query=safe_query,
            search_depth="advanced",
            max_results=5,
            include_answer=True,
            include_raw_content=False
        )
    except Exception as e:
        # If Tavily rejects the query, try progressively smaller fallbacks.
        fallback_query = _truncate(state.get("topic") or "", 300)
        try:
            search_result = tavily.search(
                query=fallback_query,
                search_depth="advanced",
                max_results=5,
                include_answer=True,
                include_raw_content=False
            )
        except Exception:
            # Last-resort: use an empty search result structure so the flow continues.
            search_result = {"answer": ""}

    research = llm.invoke(
        RESEARCH_PROMPT.format(results=search_result["answer"])
    )

    state["research"] = research.content
    return state

def write_article(state):
    article = llm.invoke(ARTICLE_PROMPT.format(
        research=state["research"],
        title=state["title"]
    ))
    state["article"] = article.content
    return state

graph = StateGraph(BlogState)

graph.add_node("suggest", suggest_topic)
graph.add_node("research", research_topic)
graph.add_node("write", write_article)

graph.set_entry_point("suggest")
graph.add_edge("suggest", "research")
graph.add_edge("research", "write")

app = graph.compile()
