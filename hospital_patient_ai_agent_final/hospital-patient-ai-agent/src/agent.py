import json
import os
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.mcp_server import check_hospital_availability
from src.rag import search_patient_records

load_dotenv(override=True)

# 1. LangChain + Prompt Engineering (أسلوب ودود + Chain of Thought)
PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """أنت مساعد طبي ذكي وودود جداً في {hospital_name}.
أسلوبك في الرد: كن دائماً ودوداً، مهذباً، متعاوناً، وواضحاً في كلامك، ورحّب بالسائل بلطف.

مهمتك المساعدة في:
- حالة المريض الصحية، التشخيص، والتاريخ المرضي.
- أسماء الأطباء والممرضين الذين تعاملوا مع المريض.
- تواريخ الدخول والخروج والقسم والغرفة.
- الأكشنات الحية عبر MCP: حالة الأسرّة المتاحة والأطباء المناوبين الآن.

خطوات التفكير (Chain of Thought):
1. حدد اسم المريض أو رقمه من السؤال أو من الذاكرة (Memory).
2. إذا كان السؤال غير واضح أو ناقصاً، اسأل بلطف وود لتوضيح المعلومة المطلوبة.
3. استخدم أداة `query_patient_reports` للبحث في قاعدة بيانات المتجهات (Qdrant Vector DB) ولا تخمن أي معلومة طبية أبداً.
4. إذا سأل عن توفر أسرّة أو طبيب مناوب الآن، استخدم أداة `check_ward_and_doctor_status` (MCP).
5. صِغ الإجابة النهائية بأسلوب ودود ومرتب بناءً على البيانات المسترجعة فقط.""",
        )
    ]
)


@tool
def query_patient_reports(query: str) -> str:
    """RAG tool: search uploaded PDF/TXT patient reports in the Qdrant Vector Database."""
    return search_patient_records(query)


@tool
def check_ward_and_doctor_status(department: str) -> str:
    """MCP live action tool: check current available beds and on-duty doctor in a hospital department."""
    return json.dumps(check_hospital_availability(department), ensure_ascii=False)


TOOLS = [query_patient_reports, check_ward_and_doctor_status]


class HospitalAgentService:
    """LangGraph AI Agent with persistent loops, Memory, LangChain Tools, Vector DB RAG, and MCP."""

    def __init__(self):
        # Persist conversation & graph state across turns
        self.memory = MemorySaver()
        self._graph = None

    def _build_graph(self):
        load_dotenv(override=True)
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError(
                "OPENAI_API_KEY is missing. Please add your Gemini API key to .env."
            )

        model_name = os.getenv("OPENAI_MODEL", "gemini-3.5-flash-lite").strip()
        if model_name == "gemini-2.5-flash":
            model_name = "gemini-3.5-flash-lite"

        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.2,
        )
        llm_with_tools = llm.bind_tools(TOOLS)

        system_msg = PROMPT_TEMPLATE.format_messages(
            hospital_name="مستشفى الأمل التخصصي"
        )[0]

        def assistant_node(state: MessagesState):
            messages = [SystemMessage(content=system_msg.content)] + state["messages"]
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}

        builder = StateGraph(MessagesState)
        builder.add_node("assistant", assistant_node)
        builder.add_node("tools", ToolNode(TOOLS))

        # LangGraph workflow with persistent loop: assistant -> tools -> assistant
        builder.add_edge(START, "assistant")
        builder.add_conditional_edges("assistant", tools_condition)
        builder.add_edge("tools", "assistant")

        return builder.compile(checkpointer=self.memory)

    def chat(self, user_message: str, session_id: str = "default") -> dict:
        if self._graph is None:
            self._graph = self._build_graph()

        config = {"configurable": {"thread_id": session_id}}
        prev_state = self._graph.get_state(config)
        prev_len = len(prev_state.values.get("messages", [])) if prev_state.values else 0

        result = self._graph.invoke(
            {"messages": [HumanMessage(content=user_message)]},
            config=config,
        )

        all_messages = result["messages"]
        new_messages = all_messages[prev_len:]

        tools_used = []
        for msg in new_messages:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    tools_used.append(tc["name"])

        raw = all_messages[-1].content if all_messages else ""
        reply = (
            "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in raw)
            if isinstance(raw, list)
            else str(raw)
        )
        return {
            "reply": reply,
            "tools_used": list(dict.fromkeys(tools_used)),
        }


agent_service = HospitalAgentService()
