# مساعد تقارير المرضى الذكي للمستشفيات (Hospital Patient AI Agent)

نظام ذكاء اصطناعي متكامل للمستشفيات يتيح رفع ملفات **PDF** لتقارير المرضى وتخزينها في **Vector Database (Qdrant)** للإجابة عن الحالة الصحية، التاريخ المرضي، الأطباء والممرضين، وتواريخ الدخول والخروج، مع فحص حالة الأسرّة والأطباء المناوبين عبر **MCP**.

## المكونات والمفاهيم المطبقة
1. **LangChain:** توحيد التعامل مع الـ LLM وقوالب الأوامر (`ChatPromptTemplate`) والأدوات (`@tool`).
2. **Prompt Engineering:** توجيه دقيق مع خطوات التفكير المنطقي (**Chain of Thought**) ومنع التأليف.
3. **Embedding & Chunking (`src/rag.py`):** استخراج النص من ملفات **PDF** باستخدام `pypdf`، تقطيعه مع **`chunk_overlap`** حتى لا تضيع أي تفاصيل بين المقاطع، وتحويله لمتجهات عبر `GoogleGenerativeAIEmbeddings`.
4. **Vector Database (`Qdrant`):** تخزين المتجهات والبحث بالمعنى (**Semantic Search + Scoring**).
5. **RAG:** استرجاع أدق المقاطع من Qdrant وإرسالها للـ LLM كسياق موثوق.
6. **LangGraph & Memory (`src/agent.py`):** مسار عمل (Nodes & Loops) مع `MemorySaver` لحفظ سياق المحادثة.
7. **MCP (`src/mcp_server.py`):** خادم أدوات حية للاستعلام عن الأسرّة المتاحة والأطباء المناوبين.

## التشغيل السريع
```bash
py -m pip install -r requirements.txt
```
ضع مفتاح Gemini في ملف `.env`:
```env
OPENAI_API_KEY=AQ.your_key_here
OPENAI_MODEL=gemini-3.5-flash-lite
```
ثم شغّل السيرفر:
```bash
py -m uvicorn src.app:app --reload
```
وافتح المتصفح على `http://127.0.0.1:8000` وارفع ملف الـ PDF من الزرار الموجود على اليمين.
