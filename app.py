import json
import os
import re
from pathlib import Path
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Page Configuration
st.set_page_config(
    page_title="Where Do I Even Ask?",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded",
)

load_dotenv()

# 2. Custom CSS for Modern Aesthetic UI
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}

    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
        max-width: 820px;
    }

    .hero-card {
        background: linear-gradient(135deg, #002147 0%, #004080 60%, #0066CC 100%);
        color: white;
        padding: 2rem 2.2rem;
        border-radius: 18px;
        box-shadow: 0 10px 25px -5px rgba(0, 33, 71, 0.25);
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
    }
    .hero-left {
        flex: 1;
    }
    .hero-right {
        flex-shrink: 0;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .hero-logo {
        max-height: 78px;
        width: auto;
        object-fit: contain;
        background: rgba(255, 255, 255, 0.96);
        padding: 10px 14px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        backdrop-filter: blur(6px);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: rgba(255, 255, 255, 0.88);
        margin: 0;
        line-height: 1.5;
    }

    div[data-testid="stPills"] button {
        border-radius: 999px !important;
        border: 1px solid #E2E8F0 !important;
        background-color: #FFFFFF !important;
        color: #1E293B !important;
        font-weight: 500 !important;
        padding: 6px 14px !important;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03) !important;
        transition: all 0.15s ease-in-out !important;
    }
    div[data-testid="stPills"] button:hover {
        border-color: #004080 !important;
        color: #004080 !important;
        transform: translateY(-1px);
    }

    div[data-testid="stChatMessage"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }

    .badge-high {
        display: inline-block;
        background-color: #DCFCE7;
        color: #166534;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .badge-med {
        display: inline-block;
        background-color: #FEF3C7;
        color: #92400E;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .badge-low {
        display: inline-block;
        background-color: #FEE2E2;
        color: #991B1B;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }

    .citation-card {
        background-color: #F8FAFC;
        border-left: 4px solid #004080;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-top: 0.75rem;
        font-size: 0.88rem;
        color: #334155;
    }
    .citation-meta {
        font-weight: 600;
        color: #003366;
        margin-bottom: 0.35rem;
        font-size: 0.82rem;
    }
    .citation-quote {
        font-style: italic;
        color: #475569;
        line-height: 1.45;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 3. Constants & Taxonomy
INDEX_PATH = Path("vector_index.json")
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"
CONFIDENCE_THRESHOLD = 0.58
BRUNEL_LOGO_URL = "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSLcpJ1MfTLEE3DELu4YfbfuJPUQ4nFxDN7MJJRdv8HHFgfrZKL6kbGZFU&s=10"

NO_ANSWER = (
    "I don't know based on the university documents currently available to me. "
    "I don't want to guess or provide potentially incorrect information."
)

WELCOME_MESSAGE = {
    "role": "assistant",
    "content": (
        "Hey! Hi, how are you? 👋 Welcome to **Where Do I Even Ask?** — your AI-powered Brunel University campus & policy assistant.\n\n"
        "Ask me anything about **deadlines & extensions, resits, SEAtS attendance, campus halls, academic integrity, or support desks**, "
        "or pick a topic pill above to get started!"
    ),
}

CATEGORIES = {
    "deadlines": ("⏰ Deadlines & Extensions", [
        "How do I apply for a coursework extension?",
        "What is the penalty for submitting coursework late?",
    ]),
    "extenuating": ("🩺 Extenuating Circumstances", [
        "What counts as valid extenuating circumstances?",
        "What evidence do I need if I miss an exam due to illness?",
    ]),
    "grades": ("📊 Failing, Resits & Progression", [
        "What happens if I fail a module?",
        "Are resit marks capped?",
    ]),
    "attendance": ("📅 Attendance & Time Out", [
        "How do I register my attendance for teaching events?",
        "How do I request temporary time out (abeyance)?",
    ]),
    "integrity": ("⚖️ Academic Integrity & Conduct", [
        "What are the rules on using AI tools in coursework?",
        "What happens during an academic misconduct investigation?",
    ]),
    "accommodation": ("🏠 Campus Accommodation", [
        "How do I report a maintenance issue in halls?",
        "What are the rules on overnight guests in accommodation?",
    ]),
    "contacts": ("🧭 Who Do I Contact?", [
        "How do I contact the Student Hub or Advice Service?",
        "Where can I get financial hardship or wellbeing support?",
    ]),
    "food": ("🍔 Campus Food, Drinks & Shops", [
        "Where is Subway on campus and when is it open?",
        "Where can I get Indian food or halal options on campus?",
    ]),
    "library": ("📚 Library, IT & Facilities", [
        "How do I book a group study room in the library?",
        "How do I connect my laptop to campus Wi-Fi (eduroam)?",
    ]),
}


@st.cache_resource
def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


@st.cache_data
def load_index():
    if not INDEX_PATH.exists():
        return []
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def split_subqueries(query: str) -> list[str]:
    """Split multi-question prompts on '?' into up to 4 individual sub-queries."""
    parts = [q.strip() for q in re.split(r"\?+", query) if q.strip()]
    if len(parts) <= 1:
        return [query.strip()]
    return [p + "?" for p in parts[:4]]


def classify_unanswerable_personal_query(query: str) -> str | None:
    """
    Detect queries that require private student records or module-specific
    deadlines that do not exist in general university policy PDFs.
    """
    q = re.sub(r"^\s*\d+[\.\)]\s*", "", query.strip().lower())

    # Priority 1: Personal examination results / grades
    grade_patterns = [
        r"\bwhat (?:grade|mark|score|result)s? (?:did|have) i (?:receive|received|get|got|achieve|achieved|obtain|obtained)\b",
        r"\bwhat (?:was|were) my (?:\w+\s+){0,3}(?:grade|mark|result|score)s?\b",
        r"\bwhat (?:is|are) my (?:\w+\s+){0,3}(?:grade|mark|result|score)s?\b",
        r"\b(?:show|tell|give|check|find|look up) (?:me )?my (?:\w+\s+){0,3}(?:grade|mark|result|score)s?\b",
    ]
    if any(re.search(p, q) for p in grade_patterns):
        return (
            "I cannot access your personal student records or individual examination results. "
            "Please check your confirmed results through **eVision** or contact your **Taught Programmes Office (TPO)** or **Personal Tutor**."
        )

    # Priority 2: Personal attendance percentage / missed sessions
    attendance_patterns = [
        r"\bwhat is my (?:\w+\s+){0,2}attendance\b",
        r"\b(?:show|tell|give|check|view) (?:me )?my (?:\w+\s+){0,2}attendance\b",
        r"\bhow many (?:days|classes|lectures|seminars|sessions) (?:of attendance )?(?:have i|did i) miss(?:ed)?\b",
        r"\bmy (?:current )?attendance (?:percentage|rate|record|history|score)\b",
    ]
    if any(re.search(p, q) for p in attendance_patterns):
        return (
            "I cannot access your individual **SEAtS** attendance record or personal attendance percentage. "
            "Please check your personal attendance record directly in the **SEAtS** app or contact your **Personal Tutor** or **Taught Programmes Office (TPO)**."
        )

    # Priority 3: Exact assignment deadline without module code/brief
    deadline_patterns = [
        r"\bexact deadline for my (?:assignment|coursework|essay|report|exam)\b",
        r"\bwhen is my (?:assignment|coursework|essay|report) due\b",
        r"\bhaven'?t provided my module\b",
        r"\bwithout (?:my )?module (?:code|name|details)\b",
    ]
    if any(re.search(p, q) for p in deadline_patterns):
        return (
            "I cannot give an exact deadline for your assignment because assessment dates depend on your specific module and are not listed in general university policy documents. "
            "Please check your module page on **Brightspace**, your assignment brief, or contact your **Module Leader** or **Taught Programmes Office (TPO)**."
        )

    return None


def extract_metadata(rec: dict, score: float) -> dict:
    """Safely extract source filename, page number, category, and quote from an index record."""
    source = (
        rec.get("source")
        or rec.get("filename")
        or rec.get("file")
        or rec.get("document")
        or "Unknown Document"
    )
    if "/" in str(source) or "\\" in str(source):
        source = Path(str(source)).name

    page = rec.get("page") or rec.get("page_number") or rec.get("page_num") or "N/A"
    category = rec.get("category") or "General"
    raw_text = str(rec.get("text") or rec.get("content") or "").strip()
    quote = str(rec.get("quote") or "").strip()
    if not quote and raw_text:
        quote = raw_text[:280].strip() + ("..." if len(raw_text) > 280 else "")

    return {
        "source": str(source),
        "page": page,
        "category": str(category),
        "text": raw_text,
        "score": round(float(score), 3),
        "quote": quote,
    }


def retrieve_chunks(query: str, index_data: list, top_k: int = 5) -> list[dict]:
    """Search across all indexed documents using cosine similarity and return normalized chunk dicts."""
    client = get_client()
    if not client or not index_data:
        return []

    subqueries = split_subqueries(query)
    best_by_chunk: dict[int, dict] = {}

    for subq in subqueries:
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=subq,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        q_vec = np.array(resp.embeddings[0].values, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec) + 1e-10

        for idx, item in enumerate(index_data):
            embedding = item.get("embedding")
            raw_text = str(item.get("text") or item.get("content") or "").strip()
            if not embedding or not raw_text:
                continue

            d_vec = np.array(embedding, dtype=np.float32)
            score = float(np.dot(q_vec, d_vec) / (q_norm * (np.linalg.norm(d_vec) + 1e-10)))

            if idx not in best_by_chunk or score > best_by_chunk[idx]["score"]:
                best_by_chunk[idx] = extract_metadata(item, score)

    results = sorted(best_by_chunk.values(), key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def clean_empty_citations(text: str) -> str:
    """Remove any accidental empty citation parentheses such as (``) or ()."""
    cleaned = re.sub(r"\s*\(\s*`*\s*`*\s*\)", "", text)
    cleaned = re.sub(r"\s*\[\s*`*\s*`*\s*\]", "", cleaned)
    return cleaned.strip()


def generate_grounded_answer(query: str, chunks: list[dict]) -> tuple[str, str, list[dict]]:
    """Generate a strictly grounded response with retrieval-match labels and safe abstention fallbacks."""
    personal_reply = classify_unanswerable_personal_query(query)
    if personal_reply:
        return personal_reply, "Low", []

    if not chunks:
        return NO_ANSWER, "Low", []

    top_score = chunks[0]["score"]
    retrieval_label = (
        "High" if top_score >= 0.72
        else "Medium" if top_score >= CONFIDENCE_THRESHOLD
        else "Low"
    )

    if top_score < CONFIDENCE_THRESHOLD:
        return NO_ANSWER, "Low", []

    context_blocks = []
    for idx, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"DOCUMENT_ID: {idx}\n"
            f"FILENAME: {c['source']}\n"
            f"PAGE_NUMBER: {c['page']}\n"
            f"CATEGORY: {c['category']}\n"
            f"PASSAGE:\n{c['text']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    subqueries = split_subqueries(query)
    is_multi = len(subqueries) > 1

    detail_triggers = (
        "detail",
        "detailed",
        "in depth",
        "in-depth",
        "explain fully",
        "step by step",
        "step-by-step",
        "comprehensive",
        "everything about",
        "full breakdown",
    )
    wants_detail = any(trigger in query.lower() for trigger in detail_triggers)

    if is_multi:
        length_and_format_rules = (
            f"- The student asked {len(subqueries)} separate questions—answer EVERY question in order using one bold sub-heading or bullet per question (~90 words per question).\n"
            "- For each question, lead with the exact app, portal, regulation, venue, or office name in bold.\n"
            "- If the provided passages lack verified info for one of the questions, explicitly abstain for that specific question instead of guessing.\n"
        )
        max_tokens = 280 * len(subqueries)
    elif wants_detail:
        length_and_format_rules = (
            "- The student asked for detailed information: provide a thorough, well-structured response (**300 to 450 words**).\n"
            "- Lead with the exact app, portal, form, regulation, or office name in bold (e.g., **SEAtS**, **eVision**, **Student Hub**).\n"
            "- Organize into clear bold sub-sections or numbered steps covering all rules, eligibility criteria, deadlines, and exceptions from the passages.\n"
        )
        max_tokens = 850
    else:
        length_and_format_rules = (
            "- Keep answers concise and scannable: **110 to 170 words maximum**.\n"
            "- Lead with the exact app, portal, form, regulation, or office name in bold (e.g., **SEAtS**, **eVision**, **Student Hub**).\n"
            "- Use **3 to 5 short bullet points** (max 1–2 lines each) for steps, rules, or contact details—no long paragraphs.\n"
        )
        max_tokens = 350

    system_instruction = (
        "You are 'Where Do I Even Ask?', an AI-powered student information assistant for Brunel University London.\n"
        "Follow these strict grounding and formatting rules:\n"
        "- NO greetings, preambles, or closing summaries—start immediately with the direct answer in sentence 1.\n"
        "- Answer ONLY using the retrieved university passages provided in the context.\n"
        "- Check carefully whether the passages actually answer the student's question. If the topic is unrelated to the passages (e.g., space travel) or the passages do not contain the answer, reply ONLY with the exact string:\n"
        f"{NO_ANSWER}\n"
        "- Priority 4 (Guarantees vs. Opportunities): If asked whether Brunel guarantees an internship or placement, explicitly state in sentence 1 that the university documents do not guarantee an internship to every student, then explain how placement opportunities are supported.\n"
        "- Priority 6 (Academic & Student Support): When asked who to contact for academic or student support, cover the relevant support routes present in the passages—such as **Personal Tutor**, **Module Leader**, **Taught Programmes Office (TPO)**, **Academic Liaison Librarian / ASK Academic Skills**, and **Student Hub / Student Support and Welfare**—not just a single library contact.\n"
        "- Priority 7 (Failing a Module & Progression): When asked what happens if a student fails a module, explain reassessment/resit eligibility, mark capping rules if stated in the passages, **Board of Examiners** progression decisions under Senate Regulations, and **eVision** notifications.\n"
        "- Strictly distinguish coursework extensions from Exceptional Circumstances, and distinguish degree transfers from academic progression.\n"
        "- Never claim access to personal student records, grades, or attendance logs.\n"
        f"{length_and_format_rules}"
        "- CITATION FORMAT (MANDATORY): At the end of every sentence or bullet point, cite the exact FILENAME and PAGE_NUMBER from the context metadata in parentheses like this: (coursework-submission-policy.pdf, p. 5). Never output empty parentheses or empty backticks.\n"
        "- Never invent deadlines, policies, contact details, phone numbers, or links."
    )

    prompt = f"Context:\n{context_text}\n\nStudent Question: {query}"

    client = get_client()
    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
            max_output_tokens=max_tokens,
        ),
    )

    answer_text = clean_empty_citations(response.text or "")
    if not answer_text or answer_text == NO_ANSWER:
        return NO_ANSWER, "Low", []

    return answer_text, retrieval_label, chunks


# 4. Sidebar with Stats & Controls
index_data = load_index()
indexed_files = sorted(
    {
        Path(str(item.get("source") or item.get("filename") or item.get("file") or "Unknown Document")).name
        for item in index_data
    }
)

with st.sidebar:
    st.markdown("### 🎓 Knowledge Base Status")
    col1, col2 = st.columns(2)
    col1.metric("Documents", len(indexed_files))
    col2.metric("Text Chunks", len(index_data))

    if indexed_files:
        with st.expander("📄 Loaded University Files", expanded=False):
            for f_name in indexed_files:
                st.caption(f"• {f_name}")
    else:
        st.info("Add PDFs to `data/<category>/` and run `python ingest.py`.")

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = [WELCOME_MESSAGE.copy()]
        st.rerun()

    st.caption("Grounded strictly in public university policies & campus guides.")

# 5. Hero Banner with Brunel Logo & AI Disclaimer
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-left">
            <div class="hero-badge">Campus & Policy Navigator</div>
            <h1 class="hero-title">🎓 Where Do I Even Ask?</h1>
            <p class="hero-subtitle">
                Instant, citation-backed answers on university deadlines, resits, halls, campus food,
                and support desks—grounded strictly in public university documents.
            </p>
        </div>
        <div class="hero-right">
            <img src="{BRUNEL_LOGO_URL}" class="hero-logo" alt="Brunel University London">
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "This is an AI-powered student information assistant, not official "
    "Brunel University advice. Always check official university policies "
    "for confirmation."
)

if not get_client():
    st.error("Missing `GEMINI_API_KEY` in your `.env` file.")
    st.stop()

if not index_data:
    st.warning("No indexed documents found yet. Add public PDFs to `data/<category>/` and run `python ingest.py`.")

# 6. Interactive Category Pills & Suggested Prompts
if "messages" not in st.session_state:
    st.session_state.messages = [WELCOME_MESSAGE.copy()]

label_to_key = {v[0]: k for k, v in CATEGORIES.items()}
selected_label = st.pills(
    "Topic suggestions (optional):",
    options=list(label_to_key.keys()),
    selection_mode="single",
)
selected_cat = label_to_key.get(selected_label)

suggested_prompt = None
if selected_cat:
    st.caption(f"Suggested questions for **{selected_label}**:")
    q_cols = st.columns(len(CATEGORIES[selected_cat][1]))
    for idx, q_text in enumerate(CATEGORIES[selected_cat][1]):
        if q_cols[idx].button(q_text, key=f"sug_{selected_cat}_{idx}", use_container_width=True):
            suggested_prompt = q_text

# 7. Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🎓"):
        retrieval_match = msg.get("retrieval_match") or msg.get("confidence")
        if msg["role"] == "assistant" and retrieval_match:
            badge_class = (
                "badge-high" if retrieval_match == "High"
                else "badge-med" if retrieval_match == "Medium"
                else "badge-low"
            )
            st.markdown(
                f'<span class="{badge_class}">● {retrieval_match} Retrieval Match</span>',
                unsafe_allow_html=True,
            )
        st.markdown(msg["content"])

        if msg.get("citations"):
            with st.expander("🔍 View Retrieved Source Passages"):
                for cit in msg["citations"]:
                    st.markdown(
                        f"""
                        <div class="citation-card">
                            <div class="citation-meta">📄 {cit['source']} — Page {cit['page']} (Match: {cit['score']})</div>
                            <div class="citation-quote">"{cit['quote']}"</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# 8. Handle User Input
user_input = st.chat_input("Ask anything about deadlines, resits, halls, food, or campus desks...")
active_query = suggested_prompt or user_input

if active_query:
    st.session_state.messages.append({"role": "user", "content": active_query})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(active_query)

    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Searching university documents..."):
            retrieved = retrieve_chunks(active_query, index_data, top_k=5)
            answer, retrieval_match, citations = generate_grounded_answer(active_query, retrieved)

        badge_class = (
            "badge-high" if retrieval_match == "High"
            else "badge-med" if retrieval_match == "Medium"
            else "badge-low"
        )
        st.markdown(f'<span class="{badge_class}">● {retrieval_match} Retrieval Match</span>', unsafe_allow_html=True)
        st.markdown(answer)

        if citations:
            with st.expander("🔍 View Retrieved Source Passages"):
                for cit in citations:
                    st.markdown(
                        f"""
                        <div class="citation-card">
                            <div class="citation-meta">📄 {cit['source']} — Page {cit['page']} (Match: {cit['score']})</div>
                            <div class="citation-quote">"{cit['quote']}"</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "retrieval_match": retrieval_match,
            "citations": citations,
        }
    )