import json
import os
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
        "How do I report an absence?",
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
        "How do I contact the Job Shop for part-time work?",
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


def retrieve_chunks(query: str, index_data: list, category_filter: str | None = None, top_k: int = 6):
    client = get_client()
    if not client or not index_data:
        return []

    filtered = (
        [item for item in index_data if item["category"] == category_filter]
        if category_filter
        else index_data
    )
    if not filtered:
        filtered = index_data

    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    q_vec = np.array(resp.embeddings[0].values, dtype=np.float32)
    q_norm = np.linalg.norm(q_vec) + 1e-10

    scored = []
    for item in filtered:
        d_vec = np.array(item["embedding"], dtype=np.float32)
        score = float(np.dot(q_vec, d_vec) / (q_norm * (np.linalg.norm(d_vec) + 1e-10)))
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def generate_grounded_answer(query: str, retrieved: list):
    if not retrieved or retrieved[0][0] < CONFIDENCE_THRESHOLD:
        return (
            "I don't know based on the official university documents currently loaded. "
            "Try selecting a specific category above or rephrasing your question.",
            "Low",
            [],
        )

    top_score = retrieved[0][0]
    confidence = "High" if top_score >= 0.70 else "Medium"

    context_blocks = []
    for idx, (score, item) in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[Source {idx} | File: {item['source']} | Page: {item['page']} | Category: {item['category']}]\n"
            f"{item['text']}"
        )

    prompt = (
        "You are 'Where Do I Even Ask?', a thorough, direct, and helpful university student assistant.\n"
        "Answer the student's question in comprehensive detail using ONLY the provided context snippets below.\n"
        "Rules:\n"
        "1. Start immediately with a clear, direct summary sentence that explicitly names the exact app, portal, form, or office required (e.g., 'Use the SEAtS mobile app to register your attendance...'). Never start with greetings or filler like 'Hey there!' or 'I can certainly help you with that!'.\n"
        "2. Provide a complete, detailed breakdown of everything relevant in the snippets—include all step-by-step instructions, specific deadlines or timeframes, eligibility rules, exceptions, and important tips.\n"
        "3. Organize the response cleanly with bold section headers and detailed bullet points so a student gets the full picture without needing follow-up questions.\n"
        "4. Do NOT use outside knowledge. If specific details are not in the snippets, state only what is covered without guessing.\n"
        "5. Cite the exact source filename and page number in brackets after each point, e.g.,. Do not end with closing filler like 'Let me know if you need anything else!'.\n\n"
        f"CONTEXT:\n{chr(10).join(context_blocks)}\n\n"
        f"STUDENT QUESTION: {query}"
    )

    client = get_client()
    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )

    citations = [
        {
            "source": item["source"],
            "page": item["page"],
            "category": item["category"],
            "score": round(score, 2),
            "quote": item["text"][:280].strip() + ("..." if len(item["text"]) > 280 else ""),
        }
        for score, item in retrieved[:2]
        if score >= CONFIDENCE_THRESHOLD
    ]

    return response.text, confidence, citations


# 4. Sidebar with Stats & Controls
index_data = load_index()
indexed_files = sorted({item["source"] for item in index_data})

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
        st.session_state.messages = []
        st.rerun()

    st.caption("Grounded strictly in public university policies & campus guides.")

# 5. Hero Banner
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">Campus & Policy Navigator</div>
        <h1 class="hero-title">🎓 Where Do I Even Ask?</h1>
        <p class="hero-subtitle">
            Instant, citation-backed answers on university deadlines, resits, halls, campus food,
            and support desks—grounded strictly in official documents.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not get_client():
    st.error("Missing `GEMINI_API_KEY` in your `.env` file.")
    st.stop()

if not index_data:
    st.warning("No indexed documents found yet. Add public PDFs to `data/<category>/` and run `python ingest.py`.")

# 6. Interactive Category Pills & Suggested Prompts
if "messages" not in st.session_state:
    st.session_state.messages = []

label_to_key = {v[0]: k for k, v in CATEGORIES.items()}
selected_label = st.pills(
    "Filter by topic (optional):",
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
        if msg["role"] == "assistant" and msg.get("confidence"):
            badge_cls = (
                "badge-high" if msg["confidence"] == "High"
                else "badge-med" if msg["confidence"] == "Medium"
                else "badge-low"
            )
            st.markdown(
                f'<span class="{badge_cls}">● {msg["confidence"]} Confidence</span>',
                unsafe_allow_html=True,
            )
        st.markdown(msg["content"])

        if msg.get("citations"):
            with st.expander("🔍 View Verbatim Source Quotes & Citations"):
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
        with st.spinner("Searching official university documents..."):
            retrieved = retrieve_chunks(active_query, index_data, category_filter=selected_cat)
            answer, confidence, citations = generate_grounded_answer(active_query, retrieved)

        badge_cls = (
            "badge-high" if confidence == "High"
            else "badge-med" if confidence == "Medium"
            else "badge-low"
        )
        st.markdown(f'<span class="{badge_cls}">● {confidence} Confidence</span>', unsafe_allow_html=True)
        st.markdown(answer)

        if citations:
            with st.expander("🔍 View Verbatim Source Quotes & Citations"):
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
            "confidence": confidence,
            "citations": citations,
        }
    )