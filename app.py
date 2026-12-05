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

WELCOME_MESSAGE = {
    "role": "assistant",
    "content": (
        "Hey! Hi, how are you? 👋 Welcome to **Where Do I Even Ask?** — your Brunel University campus & policy assistant.\n\n"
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
    parts = [q.strip() for q in re.split(r"\?+", query) if q.strip()]
    if len(parts) <= 1:
        return [query.strip()]
    return [p + "?" for p in parts[:4]]


def retrieve_chunks(query: str, index_data: list, category_filter: str | None = None, top_k: int = 5):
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

    subqueries = split_subqueries(query)
    per_query_k = top_k if len(subqueries) == 1 else 3

    best_by_chunk = {}
    for subq in subqueries:
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=subq,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        q_vec = np.array(resp.embeddings[0].values, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec) + 1e-10

        sub_scored = []
        for idx, item in enumerate(filtered):
            d_vec = np.array(item["embedding"], dtype=np.float32)
            score = float(np.dot(q_vec, d_vec) / (q_norm * (np.linalg.norm(d_vec) + 1e-10)))
            sub_scored.append((score, idx, item))

        sub_scored.sort(key=lambda x: x[0], reverse=True)
        for score, idx, item in sub_scored[:per_query_k]:
            if idx not in best_by_chunk or score > best_by_chunk[idx][0]:
                best_by_chunk[idx] = (score, item)

    merged = list(best_by_chunk.values())
    merged.sort(key=lambda x: x[0], reverse=True)
    return merged[: max(top_k, len(subqueries) * 3)]


def generate_grounded_answer(query: str, chunks: list) -> tuple[str, str, list[dict]]:
    if not chunks:
        return (
            "No matching information was found in the loaded Brunel University documents. "
            "Contact the **Student Hub** (Bannerman Centre, +44 (0)1895 268268) or check **brunel.ac.uk**.",
            "Low",
            [],
        )

    normalized_chunks = []
    for item in chunks:
        if isinstance(item, tuple):
            score, rec = item
            clean_score = round(float(score), 3)
            normalized_chunks.append(
                {
                    **rec,
                    "score": clean_score,
                    "quote": rec.get("quote") or rec.get("text", "")[:280].strip() + "...",
                }
            )
        else:
            normalized_chunks.append(
                {
                    **item,
                    "quote": item.get("quote") or item.get("text", "")[:280].strip() + "...",
                }
            )

    top_score = normalized_chunks[0]["score"]
    confidence_label = (
        "High" if top_score >= 0.72
        else "Medium" if top_score >= CONFIDENCE_THRESHOLD
        else "Low"
    )

    if top_score < CONFIDENCE_THRESHOLD:
        return (
            "The uploaded public Brunel documents do not contain enough verified detail to answer this reliably. "
            "Verify directly via **eVision**, **brunel.ac.uk**, or the **Student Hub**.",
            "Low",
            normalized_chunks[:3],
        )

    context_blocks = []
    for idx, c in enumerate(normalized_chunks, start=1):
        context_blocks.append(
            f"[Source {idx}: {c['source']} | Page {c['page']} | Category: {c['category']}]\n{c['text']}"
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
            f"2. The student asked {len(subqueries)} separate questions—answer EVERY question in order using one bold sub-heading or bullet per question (~90 words per question).\n"
            "3. For each question, lead with the exact app, portal, regulation, venue, or office name in bold.\n"
            "4. If the provided context lacks verified info for one of the questions (e.g., a food outlet not in the loaded PDFs), explicitly state that for that item instead of skipping it.\n"
        )
        max_tokens = 260 * len(subqueries)
    elif wants_detail:
        length_and_format_rules = (
            "2. The student asked for detailed information: provide a thorough, well-structured response (**300 to 450 words**).\n"
            "3. Lead with the exact app, portal, form, regulation, or office name in bold (e.g., **SEAtS**, **eVision**, **Student Hub**).\n"
            "4. Organize into clear bold sub-sections or numbered steps covering all rules, eligibility criteria, deadlines, and exceptions from the context.\n"
        )
        max_tokens = 850
    else:
        length_and_format_rules = (
            "2. Keep answers concise and scannable: **110 to 160 words maximum**.\n"
            "3. Lead with the exact app, portal, form, regulation, or office name in bold (e.g., **SEAtS**, **eVision**, **Student Hub**).\n"
            "4. Use **3 to 5 short bullet points** (max 1–2 lines each) for steps, rules, or contact details—no long paragraphs.\n"
        )
        max_tokens = 320

    system_instruction = (
        "You are 'Where Do I Even Ask?', an official public-information assistant for Brunel University London.\n"
        "Follow these strict formatting and length rules:\n"
        "1. NO greetings, preambles, or closing summaries—start immediately with the direct answer in sentence 1.\n"
        f"{length_and_format_rules}"
        "5. Cite the exact PDF filename and page number inline (e.g., `[Source: filename.pdf, Page 3]`) for every claim.\n"
        "6. Answer ONLY using the provided context. Never invent links, phone numbers, or policies."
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

    return response.text.strip(), confidence_label, normalized_chunks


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
        st.session_state.messages = [WELCOME_MESSAGE.copy()]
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
    st.session_state.messages = [WELCOME_MESSAGE.copy()]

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