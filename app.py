import json
from pathlib import Path
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()
INDEX_FILE = Path("vector_index.json")

TAXONOMY = {
    "deadlines": {
        "label": "1. Deadlines & Extensions",
        "subs": {
            "Coursework Extensions": "How long is a standard coursework extension and what reasons qualify?",
            "How & When to Apply": "How do I apply for an extension and what is the deadline to submit a request?",
            "Late Submission Penalties": "What are the grade penalties for submitting coursework late?",
            "Group Work Delays": "What happens if one group member misses a shared coursework deadline?",
        },
    },
    "extenuating": {
        "label": "2. Extenuating Circumstances",
        "subs": {
            "What Counts (Eligibility)": "What situations count as valid extenuating circumstances?",
            "Evidence & Deadlines": "What evidence is required for an extenuating circumstances claim and when is it due?",
            "Missed Live Exams": "What should I do if I miss a live exam due to sudden illness or emergency?",
            "Retrospective Claims": "Can I submit an extenuating circumstances claim after sitting an exam?",
        },
    },
    "grades": {
        "label": "3. Failing, Resits & Progression",
        "subs": {
            "Failing a Module": "What happens if I fail a module and can it be compensated?",
            "Resit Rules & Capped Marks": "When do resits take place and are resit marks capped?",
            "Academic Appeals": "What are the valid grounds for submitting an academic appeal?",
            "Degree Classification": "How is my final degree classification calculated across academic years?",
        },
    },
    "attendance": {
        "label": "4. Attendance & Time Out",
        "subs": {
            "Absence Reporting": "How do I report an absence from lectures or seminars?",
            "Intermission / Suspending": "How can I temporarily suspend or intermit my studies?",
            "Transfers & Withdrawals": "What is the process for changing my course or withdrawing from university?",
            "Visa Compliance": "What are the attendance requirements for international Student Visa holders?",
        },
    },
    "integrity": {
        "label": "5. Academic Integrity & Conduct",
        "subs": {
            "Plagiarism & Collusion": "How does the university define plagiarism and collusion?",
            "Use of Generative AI": "What are the rules on using generative AI tools in coursework?",
            "Exam Hall Rules": "What items are prohibited in the exam hall and what if I feel unwell during an exam?",
            "Support & Adjustments": "How do I arrange disability support or extra time for exams?",
        },
    },
    "accommodation": {
        "label": "6. Campus Accommodation",
        "subs": {
            "Contracts & Moving Out": "Can I leave my campus accommodation contract early if I withdraw or intermit?",
            "Room Swaps & Transfers": "How do I request a room swap or transfer in university halls?",
            "Guests, Noise & Flat Rules": "What are the rules on overnight guests and quiet hours in campus halls?",
            "Maintenance & Inspections": "How do I report an urgent maintenance repair in my campus room?",
        },
    },
    "contacts": {
        "label": "7. Who Do I Contact? (Services)",
        "subs": {
            "Jobs & Job Shop": "Where do I go on campus to find part-time student jobs or career advice?",
            "Money & Hardship Funds": "Who do I contact about tuition fees or emergency financial hardship funds?",
            "Health & Wellbeing": "How do I contact university counselling, wellbeing, or medical services?",
            "Academic & Union Desks": "Where can I get independent academic appeal advice or academic writing support?",
        },
    },
    "food": {
        "label": "8. Campus Food, Drinks & Shops",
        "subs": {
            "Quick Bites & Sandwiches": "Where can I grab a sandwich, Subway, or quick lunch on campus?",
            "Hot Meals & Global Food": "Where can I find Indian food or hot meals on campus?",
            "Coffee, Bars & Social": "Where are the campus coffee shops and Students' Union bars located?",
            "Dietary & Opening Hours": "Which campus food outlets offer halal or vegan options and what are their hours?",
        },
    },
    "library": {
        "label": "9. Library, IT & Facilities",
        "subs": {
            "Borrowing & Fines": "How many library books can I borrow and are there overdue fines?",
            "Study Spaces & Bookings": "How do I book a group study room in the library?",
            "IT, Wi-Fi & Printing": "How do I connect to eduroam Wi-Fi and top up printing credits?",
            "Transport & ID Cards": "How do I replace a lost student ID card or get a campus parking permit?",
        },
    },
}

SYSTEM_INSTRUCTION = """
You are "Where Do I Even Ask?", a university policy and campus guide assistant.
Answer the student's question using ONLY the provided policy excerpts below.

STRICT RULES:
1. If the provided excerpts do NOT contain the answer, respond ONLY with:
"I don't know based on the official university documents provided."
Do NOT guess, extrapolate, or use outside knowledge.
2. Keep the answer short, clear, and practical (3-5 sentences max). If the excerpt names a specific campus office (like the Job Shop, Registry, or Advice Centre), highlight it clearly.
3. Include a section titled **Exact Source Passage:** with a verbatim quote from the excerpt, followed by the document filename and page number.
4. Always end your response with:
*Note: This is an automated summary for guidance only and does not constitute official university advice.*
"""


@st.cache_resource
def load_index():
    if not INDEX_FILE.exists():
        return []
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def retrieve_chunks(query: str, chunks: list, category_filter: str | None = None, top_k: int = 4):
    if not chunks:
        return [], 0.0

    q_resp = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    q_vec = np.array(q_resp.embeddings[0].values, dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)

    pool = [c for c in chunks if c["category"] == category_filter] if category_filter else chunks
    if not pool:
        pool = chunks

    scored = []
    for c in pool:
        c_vec = np.array(c["embedding"], dtype=np.float32)
        sim = float(np.dot(q_vec, c_vec) / (q_norm * np.linalg.norm(c_vec) + 1e-9))
        scored.append((sim, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_k]
    best_score = top[0][0] if top else 0.0
    return top, best_score


def generate_answer(question: str, top_chunks: list, best_score: float, history: list):
    if best_score < 0.58 or not top_chunks:
        return (
            "I don't know based on the official university documents provided.\n\n"
            "*Note: This is an automated summary for guidance only and does not constitute official university advice.*",
            "Low (Out of Scope)",
        )

    confidence = "High" if best_score >= 0.74 else "Medium"
    context_text = "\n\n".join(
        [f"[Document: {c['source']} | Page: {c['page']}]\n{c['text']}" for _, c in top_chunks]
    )

    recent_turns = "\n".join(
        [f"{m['role'].upper()}: {m['content']}" for m in history[-4:]]
    )

    prompt = (
        f"CONVERSATION HISTORY:\n{recent_turns}\n\n"
        f"POLICY EXCERPTS:\n{context_text}\n\n"
        f"STUDENT QUESTION: {question}"
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
        ),
    )
    return response.text, f"{confidence} ({best_score:.0%})"


st.set_page_config(page_title="Where Do I Even Ask?", page_icon="🎓", layout="centered")
st.title("🎓 Where Do I Even Ask?")
st.caption("Ask about university rules, campus support desks, halls, or food—grounded strictly in public university handbooks.")

chunks = load_index()
if not chunks:
    st.warning("No indexed documents found. Add public PDFs to `data/<category>/` and run `python ingest.py`.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

with st.expander("📂 Browse Common Topics (9 Categories)", expanded=len(st.session_state.messages) == 0):
    selected_cat = st.pills(
        "Step 1: Pick a category (optional filter)",
        options=list(TAXONOMY.keys()),
        format_func=lambda k: TAXONOMY[k]["label"],
        selection_mode="single",
    )

    if selected_cat:
        subs = TAXONOMY[selected_cat]["subs"]
        selected_sub = st.pills(
            "Step 2: Tap a common question or type your own below",
            options=list(subs.keys()),
            selection_mode="single",
        )
        if selected_sub and st.button(f"Ask: \"{subs[selected_sub]}\"", use_container_width=True):
            st.session_state.pending_prompt = subs[selected_sub]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("confidence"):
            st.caption(f"Retrieval Confidence: **{msg['confidence']}**")
        if msg.get("sources"):
            with st.expander("View Retrieved Policy Excerpts"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']} (Page {s['page']})**")
                    st.text(s["text"])

user_input = st.chat_input("Ask any question about university rules, services, or campus...")
prompt_to_run = st.session_state.pending_prompt or user_input
st.session_state.pending_prompt = None

if prompt_to_run:
    st.session_state.messages.append({"role": "user", "content": prompt_to_run})
    with st.chat_message("user"):
        st.markdown(prompt_to_run)

    with st.chat_message("assistant"):
        with st.spinner("Searching official university documents..."):
            top_chunks, best_score = retrieve_chunks(prompt_to_run, chunks, selected_cat)
            answer, conf_label = generate_answer(
                prompt_to_run, top_chunks, best_score, st.session_state.messages[:-1]
            )
            st.markdown(answer)
            st.caption(f"Retrieval Confidence: **{conf_label}**")

            source_list = [c for _, c in top_chunks]
            if source_list:
                with st.expander("View Retrieved Policy Excerpts"):
                    for s in source_list:
                        st.markdown(f"**{s['source']} (Page {s['page']})**")
                        st.text(s["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "confidence": conf_label,
        "sources": source_list,
    })