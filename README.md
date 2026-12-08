# Where Do I Even Ask? — Brunel University Policy & Campus Assistant

**Brunel Genesis 2026 Submission**  
An AI-powered RAG (Retrieval-Augmented Generation) campus and policy assistant grounded exclusively in official Brunel University London Senate Regulations, academic policies, and student support guidance.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://where-do-i-ask-zwbu8gdslgwtyappwzck7me.streamlit.app)

> **Try It Live:** No local setup required—test the deployed app directly in your browser at **[Where Do I Even Ask?](https://where-do-i-ask-zwbu8gdslgwtyappwzck7me.streamlit.app)** *(Note: If the app is sleeping after inactivity, click **"Yes, get this app back up!"** and wait ~20 seconds for it to wake).*
---

## 1. Problem Selected & Proposed Solution

### Problem Selected: Problem Statement 3
Students frequently face urgent, high-stakes academic and administrative questions—such as late coursework due to illness, extension rejection appeals, resit mark caps, attendance compliance, and academic integrity procedures. Currently, these rules are scattered across dozens of lengthy Senate Regulations and policy PDFs, leading students to miss strict deadlines (such as the 10-working-day Exceptional Circumstances window) or rely on unverified advice. Meanwhile, generic AI chatbots hallucinate policies or overlook critical timing and eligibility conditions.

### Proposed Solution
**Where Do I Even Ask?** is a citation-verified Retrieval-Augmented Generation (RAG) assistant built specifically for Brunel University London students. Instead of guessing from general training data, it retrieves relevant passages directly from official Brunel documents, evaluates timing and eligibility conditions, verifies every sentence against its source passage, displays exact PDF filenames and page numbers, and safely abstains or directs students to the Student Hub / eVision when a query is out of scope or requires private student records.

---

## 2. Key Features

* **Two-Pass JSON Citation Verification:** Every generated sentence is audited at temperature `0` against its cited source passage before display; unsupported claims are stripped automatically, and an honest confidence badge (*High*, *Medium*, or *Low Retrieval Match*) is shown.
* **Hybrid Semantic + Keyword Retrieval:** Combines `gemini-embedding-001` cosine similarity with an IDF keyword boost so both natural student phrasing and exact regulatory terms (e.g., *SEAtS*, *Senate Regulation 2*, *Exceptional Circumstances*) rank accurately.
* **Eligibility & Timing Condition Checks:** Distinguishes between pre-deadline extensions, post-deadline Exceptional Circumstances claims, and post-Board of Examiners appeals rather than giving generic advice.
* **Multi-Turn Follow-Up Context:** Rewrites follow-up questions in the background using prior conversation turns into standalone search queries.
* **High-Stakes Gating & Record Protection:** Refuses to guess on high-stakes topics (resits, module failure, misconduct) if no matching policy passage is retrieved, and protects student privacy by refusing personal record queries while directing users to **eVision** and their **Taught Programmes Office**.
* **Inspectable Source Passages:** Includes an expandable **View Retrieved Source Passages** panel displaying the exact PDF filename, page number, retrieval score, and verbatim quote for every answer.

---

## 3. Technologies Used

* **Frontend / Web App:** Streamlit (Python)
* **LLM & Embeddings:** Google Gemini API (`gemini-3.5-flash-lite` for query rewriting, answer generation, and JSON citation auditing; `gemini-embedding-001` for dense vector embeddings)
* **PDF Parsing & Retrieval:** `pypdf` / PyPDF2, NumPy (cosine similarity + custom IDF keyword scoring)
* **Environment & Configuration:** `python-dotenv`, JSON-based local vector store (`vector_index.json`)

---

## 4. Installation and Running Instructions

### Step 1: Open the Project Folder
Unzip the submission archive and open a terminal inside the project root directory:
```bash
cd where-do-i-ask-main
```

### Step 2: Create & Activate a Virtual Environment
**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Windows (Command Prompt / PowerShell):**
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3: Configure Your Gemini API Key
Copy `.env.example` to `.env` and add your Gemini API key:
```bash
cp .env.example .env
```
Open `.env` and set:
```env
GEMINI_API_KEY=your_api_key_here
```

### Step 4: Launch the Application
A pre-built `vector_index.json` is already included in the repository so you can launch the app immediately without waiting to re-index:
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in your browser.

### Re-Indexing PDFs (Optional)
All official Brunel policy PDFs are organized by topic inside `data/` (`appeals`, `attendance`, `campus`, `deadlines`, `extenuating`, `grades`, `integrity`, and `placements`). If you add or update any PDFs inside `data/`, rebuild the index before running the app:
```bash
python ingest.py
streamlit run app.py
```

---

## 5. Project Structure
```text
where-do-i-ask/
├── app.py               # Streamlit UI & hybrid RAG + citation verification pipeline
├── ingest.py            # Offline PDF parser and embedding generator
├── vector_index.json    # Pre-built vector embeddings for instant startup
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── README.md            # Project documentation and setup instructions
└── data/                # Official Brunel policy PDFs organized by topic
    ├── appeals/
    ├── attendance/
    ├── campus/
    ├── deadlines/
    ├── extenuating/
    ├── grades/
    ├── integrity/
    └── placements/
```

---

## 6. Team Members 

* **Saumyaa Amit Dhakan**
* **Abonti Kundu**

---

## 7. AI Tools and Third-Party Resources Used

* **Google Gemini API (`gemini-3.5-flash-lite` & `gemini-embedding-001`):** Used at runtime for query rewriting, grounded answer generation, sentence-level citation verification, and offline PDF embedding generation.
* **AI Coding & Documentation Assistants (Google Gemini):** Used during development for code debugging, README documentation structuring, and demo script preparation.
* **Third-Party Libraries:** `streamlit`, `google-genai`, `pypdf`, `numpy`, and `python-dotenv`.
* **Official Source Documents:** Publicly available Brunel University London Senate Regulations, Coursework Submission Policy, Exceptional Circumstances Guidance, Academic Appeals Guide, and Student Support handbooks stored in `data/`.
