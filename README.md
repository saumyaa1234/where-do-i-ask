🎓 Where Do I Even Ask?

An AI-powered Campus & Policy Navigator for Brunel University London students. Built using Retrieval-Augmented Generation (RAG) and the Google Gemini API, it helps students navigate university regulations, deadlines, assessments, accommodation, and campus support services with fast, citation-backed answers grounded strictly in official public university documents.

Disclaimer: This application is an AI-powered student information assistant and does not constitute official Brunel University London advice. Students should always confirm critical academic, financial, or administrative decisions via eVision, brunel.ac.uk, or the Student Hub.

1. Problem Statement & Proposed Solution

Selected Problem

University students frequently struggle to find clear, actionable answers to everyday academic and campus questions—such as how to apply for a coursework extension, what happens after missing an examination due to illness, how resit mark capping works, or which office handles specific administrative issues. Critical information is scattered across dozens of lengthy Senate regulations, policy PDFs, handbooks, and campus guides, often leading students to miss strict deadlines (such as the 10-working-day Exceptional Circumstances window) or rely on unverified advice. Meanwhile, generic AI chatbots frequently hallucinate rules, ignore eligibility conditions, or invent policies.

Proposed Solution

Where Do I Even Ask? solves this by providing a conversational, single-entry-point assistant grounded exclusively in official, public Brunel University London PDF documents. Instead of guessing from general training data, the system retrieves relevant policy passages, checks timing and eligibility conditions, verifies every generated claim against its source text through a second-pass audit, and attaches verifiable document and page citations—while safely abstaining whenever information is missing or requires private student records.

2. Key Features

Strict Document-Grounded Q&A: Answers are generated exclusively from indexed Brunel University London policy documents, handbooks, and campus guides.

Multi-Turn Follow-Up Context Rewriting: Automatically rewrites follow-up questions into self-contained standalone queries before searching, displaying the rewritten query transparently in the interface.

Hybrid Vector + Keyword Retrieval: Combines semantic vector similarity with an inverse document frequency (IDF) keyword boost across all indexed documents to locate both conceptual matches and exact regulatory clauses.

Verifiable Inline Citations & Supporting Quotes: Attaches exact PDF filenames and page numbers to every factual claim and displays verbatim supporting excerpts inside an expandable View Cited Source Passages panel.

Second-Pass JSON Citation Verification: Runs a dedicated low-temperature verification check after answer generation to confirm that every sentence is supported by its cited passages, stripping unsupported statements automatically.

Eligibility & Condition Checking: Enforces timing, assessment-type, and procedural conditions (such as distinguishing pre-deadline coursework extensions from post-deadline Exceptional Circumstances claims, and noting that rejected extension requests can only be appealed after the Board of Examiners has met).

High-Stakes Regulation Gating & Honest Confidence Labelling: Assigns High Confidence only when retrieval similarity passes threshold and all claims pass citation verification. For high-stakes topics (module failure, resits, progression, misconduct, appeals), refuses to guess if no matching regulation passage is found and directs students to the Student Hub (+44 (0)1895 268268).

Private Student Record Protection: Explicitly refuses requests for personal grades or individual SEAtS attendance logs while guiding students to eVision or SEAtS with citations.

Interactive Topic Filters & Suggested Prompts: Provides quick-access category pills covering Deadlines & Extensions, Extenuating Circumstances, Failing & Resits, Attendance, Academic Integrity, Accommodation, Campus Contacts, Food, and Library/IT.

3. Technologies Used

Programming Language: Python 3.10+

Web Interface: Streamlit (custom CSS styling, interactive topic pills, chat history, and citation expanders)

AI & Embedding Models: Google GenAI SDK (gemini-3.5-flash-lite for query rewriting, grounded generation, and JSON citation verification; gemini-embedding-001 for semantic text embeddings)

Retrieval & Vector Storage: Local JSON vector index (vector_index.json) powered by NumPy cosine similarity blended with IDF keyword scoring

PDF Processing & Ingestion: pypdf ingestion pipeline (ingest.py) for extracting text by page and caching embeddings

Environment & Security Management: python-dotenv for loading local API keys securely without hardcoding secrets

4. Installation and Running Instructions (From Scratch)

Follow these step-by-step instructions to run the application locally from the submitted ZIP archive.

Prerequisites

Python 3.10 or higher installed on your system.

A valid Google Gemini API Key (obtainable from Google AI Studio).

Step 1: Extract the ZIP Archive

Unzip the submitted archive (where-do-i-ask.zip) to a folder on your computer.

Open your terminal (Command Prompt or PowerShell on Windows, or Terminal on macOS/Linux) and navigate into the extracted project directory.

Step 2: Create and Activate a Virtual Environment

Create an isolated Python virtual environment inside the project folder and activate it:

On macOS / Linux: Run python3 -m venv venv followed by source venv/bin/activate.

On Windows: Run python -m venv venv followed by venv\Scripts\activate.

Step 3: Install Required Dependencies

With your virtual environment active, install all required Python packages listed in requirements.txt by running pip install -r requirements.txt.

Step 4: Add Your Gemini API Key

All personal API keys have been removed from this submission archive for security.

In the root of the project folder, create a new file named .env (or rename .env.example to .env).

Open .env in any text editor and add your Gemini API key using the format GEMINI_API_KEY="your_actual_api_key_here".

Save and close the .env file.

Step 5: Document Index (Pre-Built)

This submission includes a pre-built vector_index.json containing embeddings for all public Brunel University London PDFs in the data/ folder, so no additional indexing step is required before running. 

Step 6: Run the Application

Start the Streamlit web server by running streamlit run app.py in your terminal. Once running, open the local URL displayed in your terminal (typically http://localhost:8501) in your web browser.

5. Team Members and Their Contributions

Project Team — Brunel University London:

Dataset Curation & Ingestion Pipeline: Collected, organized, and indexed official public Brunel University London Senate regulations, policy documents, and campus guides (data/, ingest.py, vector_index.json).

RAG Architecture & Grounding Logic: Built the hybrid vector + IDF keyword retrieval engine, multi-turn follow-up query rewriter, eligibility/condition prompt rules, JSON citation verification pass, and high-stakes regulation guardrails (app.py).

Frontend Interface & Quality Evaluation: Designed the Streamlit user interface, interactive topic pills, citation source expanders, and end-to-end regression evaluation scenarios.

6. AI Tools and Third-Party Resources Used

Google Gemini API (gemini-3.5-flash-lite & gemini-embedding-001): Used for generating semantic document/query embeddings, rewriting follow-up queries, generating grounded responses, and running automated JSON citation verification.

AI Coding Assistant (Google Gemini): Used during development to assist with refining the RAG architecture, designing guardrail logic, and structuring documentation.

Third-Party Python Libraries: Streamlit, Google GenAI Python SDK (google-genai), NumPy, pypdf, and python-dotenv.

Knowledge Base Sources: Publicly available Brunel University London Senate Regulations, Academic Appeals Guides, Exceptional Circumstances Guidance, Coursework Submission Policies, Student Attendance Policies, Placement Learning Policies, and Campus Guides stored in data/.
