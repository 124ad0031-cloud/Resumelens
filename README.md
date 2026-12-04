# ResumeLens: Explainable Resume Matching and Requirement-Level Evidence Retrieval

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-MiniLM-FFD21E?logo=huggingface) ![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white) ![Tests](https://img.shields.io/badge/Tests-9%20Passed-brightgreen) ![Institution](https://img.shields.io/badge/IIITDM%20Kurnool-CSE%20Department-003366)

---

### Academic Information

- **Institution:** Indian Institute of Information Technology, Design and Manufacturing, Kurnool (IIITDM Kurnool), Andhra Pradesh – 518007
- **Department:** Department of Computer Science & Engineering
- **Course:** Natural Language Processing (NLP)
- **Student Name:** **Ch.N.V.S.D.Neelesh**
- **Roll Number:** **124AD0031**
- **Course Instructor:** **Prof. Korra Sathya Babu** (Department of CSE)
- **Academic Year:** 2026–2027

---

## 📌 Executive Summary & Abstract

A job description may ask for REST API experience while a resume describes building web services in Flask. ResumeLens examines how well keyword matching and sentence embeddings retrieve the passage that supports each job requirement. Reviewers can inspect the original sentence, compare its rank under TF-IDF and MiniLM, and trace the overall score to requirement coverage and skill matches.

On eight hand-written paraphrase queries, MiniLM retrieved the expected sentence first in all eight cases, achieving a mean reciprocal rank of **1.000**, compared with **0.214** for TF-IDF. A separate benchmark uses three fictional roles and five resumes to explore how these methods perform when ranking whole resumes.

## Try it

**Windows:** Double-click **run_app.bat** in the extracted project folder. It opens ResumeLens in your browser. Keep the launcher window open while using the app. The first run needs Python installed and internet access to install any missing packages.

From the repository folder, create an environment and start the Streamlit app. On Windows with PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

An existing project environment only needs the last command. The default sentence Transformer downloads on first use. After caching the model, set `$env:HF_HUB_OFFLINE='1'` for an offline presentation. If the model is unavailable, the app identifies the TF-IDF fallback.

## Walk through a match

1. Choose **ML Engineer (NLP)** in the sidebar. The demo includes three roles and nine resumes. Four fictionalized student profiles illustrate chatbot development, sales analytics, full-stack development and test automation. The labelled research benchmark uses the original five resumes. You can also upload text files or text-based PDFs.
2. In **NLP comparison**, choose the requirement about building REST APIs and select Aisha Khan. Click **Compare evidence rankings**. Look for the sentence about creating web services in Flask.
3. Compare that sentence’s TF-IDF and MiniLM ranks. TF-IDF weights shared words. MiniLM uses contextual embeddings. Reciprocal rank fusion combines their positions using `1/(60 + lexical rank) + 1/(60 + semantic rank)`. Ties receive average ranks.
4. Open **Evidence explorer** to inspect the wording used for the candidate score. The fusion ranking is a separate experiment. In **Research lab**, move between skill-only and requirement-only scoring on the sensitivity chart to see where candidate scores cross.

## How the candidate score works

| Stage | Output |
| --- | --- |
| Parse | Job requirements and distinct resume sentences |
| Retrieve | Highest-similarity sentence for each requirement |
| Score evidence | Strong, partial, or missing evidence receives 1, 0.5, or 0 credit. Selected priority requirements count twice. |
| Check skills | Dictionary matches with adjacent alternatives such as PyTorch or TensorFlow counted as one criterion |
| Combine | Weighted average of requirement coverage and skill coverage. When no skill criteria are found, only requirement coverage contributes. |

## Evaluation

The paraphrase challenge asks each method to retrieve one expected sentence from eight possibilities for each of eight hand-written queries. Mean reciprocal rank averages the reciprocal of the expected sentence’s rank.

| Method | Observed MRR |
| --- | ---: |
| TF-IDF | 0.214 |
| all-MiniLM-L6-v2 | 1.000 |

The separate resume benchmark evaluates 15 author-labelled job–resume pairs with Top-1, NDCG@3 and Spearman rank correlation. Run it from **Research lab** to see results for each role. A small curated dataset limits conclusions about new resumes. Similarity can also retrieve a sentence that mentions a skill without demonstrating experience. Review the quoted evidence before interpreting the score.

## Reproduce the checks

```powershell
.\venv\Scripts\python.exe -m unittest test_research -v
.\venv\Scripts\python.exe test_core.py
```

The first command runs offline regression checks. The second exercises the actual Transformer. Matching lives in `matcher.py`, the retrieval comparisons and metrics in `research.py`, and the fictional examples in `samples.py` and `eval_data.py`.
