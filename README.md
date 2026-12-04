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

**Which sentence in a resume supports a job requirement?** A job asks for experience building REST APIs. Aisha’s resume says she created web services in Flask that let other teams call language models. ResumeLens retrieves the sentence, shows its wording, and lets a reviewer inspect how it contributes to a candidate score.

| Method | What it ranks | How it works |
| --- | --- | --- |
| TF-IDF | Resume sentences | Weights shared terms and compares vectors using cosine similarity. |
| MiniLM | Resume sentences | Encodes the requirement and each sentence as 384-dimensional vectors and compares their directions. |
| Reciprocal rank fusion | Resume sentences | Combines each sentence’s positions in the lexical and semantic lists. Ties receive average ranks. |
| Hybrid coverage score | Candidates | Combines requirement coverage (60% by default) with explicit skill coverage (40%). |

## Explore the app

| Tab | What you can do |
| --- | --- |
| Overview | Compare candidates, inspect the requirement heatmap and download the ranking as CSV. |
| Evidence explorer | Read the best sentence for each requirement, inspect close calls and skill gaps, and export the evidence. |
| NLP comparison | Compare two phrases or rank the sentences of one resume against a selected requirement. |
| Research lab | Vary the scoring weight, test repeated or masked text, and run the candidate and paraphrase benchmarks. |
| Method & limitations | Inspect the scoring rules and assumptions behind the results. |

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

### Candidate ranking on 15 labelled pairs

The table shows means over three roles with the default settings and no priority requirements.

| Method | Top-1 | NDCG@3 | Spearman |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.667 | 0.938 | 0.710 |
| MiniLM | 0.667 | 0.938 | 0.710 |
| Skill mentions | **0.833** | **0.961** | **0.786** |
| Hybrid coverage score | 0.667 | 0.938 | 0.745 |

Top-1 measures whether a highest-scoring resume has the best label and shares credit among tied leaders. NDCG@3 rewards relevant resumes near the top three positions. Spearman measures agreement across the full ranking. MiniLM retrieved all eight intended paraphrases first, while skill mentions led on this small candidate benchmark. Rerun both experiments in **Research lab**.

## Dataset

The interactive demo pairs **three roles with nine resumes**. Five fictional candidates have author-assigned relevance labels for each role, producing the 15 benchmark pairs. Four additional fictionalized student profiles illustrate chatbot development, sales analytics, full-stack development and test automation. These four are available for demonstrations and have no benchmark labels. The eight paraphrase queries form a separate sentence-retrieval exercise.

For a classroom example, compare Students C and D against the API requirement. One profile describes building backend services and the other describes testing endpoints. Reading their retrieved sentences shows why matching the term “API” alone leaves an important question open.

## Project structure

| File | Responsibility |
| --- | --- |
| `run_app.bat`, `app.py` | Windows launcher and Streamlit interface |
| `matcher.py`, `skills.py` | Parse resumes, retrieve evidence, group skill alternatives and score coverage |
| `samples.py`, `eval_data.py`, `student_samples.py` | Demo text, labelled role–resume pairs and four student profiles |
| `research.py` | Sentence-rank comparison, sensitivity analysis and benchmark metrics |
| `evaluate.py` | Command-line ranking evaluation with CSV output |
| `test_core.py`, `test_research.py` | Model checks and offline regression tests |

## Reproduce the checks

```powershell
.\venv\Scripts\python.exe -m unittest test_research -v
.\venv\Scripts\python.exe test_core.py
```

The first command runs offline regression checks. The second exercises the actual Transformer.
