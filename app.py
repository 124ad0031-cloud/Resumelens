"""
app.py  -  Streamlit interface of ResumeLens (AI resume screening assistant).
Run with:  streamlit run app.py
All NLP work is done by matcher.py.
"""

import html
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

import matcher
import research
from samples import SAMPLE_JD, SAMPLE_RESUMES
from eval_data import EVAL_SET, RESUMES
from student_samples import STUDENT_RESUMES

st.set_page_config(page_title="ResumeLens", page_icon="📄", layout="wide")

st.markdown("""
<style>
.hero {background: linear-gradient(120deg,#111827 0%,#134E4A 100%); color:white;
       padding: 1.3rem 1.8rem; border-radius: 14px; margin-bottom: 1rem;}
.hero h1 {margin:0; font-size: 2rem; color:white;}
.hero p  {margin:.3rem 0 0 0; opacity:.92;}
.card {padding:.6rem .85rem; border-radius:8px; margin:.35rem 0; color:#1B2A41; line-height:1.45;}
.Strong {background:#D8F0E1; border-left:6px solid #2E8B57;}
.Partial {background:#FBF0CF; border-left:6px solid #E0A800;}
.Missing {background:#F8DADF; border-left:6px solid #D1495B;}
.small {font-size:.85rem; opacity:.85;}
.chip {display:inline-block; padding:2px 10px; border-radius:12px; margin:2px; font-size:.85rem; color:#1B2A41;}
.chip.ok {background:#D8F0E1;} .chip.no {background:#F8DADF;} .chip.extra {background:#E3E7EC;}
</style>
<div class="hero">
  <h1>ResumeLens</h1>
  <p>EXPLAINABLE NLP LAB &nbsp; | &nbsp; Evidence retrieval · Skill coverage · Ranking experiments</p>
  <p>Compare resume evidence against a role, inspect uncertainty, and evaluate ranking methods.</p>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner="Loading the Transformer (first run downloads about 90 MB)...")
def get_model():
    return matcher.load_model()

model, model_error = get_model()


def run_analysis(jd_text, resume_items, strong, partial, weight, blind, _model, priorities=()):
    """Analyse every resume against the job description. resume_items = tuple of (name, text)."""
    requirements = matcher.extract_requirements(jd_text)
    jd_skills = matcher.find_skills(jd_text)
    results = {}
    for name, text in resume_items:
        text = matcher.anonymize(text) if blind else text
        outcome = matcher.analyze_candidate(requirements, jd_skills, text, _model, strong, partial, weight, priorities)
        if outcome is not None:
            results[name] = outcome
    return requirements, sorted(jd_skills), results


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Engine")
    if model is not None:
        st.success("Transformer active\n\nall-MiniLM-L6-v2 (6 layers, 384-dim embeddings)")
    else:
        st.error("Transformer could not be loaded: using the keyword fallback (TF-IDF). "
                 "Connect to the internet once to download the model.")
        with st.expander("Error details"):
            st.code(model_error)

    st.header("Data")
    source = st.radio("Candidates", ["Demo data", "Upload my own"], label_visibility="collapsed")
    demo_job = st.selectbox("Demo role", list(EVAL_SET), disabled=source != "Demo data")
    blind = st.toggle("Blind screening", value=False,
                      help="Masks names, e-mails, phone numbers and links before scoring to reduce bias.")

    st.header("Scoring")
    weight = st.slider("Weight of requirement matching", 0.0, 1.0, 0.6, 0.05,
                       help="Final score = weight x requirement coverage + (1 - weight) x skill-keyword coverage")
    default_strong, default_partial = (0.50, 0.35) if model is not None else (0.30, 0.15)
    strong = st.slider("Strong-match threshold", 0.10, 0.90, default_strong, 0.01, key=f"s{model is not None}")
    partial = st.slider("Partial-match threshold", 0.05, 0.80, default_partial, 0.01, key=f"p{model is not None}")
    if partial >= strong:
        st.warning("Partial threshold should be lower than the strong threshold.")
        st.stop()

# ------------------------------------------------------------------ inputs
left, right = st.columns([1, 1])
with left:
    st.subheader("1. Job description")
    jd_file = st.file_uploader("Upload job description (.txt/.pdf), or edit the text below",
                               type=["txt", "pdf"], key="jd_file")
    if source == "Demo data" and st.session_state.get("demo_role") != demo_job:
        st.session_state["jd"] = EVAL_SET[demo_job][0]
        st.session_state["demo_role"] = demo_job
    if jd_file is not None and st.session_state.get("jd_upload") != jd_file.file_id:
        try:
            st.session_state["jd"] = matcher.read_uploaded_file(jd_file)
            st.session_state["jd_upload"] = jd_file.file_id
        except Exception as error:
            st.warning(f"Could not read that file: {error}")
    if "jd" not in st.session_state:
        st.session_state["jd"] = SAMPLE_JD
    jd_text = st.text_area("Job description", key="jd", height=300, label_visibility="collapsed")

with right:
    st.subheader("2. Candidate resumes")
    resumes = {}
    if source == "Demo data":
        resumes = {**RESUMES, **STUDENT_RESUMES}
        st.caption(f"{len(resumes)} demo profiles: five benchmark resumes and four fictionalized student project profiles.")
        for index, (name, text) in enumerate(resumes.items(), 1):
            with st.expander(f"Candidate {index}" if blind else name):
                st.text(matcher.anonymize(text) if blind else text)
    else:
        files = st.file_uploader("Upload resumes (.txt or .pdf)", type=["txt", "pdf"], accept_multiple_files=True)
        for uploaded in files or []:
            try:
                text = matcher.read_uploaded_file(uploaded)
                if text.strip():
                    name = uploaded.name.rsplit(".", 1)[0]
                    while name in resumes:
                        name += " (duplicate)"
                    resumes[name] = text
                else:
                    st.warning(f"{uploaded.name}: no text found (scanned PDFs are not supported).")
            except Exception as error:
                st.warning(f"Could not read {uploaded.name}: {error}")

requirements = matcher.extract_requirements(jd_text)
if len(requirements) == 0:
    st.info("Add a job description with at least one requirement line (3 or more words).")
    st.stop()
if len(resumes) == 0:
    st.info("Add at least one resume.")
    st.stop()

with st.expander("Optional: prioritize role-specific requirements"):
    priorities = st.multiselect("Requirements that count twice in coverage", requirements,
                                help="Set priorities before inspecting scores. This allows an explicit role-specific rubric rather than secretly tuning rankings.")
analysis_key = (jd_text, tuple(resumes.items()), strong, partial, weight, blind, model is not None, tuple(priorities))
if st.session_state.get("analysis_key") != analysis_key:
    with st.spinner("Retrieving resume evidence..."):
        st.session_state["analysis_result"] = run_analysis(jd_text, tuple(resumes.items()), strong, partial, weight, blind, model, priorities)
        st.session_state["analysis_key"] = analysis_key
requirements, jd_skills, results = st.session_state["analysis_result"]
if not results:
    st.warning("No resume contained analysable text.")
    st.stop()

# candidate labels (anonymous in blind mode)
names = list(results.keys())
label = {name: (f"Candidate {i + 1}" if blind else name) for i, name in enumerate(names)}
ranked = sorted(names, key=lambda n: results[n]["score"], reverse=True)

st.divider()
tab1, tab2, tab3, lab, tab4 = st.tabs(["Overview", "Evidence explorer",
                                  "NLP comparison", "Research lab", "Method & limitations"])
st.caption("Research prototype only. Scores are evidence-retrieval heuristics, not hiring decisions or probabilities.")

# ------------------------------------------------------------------ TAB 1: ranking
with tab1:
    best = ranked[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidates screened", len(results))
    c2.metric("Requirements extracted", len(requirements))
    c3.metric("Top candidate", label[best], f"{results[best]['score']}")
    c4.metric("Semantic-only evidence", sum(r["transformer_only"] for r in results.values()) if model is not None else "N/A",
              help="Requirements matched by meaning although the resume sentence shares almost no words with them.")
    if blind:
        st.info("Blind screening is ON: names and contact details were masked before scoring.")

    table = []
    for rank, name in enumerate(ranked, start=1):
        r = results[name]
        counts = pd.Series([row["status"] for row in r["evidence"]]).value_counts()
        table.append({
            "Rank": rank, "Candidate": label[name], "Score (0-100)": r["score"], "Verdict": matcher.verdict(r["score"]),
            "Strong": int(counts.get("Strong", 0)), "Partial": int(counts.get("Partial", 0)),
            "Missing": int(counts.get("Missing", 0)),
            "Skill criteria matched": f"{len(r['satisfied_skill_groups'])}/{len(r['satisfied_skill_groups']) + len(r['missing_skill_groups'])}",
        })
    table_df = pd.DataFrame(table)

    col_a, col_b = st.columns([2, 3])
    with col_a:
        st.subheader("Ranking")
        st.bar_chart(table_df.set_index("Candidate")["Score (0-100)"])
    with col_b:
        st.subheader("Requirement coverage matrix")
        matrix = np.array([[row["semantic"] for row in results[name]["evidence"]] for name in ranked])
        fig = Figure(figsize=(7, 0.6 * len(ranked) + 1.6))
        ax = fig.subplots()
        image = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=max(0.8, float(matrix.max())), aspect="auto")
        ax.set_xticks(range(len(requirements)))
        ax.set_xticklabels([f"R{i + 1}" for i in range(len(requirements))])
        ax.set_yticks(range(len(ranked)))
        ax.set_yticklabels([label[n] for n in ranked])
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(image, ax=ax, fraction=0.03)
        fig.tight_layout()
        st.pyplot(fig)
    st.caption("Green = higher best-sentence similarity. Similarity does not establish that the requirement is satisfied.")

    st.dataframe(table_df, hide_index=True, width="stretch")
    st.download_button("Download ranking (.csv)", table_df.to_csv(index=False), "resumelens_ranking.csv")
    with st.expander("Requirements extracted from the job description (R1, R2, ...)"):
        for i, requirement in enumerate(requirements):
            st.write(f"**R{i + 1}.** {requirement}")
        st.write("**Skills detected in the job description:** " + (", ".join(jd_skills) or "none"))

# ------------------------------------------------------------------ TAB 2: deep-dive
with tab2:
    chosen = st.selectbox("Candidate", ranked, format_func=lambda n: label[n])
    r = results[chosen]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Match score", r["score"], matcher.verdict(r["score"]), delta_color="off")
    m2.metric("Requirement coverage", f"{r['requirement_score']}%")
    m3.metric("Skill coverage", "n/a" if r["skill_score"] is None else f"{r['skill_score']}%")
    m4.metric("Transformer-only matches", r["transformer_only"])
    with st.expander("How this score was calculated"):
        st.write(f"Requirement coverage: {r['requirement_score']:.1f}% × {weight:.2f}")
        if r['skill_score'] is not None:
            st.write(f"Skill-criteria coverage: {r['skill_score']:.1f}% × {1-weight:.2f}")
        else:
            st.write("No skill criteria detected; only requirement coverage is used.")
        st.metric("Combined evidence score", f"{r['score']:.1f} / 100")

    st.subheader("Evidence for each requirement")
    st.caption("A small margin between the best and second-best sentences, or a similarity near a threshold, indicates evidence worth reviewing manually.")
    for i, row in enumerate(r["evidence"]):
        evidence_text = html.escape(row["evidence"]) if row["status"] != "Missing" else \
            "<i>No convincing evidence found. Closest sentence: </i>" + html.escape(row["evidence"])
        st.markdown(
            f'<div class="card {row["status"]}"><b>R{i + 1} - {row["status"]}</b> '
            f'<span class="small">(similarity {row["semantic"]:.2f} · evidence margin {row["margin"]:.2f})</span><br>'
            f'<b>Requires (weight {row["importance"]}):</b> {html.escape(row["requirement"])}<br><b>Resume says:</b> {evidence_text}</div>',
            unsafe_allow_html=True)
        if row["near_threshold"]:
            st.caption("Review: similarity is close to a classification threshold.")

    evidence_df = pd.DataFrame(r["evidence"])
    st.download_button("Export evidence report (CSV)", evidence_df.to_csv(index=False), "resumelens_evidence.csv")

    st.subheader("Skills")
    chips = "".join(f'<span class="chip ok">{html.escape(s)}</span>' for s in r["satisfied_skill_groups"])
    chips += "".join(f'<span class="chip no">missing: {html.escape(s)}</span>' for s in r["missing_skill_groups"])
    st.markdown(chips or "No skills detected in the job description.", unsafe_allow_html=True)
    if r["extra"]:
        st.markdown("Additional skills: " + "".join(f'<span class="chip extra">{html.escape(s)}</span>'
                                                    for s in r["extra"]), unsafe_allow_html=True)
    st.caption("Explicit adjacent alternatives (such as PyTorch or TensorFlow) count as one skill criterion. A mention is not proof of proficiency.")

    st.subheader("Recruiter assistant: suggested interview questions")
    if r["questions"]:
        for question in r["questions"]:
            st.write("- " + question)
    else:
        st.write("No gaps found: focus the interview on depth and past impact.")

# ------------------------------------------------------------------ TAB 3: Transformer vs keywords
with tab3:
    st.subheader("Why a Transformer? Meaning vs matching words")
    st.caption("TF-IDF weights shared words. The Transformer compares contextual sentence embeddings.")
    if model is None:
        st.warning("Transformer unavailable. Both similarity values currently use TF-IDF; no semantic advantage is being measured.")
    s1, s2 = st.columns(2)
    sentence_a = s1.text_input("Sentence A", "Created web services that other teams can call.")
    sentence_b = s2.text_input("Sentence B", "Build REST APIs for other teams.")
    if sentence_a.strip() and sentence_b.strip():
        meaning = float(matcher.semantic_similarity([sentence_a], [sentence_b], model)[0, 0])
        words = float(matcher.keyword_similarity([sentence_a], [sentence_b])[0, 0])
        d1, d2 = st.columns(2)
        d1.metric("Keyword similarity (TF-IDF)", f"{words:.2f}")
        d2.metric("Meaning similarity (Transformer)" if model is not None else "Meaning similarity (fallback = keywords)",
                  f"{meaning:.2f}")

    st.subheader("Which resume sentence supports this requirement?")
    selected_requirement = st.selectbox("Job requirement to investigate", requirements)
    trace_candidate = st.selectbox("Resume to investigate", ranked, format_func=lambda n: label[n])
    if st.button("Compare evidence rankings"):
        source_text = resumes[trace_candidate]
        if blind:
            source_text = matcher.anonymize(source_text)
        trace = research.inspect_evidence(selected_requirement, source_text, model)
        st.dataframe(trace.round(5), hide_index=True, width="stretch")
        if model is not None:
            st.caption("Rank 1 is best. Tied sentences share their average rank. The fusion score adds 1 / (60 + rank) from each method. This experiment leaves the candidate score unchanged.")
        else:
            st.caption("Only TF-IDF is available in this session.")

    st.subheader("Candidate comparison")
    engine_label = "Transformer" if model is not None else "TF-IDF fallback"
    compare = pd.DataFrame({
        "Candidate": [label[n] for n in names],
        "Avg best-match similarity: keywords": [results[n]["avg_keyword"] for n in names],
        f"Avg best-match similarity: {engine_label}": [results[n]["avg_semantic"] for n in names],
    })
    compare["Rank by keywords"] = compare["Avg best-match similarity: keywords"].rank(ascending=False, method="min").astype(int)
    compare[f"Rank by {engine_label}"] = compare[f"Avg best-match similarity: {engine_label}"].rank(ascending=False, method="min").astype(int)
    st.dataframe(compare, hide_index=True, width="stretch")
    st.bar_chart(compare.set_index("Candidate")[["Avg best-match similarity: keywords",
                                                 f"Avg best-match similarity: {engine_label}"]])

    st.subheader("Requirement-level view")
    who = st.selectbox("Candidate ", ranked, format_func=lambda n: label[n], key="who")
    detail = pd.DataFrame([{"Requirement": f"R{i + 1}", "Keyword sim": row["keyword"],
                            f"{engine_label} sim": row["semantic"], "Status": row["status"],
                            "Found only by Transformer": model is not None and row["status"] != "Missing" and row["keyword"] < 0.10}
                           for i, row in enumerate(results[who]["evidence"])])
    st.dataframe(detail, hide_index=True, width="stretch")

# ------------------------------------------------------------------ Research lab
with lab:
    st.header("Research lab")
    st.markdown("Compare methods, measure ranking quality, and challenge the assumptions behind the score.")
    st.subheader("01 / Weight sensitivity and ablation")
    st.caption("At weight 0 only detected skills count; at weight 1 only requirement coverage counts. Crossings show where rank changes.")
    curve = research.sensitivity({label[n]: results[n] for n in ranked})
    st.line_chart(curve.pivot(index="Requirement weight", columns="Candidate", values="Score"))
    st.subheader("02 / Controlled perturbation experiment")
    st.caption("Test robustness to repeated content, unrelated text and contact masking. Uses fictional data only; this does not prove fairness.")
    experiment_candidate = st.selectbox("Fictional test resume", list(RESUMES), key="experiment_candidate")
    if st.button("Run robustness experiment"):
        with st.spinner("Comparing four text variants..."):
            stress = research.stress_test(requirements, set(jd_skills), RESUMES[experiment_candidate], model, strong, partial, weight)
        st.dataframe(stress, hide_index=True, width="stretch")
    st.subheader("03 / Retrieval benchmark")
    st.caption("Three fictional roles × five candidates = 15 author-labelled pairs. Results are exploratory, not evidence of generalization.")
    if st.button("Run benchmark"):
        with st.spinner("Evaluating ranking methods..."):
            st.session_state['benchmark_result'] = research.benchmark(model, strong, partial, weight)
            st.session_state['benchmark_settings'] = (strong, partial, weight, model is not None)
    if st.session_state.get('benchmark_settings') == (strong, partial, weight, model is not None):
        benchmark = st.session_state['benchmark_result']
        summary = benchmark.groupby("Method")[["Top-1", "NDCG@3", "Spearman"]].mean().round(3)
        st.dataframe(summary, width="stretch")
        st.bar_chart(summary[["Top-1", "NDCG@3"]])
        st.dataframe(benchmark.round(3), hide_index=True, width="stretch")
        st.download_button("Export benchmark results", benchmark.to_csv(index=False), "resumelens_benchmark.csv")
    st.markdown("**Metrics:** Top-1 measures whether the highest ranked candidate has the maximum relevance label. NDCG@3 rewards correct ordering of graded relevance in the first three positions. Spearman measures rank correlation.")
    st.subheader("04 / Paraphrase retrieval challenge")
    st.caption("Eight requirements, eight independently written evidence sentences. Can each engine retrieve the corresponding paraphrase without exact keyword overlap?")
    if st.button("Run paraphrase challenge"):
        with st.spinner("Retrieving paraphrases..."):
            challenge = research.paraphrase_benchmark(model)
        st.dataframe(challenge.groupby('Method')['Reciprocal rank'].mean().rename('Mean reciprocal rank').round(3))
        st.dataframe(challenge.round(3), hide_index=True, width="stretch")
        st.caption("MRR = mean of 1 / rank of the relevant sentence. Higher is better; tied scores receive average ranks.")

# ------------------------------------------------------------------ TAB 4: how it works
with tab4:
    st.markdown(f"""
### Problem
A recruiter may receive hundreds of resumes for one role. Keyword filters reject strong candidates who describe
the same skill in different words ("built web services" instead of "REST APIs") and reward resumes that simply
copy the job description.

### Method
1. **Parse**: the job description is split into *requirements*; each resume into *sentences*.
2. **Embed**: a pretrained sentence Transformer (`{matcher.MODEL_NAME}`) converts every sentence into a
   384-number vector; sentences with similar meaning get similar vectors.
3. **Match**: for each requirement the most similar resume sentence (cosine similarity) is its *evidence*.
   Similarity at or above the strong threshold = **Strong**, at or above the partial threshold = **Partial**, otherwise **Missing**.
4. **Score**: `score = w x requirement coverage + (1 - w) x skill coverage`; Strong counts 1, Partial 0.5, Missing 0.
    Skill coverage is the share of dictionary-based skill criteria satisfied. Explicit adjacent alternatives count once. Optional priority requirements count twice in requirement coverage.
5. **Explain**: the app shows the evidence sentence, skill gaps and interview questions, so every score can be checked by a human.
6. **Blind mode**: masks names and contact details before scoring.

### Limitations
- The thresholds are heuristics and can be adjusted in the sidebar; they are not learned from labelled hiring data.
    - The skill dictionary is finite and does not distinguish actual proficiency from mentions. Complex alternative expressions and negation may be misread. The model is English-focused and truncates very long sentences.
- Scores support, and must not replace, human decisions. Blind mode is a simple rule-based mask and does not remove every identifying detail.
- Scanned (image-only) PDFs are not supported.
""")
