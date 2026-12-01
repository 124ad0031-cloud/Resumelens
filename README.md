# ResumeLens 2.0: Explainable NLP Evidence Retrieval Lab

An academic research prototype for comparing sentence embeddings, TF-IDF and skill criteria. It exposes evidence and uncertainty instead of treating a score as a hiring decision.

## What's new in 2.0

- Three switchable fictional jobs and five candidates, with PDF/TXT uploads.
- Inspect retrieved sentences, alternative skill criteria, evidence margins and near-threshold warnings; export evidence as CSV.
- Explicit requirement prioritization and a weight-sensitivity chart for transparent scoring tradeoffs.
- Research Lab: graded ranking benchmark (Top-1, NDCG@3, Spearman), controlled perturbation experiments, and an eight-pair paraphrase retrieval challenge (MRR).
- Session-only analysis, masked demo previews, duplicate-resume-line handling and explicit fallback labels.

## Run the live demonstration

From PowerShell in this folder, using the existing environment:

```powershell
.\venv\Scripts\python.exe -m unittest test_research -v
.\venv\Scripts\python.exe -m streamlit run app.py
```

For offline demonstration after the model has been cached:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\venv\Scripts\python.exe -m streamlit run app.py
```

### Professor demo (5 minutes)

1. Select the NLP Engineer role; explain the distinction between term overlap and contextual embedding similarity.
2. Inspect evidence for a candidate, including near-threshold warnings and explicit OR alternatives.
3. In NLP comparison, show a paraphrase with low lexical similarity but stronger semantic similarity.
4. In Research Lab, run the paraphrase challenge and show MRR; then show the ranking benchmark and sensitivity chart.
5. Explain why the ranking benchmark is limited: author-written examples, small sample, no real-world validation, and language-model similarity is not proof of qualifications. Demonstrate the contact-masking experiment.

### Verified example finding

On the eight author-written paraphrase pairs, the cached MiniLM model produced MRR **1.000**, versus **0.214** for TF-IDF. This demonstrates semantic retrieval on this small curated challenge only. In contrast, the separate resume-ranking task can favor a related but different specialization; do not claim that the hybrid algorithm necessarily improves all rankings. Run the benchmark for current scores and parameters.

`research.py` contains the experimental metrics; `test_research.py` contains offline regression tests. The existing `evaluate.py` provides the original benchmark CLI.

---

Ranks candidates against a job description **by meaning**, using a pretrained sentence Transformer
(all-MiniLM-L6-v2), and shows the evidence behind every score.

## Folder
```
resumelens/
├── app.py          # Streamlit interface
├── matcher.py      # ALL NLP logic (read this to understand the project)
├── skills.py       # skill dictionary
├── samples.py      # demo job description + 4 fictional candidates
├── test_core.py    # self-check, run it tonight
├── eval_data.py    # 3 jobs x 5 labelled resumes (for the report)
├── evaluate.py     # keyword vs Transformer vs hybrid: Top-1 and Spearman
├── demo_files/     # job_description.txt + 5 resume PDFs (for the live upload demo)
├── requirements.txt
```

## Install and run (Python 3.9+, no GPU)
```
cd resumelens
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python test_core.py
python evaluate.py             
streamlit run app.py
```
* **First run needs internet** to download the model (about 90 MB). Do this TONIGHT. Afterwards it works offline.
* If the model cannot load, the app does NOT crash: it shows a red banner and uses a keyword (TF-IDF) fallback.
  Do not demo in fallback mode; fix the download first.
* Offline backup copy:
  `python -c "from huggingface_hub import snapshot_download as s; s('sentence-transformers/all-MiniLM-L6-v2', local_dir='minilm-local')"`
  then run with `RESUMELENS_MODEL=minilm-local` (Windows: `set RESUMELENS_MODEL=minilm-local`).

## Using it
1. Demo data is loaded by default. Look at the **Ranking dashboard**.
2. **Candidate deep-dive**: evidence sentence for every requirement.
3. **Transformer vs keywords**: type two sentences and compare both methods.
4. Switch the sidebar to **Upload my own** and upload `demo_files/job_description.txt` (JD box) and PDFs from `demo_files/`
   (try `Meera_Iyer.pdf`, which is not in the built-in demo).
5. Turn on **Blind screening**.

## IMPORTANT before execution
Run `python test_core.py` and read the printed ranking. The thresholds (0.50 strong / 0.35 partial) are sensible
defaults for this model but were NOT calibrated on the real weights. If something looks off, adjust the sliders in
the sidebar and decide which values you will use, then write them in your report.
