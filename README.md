# iCARE / iHOPE: benchmarking LLMs for psychotherapy documentation

Code and data for the study of LLM-generated psychotherapy session notes in the iCARE format.

## Contents

| Path | What it is |
|---|---|
| `Data/train`, `Data/test` | iHOPE sessions. Each folder `<id>` holds the transcript (`<id>.csv`) and the reference note(s) in the iCARE format (`<id>_AIIMS_response.csv`). The split is fixed: 134 sessions (138 notes) for training and 40 sessions (41 notes) for testing. |
| `Data/train.xlsx`, `Data/test.xlsx` | The reference notes of each split in one sheet. `Train_Test_Builder.py` writes `train.xlsx` and `test.xlsx` to the working directory, where the baseline scripts read them. |
| `instructions.json` | The 17 section prompts, verbatim, in the order of the 17 sections of the reference notes. |
| `Baselines.py`, `Baselines_ClosedModels.py` | Inference for the open-source and the proprietary models. |
| `Outputs/` | Raw outputs of all 11 models in the zero-shot and one-shot settings on the test set. `Outputs/HumanEval/` holds the one-shot outputs of GPT-4o-mini, Gemini Pro and Mistral for all sessions, which were used for the expert evaluation. |
| `Scores.py` | Scoring script (BLEU, METEOR, ROUGE-L, BERTScore, BLEURT, InfoLM). |
| `scores/` | Section-level scores. `scores_corrected.xlsx` uses the corrected rule for empty outputs; `scores_submitted_rule.xlsx` reproduces the rule of the first submission; `scores_first_submission.xlsx` and `scores_full_data_first_submission.xlsx` are the original files. |
| `ratings/TRACE_ratings.csv` | Rating-level data of the expert evaluation (one row per evaluator and session; evaluators are coded E01 to E24). |
| `analysis/trace_analysis.py` | Statistics of the expert evaluation (Table 4; Friedman and Nemenyi tests; Krippendorff alpha). |
| `analysis/figures.py` | Figures 2 and 3. |

## Prompt template

Every section of a note is generated separately. The prompt is

```
You're a helpful mental health assistant and follow the given instructions carefully. <instruction for the section> If no information is available, write 'Nil' only. ###Dialog###: <transcript> ###Summary Response###:
```

In the one-shot setting, one example (`###Dialog###: <example transcript> ###Summary Response###: <reference entry>`) taken from the training set precedes the transcript. Turns are marked `#Therapist#:` and `#Patient#:`.

## Setup

```sh
pip install -r requirements.txt
```

## Reproducing the results

```sh
python3 Train_Test_Builder.py                         # writes train.xlsx and test.xlsx
python3 Baselines.py <model> <zeroshot|oneshot>       # Llama3, Llama3_1, Mentallama, Mistral, Phi3, Orca2, Vicuna, Zephyr, Gemma
python3 Baselines_ClosedModels.py <model> <zeroshot|oneshot>   # GeminiPro, GPT4omini (set your own API keys)
python3 Scores.py Outputs scores                      # section-level scores
python3 analysis/trace_analysis.py ratings/TRACE_ratings.csv
python3 analysis/figures.py scores/scores_corrected.xlsx figures
```

## Scoring of empty outputs

Some open-source models returned no text for some sections. In the first submission these blank outputs were replaced by "Nil" before scoring, so they counted as correct whenever the reference entry was "Nil". In the corrected scores a blank or white-space-only output is a failed generation: it scores 0 on METEOR and ROUGE-L, enters corpus BLEU as an empty string, and receives the least favourable value observed among non-empty outputs on BERTScore, BLEURT and InfoLM. BERTScore and InfoLM depend on library versions; the released scores were computed with the versions pinned in `requirements.txt`.

## Privacy and terms of use

The sessions are role-plays and teaching demonstrations taken from public videos (HOPE dataset); the names in the transcripts are those of role-played characters. Names and email addresses of annotators and evaluators have been replaced by codes. Model outputs are released as generated and may contain invented personal details (for example, phone numbers or email addresses that do not appear in the transcripts). The data are released for non-commercial research use. Please contact the authors if you are a rights holder and want a transcript removed.
