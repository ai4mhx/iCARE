"""Score all model outputs against the reference notes (BLEU, METEOR, ROUGE-L, BERTScore, BLEURT, InfoLM).

Usage: python Scores.py [Outputs] [scores]

Rule (corrected): an output that is blank or consists of white space only is a
failed generation. It receives 0 on METEOR and ROUGE-L, enters corpus BLEU as an
empty string, and receives the least favourable value observed among all
non-empty outputs on BERTScore and BLEURT (minimum) and on InfoLM (maximum).

BERTScore and InfoLM values depend on library versions; use the versions pinned
in requirements.txt (transformers 4.43.3, bert-score 0.3.13, torchmetrics 1.4.1).

Rule (as submitted): blank outputs were replaced by "Nil" before scoring.
Both are written so that the change can be audited.
"""
import glob, os, sys, re, pickle
import numpy as np, pandas as pd

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "Outputs"   # folder with *_doctors_prompts_{zeroshot,oneshot}.xlsx
RES_DIR = sys.argv[2] if len(sys.argv) > 2 else "scores"    # where results are written
os.makedirs(RES_DIR, exist_ok=True)

files = sorted(glob.glob(os.path.join(OUT_DIR, "*.xlsx")))
rows = []
for f in files:
    df = pd.read_excel(f)
    cols = list(df.columns[1:]); k = len(cols) // 2
    for i in range(k):
        ref = df[cols[i]].fillna("Nil").astype(str)
        raw = df[cols[k + i]]
        for n in range(len(df)):
            p = raw.iloc[n]
            blank = pd.isna(p)
            txt = "Nil" if blank else str(p)
            rows.append(dict(model=os.path.basename(f), feature=cols[i], sec=i, row=n, ref=ref.iloc[n],
                             pred=txt, blank=bool(blank), emp=bool(blank or txt.strip() == "")))
D = pd.DataFrame(rows)
print("items", len(D), "blank", D.blank.sum(), "empty", D.emp.sum(), flush=True)

pairs = D[["ref", "pred"]].drop_duplicates().reset_index(drop=True)
print("unique pairs", len(pairs), flush=True)
R, P = pairs.ref.tolist(), pairs.pred.tolist()
cache = os.path.join(RES_DIR, "pair_scores.pkl")
sc = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}

def save(): pickle.dump(sc, open(cache, "wb"))

if "rougel" not in sc:
    from rouge_score import rouge_scorer
    rs = rouge_scorer.RougeScorer(["rougeL"])
    sc["rougel"] = [rs.score(r, p)["rougeL"].fmeasure for r, p in zip(R, P)]; save(); print("rouge done", flush=True)

if "meteor" not in sc:
    import nltk
    for pkg in ["punkt_tab", "wordnet", "omw-1.4"]: nltk.download(pkg, quiet=True)
    from nltk.translate import meteor_score
    from nltk import word_tokenize
    sc["meteor"] = [meteor_score.single_meteor_score(word_tokenize(r), word_tokenize(p), alpha=0.9, beta=3, gamma=0.5)
                    for r, p in zip(R, P)]; save(); print("meteor done", flush=True)

if "bertscore" not in sc:
    import bert_score
    ok = [i for i, p in enumerate(P) if p.strip()]
    _, _, f1 = bert_score.score([P[i] for i in ok], [R[i] for i in ok], model_type="roberta-large", lang="en",
                                batch_size=32, verbose=False)
    v = np.zeros(len(P)); v[ok] = f1.numpy(); sc["bertscore"] = v.tolist(); save(); print("bertscore done", flush=True)

if "infolm" not in sc:
    import torch
    from torchmetrics.text.infolm import InfoLM
    v = np.full(len(P), np.nan)
    ok = [i for i, p in enumerate(P) if p.strip()]
    B = 256
    for s in range(0, len(ok), B):
        idx = ok[s:s + B]
        m = InfoLM("google/bert_uncased_L-2_H-128_A-2", information_measure="fisher_rao_distance", idf=False,
                   return_sentence_level_score=True, verbose=False)
        _, sent = m([P[i] for i in idx], [R[i] for i in idx])
        v[idx] = sent.detach().cpu().numpy()
    sc["infolm"] = v.tolist(); save(); print("infolm done", flush=True)

if "bleurt" not in sc:
    from evaluate import load
    bl = load("bleurt")
    v = np.full(len(P), np.nan)
    ok = [i for i, p in enumerate(P) if p.strip()]
    B = 64
    for s in range(0, len(ok), B):
        idx = ok[s:s + B]
        v[idx] = bl.compute(predictions=[P[i] for i in idx], references=[R[i] for i in idx])["scores"]
        if s % (B * 20) == 0: print("bleurt", s, len(ok), flush=True)
    sc["bleurt"] = v.tolist(); save(); print("bleurt done", flush=True)

for m in ["rougel", "meteor", "bertscore", "infolm", "bleurt"]:
    pairs[m] = sc[m]
D = D.merge(pairs, on=["ref", "pred"], how="left")
D.to_pickle(os.path.join(RES_DIR, "items_submitted_rule.pkl"))

# ---- corrected rule
nonempty = D[~D.emp]
WORST = dict(rougel=0.0, meteor=0.0, bertscore=float(nonempty.bertscore.min()), bleurt=float(nonempty.bleurt.min()),
             infolm=float(nonempty.infolm.max()))
print("worst values", WORST, flush=True)
C = D.copy()
for m, w in WORST.items():
    C.loc[C.emp, m] = w
C.to_pickle(os.path.join(RES_DIR, "items_corrected.pkl"))

from evaluate import load
bleu = load("bleu")
def corpus_bleu(preds, refs):
    if sum(len(p.split()) for p in preds) == 0: return 0.0
    try: return bleu.compute(predictions=list(preds), references=list(refs))["bleu"]
    except ZeroDivisionError: return 0.0

def table(T, empty_as_blank):
    out = []
    for (mod, sec, feat), g in T.groupby(["model", "sec", "feature"], sort=False):
        preds = [("" if (e and empty_as_blank) else p) for p, e in zip(g.pred, g.emp)]
        out.append(dict(model=mod, feature=feat, bleu=corpus_bleu(preds, g.ref), meteor=g.meteor.mean(), rougel=g.rougel.mean(),
                        bertscore=g.bertscore.mean(), bleuert=g.bleurt.mean(), infolm=g.infolm.mean(),
                        n=len(g), empty_outputs=int(g.emp.sum())))
    return pd.DataFrame(out)

sub = table(D, False); cor = table(C, True)
sub.to_excel(os.path.join(RES_DIR, "scores_submitted_rule.xlsx"), index=False)
cor.to_excel(os.path.join(RES_DIR, "scores_corrected.xlsx"), index=False)
pickle.dump(WORST, open(os.path.join(RES_DIR, "worst.pkl"), "wb"))
print("written", flush=True)
