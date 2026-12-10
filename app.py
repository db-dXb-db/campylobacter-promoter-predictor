import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier

st.set_page_config(page_title="Campylobacter jejuni Promoter Predictor", page_icon="🧬", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Physicochemical tables (identical to training pipeline)
DPCP_MAP = {
    'AA': [0.26, 0.00, 0.00, 0.36, 0.00, 0.85], 'AC': [0.68, 0.25, 0.88, 0.31, 0.35, 0.56],
    'AG': [0.58, 0.53, 0.44, 0.47, 0.35, 0.36], 'AT': [0.58, 0.00, 0.00, 0.21, 0.00, 0.48],
    'CA': [0.89, 0.86, 0.56, 0.72, 0.12, 0.72], 'CC': [0.47, 0.50, 0.56, 0.47, 0.06, 0.59],
    'CG': [0.68, 0.89, 0.00, 0.68, 0.00, 0.41], 'CT': [0.58, 0.53, 0.44, 0.47, 0.35, 0.36],
    'GA': [0.53, 0.36, 0.76, 0.53, 0.35, 0.79], 'GC': [0.74, 0.36, 0.00, 0.58, 0.00, 1.00],
    'GG': [0.47, 0.50, 0.56, 0.47, 0.06, 0.59], 'GT': [0.68, 0.25, 0.88, 0.31, 0.35, 0.56],
    'TA': [0.74, 0.10, 0.00, 1.00, 0.00, 0.90], 'TC': [0.53, 0.36, 0.76, 0.53, 0.35, 0.79],
    'TG': [0.89, 0.86, 0.56, 0.72, 0.12, 0.72], 'TT': [0.26, 0.00, 0.00, 0.36, 0.00, 0.85],
}
EIIP_MAP = {'A': 0.1260, 'C': 0.1340, 'G': 0.0806, 'T': 0.1335}
FEATURE_KEYS = ['gc', '3mer', 'motifs', 'zones', 'physchem', 'pos_ohe']


def extract_625_features(seqs, fit_objs=None):
    if fit_objs is None:
        fit_objs = {
            'vec_3mer': CountVectorizer(analyzer='char', ngram_range=(1, 3)),
            'vec_z1': CountVectorizer(analyzer='char', ngram_range=(1, 3)),
            'vec_z2': CountVectorizer(analyzer='char', ngram_range=(1, 3)),
            'vec_z3': CountVectorizer(analyzer='char', ngram_range=(1, 2)),
        }
        X_3mer = fit_objs['vec_3mer'].fit_transform(seqs).toarray()
        X_z1 = fit_objs['vec_z1'].fit_transform([s[:35] for s in seqs]).toarray()
        X_z2 = fit_objs['vec_z2'].fit_transform([s[35:70] for s in seqs]).toarray()
        X_z3 = fit_objs['vec_z3'].fit_transform([s[70:] for s in seqs]).toarray()
    else:
        X_3mer = fit_objs['vec_3mer'].transform(seqs).toarray()
        X_z1 = fit_objs['vec_z1'].transform([s[:35] for s in seqs]).toarray()
        X_z2 = fit_objs['vec_z2'].transform([s[35:70] for s in seqs]).toarray()
        X_z3 = fit_objs['vec_z3'].transform([s[70:] for s in seqs]).toarray()

    gc_list, motif_list, physchem_list, pos_list = [], [], [], []
    for s in seqs:
        arr = np.array(list(s))
        gc_total = (np.sum(arr == 'G') + np.sum(arr == 'C')) / 81.0
        gc_list.append([gc_total])

        at_core = (np.sum(arr[40:75] == 'A') + np.sum(arr[40:75] == 'T')) / 35.0
        m10 = sum(s[45:78].count(m) for m in ['TATA', 'TAAA', 'TATT', 'TAAT', 'ATAA', 'TTAA'])
        tg_ext = s[42:58].count('TG')
        m35 = sum(s[25:55].count(m) for m in ['TTGA', 'TGAC', 'TTAA', 'TTTT', 'AAAA'])
        win_gc = [(np.sum(arr[i:i + 9] == 'G') + np.sum(arr[i:i + 9] == 'C')) / 9.0 for i in range(0, 81, 9)]
        motif_list.append([at_core, m10, tg_ext, m35] + win_gc)

        eiip_vals = [EIIP_MAP[ch] for ch in s]
        eiip_stats = [np.mean(eiip_vals), np.mean(eiip_vals[40:75]), np.std(eiip_vals[40:75])]
        dpcp_all = np.mean([DPCP_MAP[s[i:i + 2]] for i in range(80)], axis=0).tolist()
        dpcp_core = np.mean([DPCP_MAP[s[i:i + 2]] for i in range(40, 74)], axis=0).tolist()
        physchem_list.append(eiip_stats + dpcp_all + dpcp_core)

        ohe = []
        for ch in s:
            ohe.extend([1 if ch == b else 0 for b in 'ACGT'])
        pos_list.append(ohe)

    blocks = {
        'gc': np.array(gc_list, dtype=np.float32),
        '3mer': X_3mer.astype(np.float32),
        'motifs': np.array(motif_list, dtype=np.float32),
        'zones': np.hstack([X_z1, X_z2, X_z3]).astype(np.float32),
        'physchem': np.array(physchem_list, dtype=np.float32),
        'pos_ohe': np.array(pos_list, dtype=np.float32),
    }
    return np.hstack([blocks[k] for k in FEATURE_KEYS]), fit_objs


@st.cache_resource
def load_bundle():
    local_path = os.path.join(BASE_DIR, "model_local.joblib")
    colab_path = os.path.join(BASE_DIR, "model.joblib")

    if os.path.exists(local_path):
        return joblib.load(local_path)

    try:
        return joblib.load(colab_path)
    except Exception:
        # Auto-rebuild compatible model locally in ~2s if sklearn version differs from Colab
        train_raw = pd.read_csv(os.path.join(BASE_DIR, "6_train.csv"))
        label_counts = train_raw.groupby("text")["label"].nunique()
        train_clean = train_raw[~train_raw["text"].isin(label_counts[label_counts > 1].index)].reset_index(drop=True)

        X_tr, fit_objs = extract_625_features(train_clean["text"].tolist())
        clf = HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=250,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X_tr, train_clean["label"].values)
        bundle_data = {"model": clf, "fit_objs": fit_objs, "feature_keys": FEATURE_KEYS}
        joblib.dump(bundle_data, local_path)
        return bundle_data


bundle = load_bundle()
model = bundle["model"]
fit_objs = bundle["fit_objs"]


def analyze_single_window(seq: str):
    X, _ = extract_625_features([seq], fit_objs=fit_objs)
    prob = float(model.predict_proba(X)[0, 1])
    arr = np.array(list(seq))
    return {
        "prob": prob,
        "gc_total": float((np.sum(arr == 'G') + np.sum(arr == 'C')) / 81.0) * 100,
        "at_core": float((np.sum(arr[40:75] == 'A') + np.sum(arr[40:75] == 'T')) / 35.0) * 100,
        "tata_score": sum(seq[45:78].count(m) for m in ['TATA', 'TAAA', 'TATT', 'TAAT', 'ATAA', 'TTAA']),
        "box35_score": sum(seq[25:55].count(m) for m in ['TTGA', 'TGAC', 'TTAA', 'TTTT', 'AAAA']),
        "tg_ext": seq[42:58].count('TG'),
        "win_gc": [round(float((np.sum(arr[i:i + 9] == 'G') + np.sum(arr[i:i + 9] == 'C')) / 9.0) * 100, 1) for i in range(0, 81, 9)],
        "counts": {b: int(np.sum(arr == b)) for b in "ACGT"}
    }


# --- UI ---
st.title("🧬 Bacterial Promoter Predictor (Campylobacter jejuni 81-176)")
st.caption("Model: Tuned HistGradientBoosting · 625 Engineered Features · Hold-Out Test PR-AUC: 0.9266 | MCC: 0.7770")

SAMPLE_PROMOTER = "TTCATCATTGGCAAAAGATAAATTACAAGATAATTTTGATTTTTTATAGTATTCTTTCTTATCTAAAAGACTACGATCGCT"
SAMPLE_NON_PROMOTER = "TTAATGGATGAGGAAAAAGCAAAAATTCTTGGAGAAAGCGGTATAAAAAGTGTCAATATCCGCACTCCTATTACCTGCAAA"
SAMPLE_LONG_CONTIG = (
    "GCGCATGCATCGATCGATCGTAGCTAGCTAGCATCGATCGATCGATCGATC"
    + SAMPLE_PROMOTER
    + "CGTAGCTAGCTAGCATCGATCGATCGATCGTAGCTAGCTAGCATCGATCGATCGATCGATCGATCGAT"
)

if "dna_input" not in st.session_state:
    st.session_state.dna_input = SAMPLE_PROMOTER

c1, c2, c3 = st.columns(3)
with c1:
    if st.button("📥 Load True Promoter (81 bp)"):
        st.session_state.dna_input = SAMPLE_PROMOTER
with c2:
    if st.button("📥 Load Non-Promoter (81 bp)"):
        st.session_state.dna_input = SAMPLE_NON_PROMOTER
with c3:
    if st.button("🧬 Load Long DNA Contig (200 bp)"):
        st.session_state.dna_input = SAMPLE_LONG_CONTIG

raw_seq = st.text_area(
    "Enter DNA Sequence (81 bp for exact TSS analysis, or > 81 bp for sliding-window genome scan):",
    value=st.session_state.dna_input,
    height=100
)

seq = "".join(raw_seq.split()).upper()
st.caption(f"Current length: **{len(seq)} bp**")

if st.button("🔍 Analyze Sequence", type="primary"):
    invalid_chars = set(seq) - {"A", "C", "G", "T"}
    if len(seq) < 81:
        st.error(f"Sequence too short ({len(seq)} bp). Minimum required length is 81 bp.")
    elif invalid_chars:
        st.error(f"Invalid characters: {', '.join(sorted(invalid_chars))}. Only A, C, G, T are allowed.")
    elif len(seq) == 81:
        res = analyze_single_window(seq)
        pct = res["prob"] * 100
        st.divider()
        left, right = st.columns([1.2, 1])

        with left:
            if res["prob"] >= 0.50:
                st.success(f"### ✅ PROMOTER DETECTED — Probability: {pct:.1f}%")
            else:
                st.warning(f"### ❌ NON-PROMOTER — Promoter Probability: {pct:.1f}%")

            st.progress(min(max(res["prob"], 0.0), 1.0))

            m1, m2, m3 = st.columns(3)
            m1.metric("Overall GC Content", f"{res['gc_total']:.1f}%")
            m2.metric("Core AT-Richness", f"{res['at_core']:.1f}%")
            m3.metric("-10 / TATA Motifs", f"{res['tata_score']}")

            m4, m5, m6 = st.columns(3)
            m4.metric("-35 Box Motifs", f"{res['box35_score']}")
            m5.metric("Extended TG Signals", f"{res['tg_ext']}")
            m6.metric("A / T / G / C", f"{res['counts']['A']}/{res['counts']['T']}/{res['counts']['G']}/{res['counts']['C']}")

        with right:
            st.subheader("Regional GC Profile (9 Windows)")
            chart_df = pd.DataFrame({
                "Position (bp)": [f"{i * 9 + 1}-{(i + 1) * 9}" for i in range(9)],
                "GC (%)": res["win_gc"]
            }).set_index("Position (bp)")
            st.bar_chart(chart_df)
            st.caption("True promoters typically show a sharp GC drop (AT spike) around the -35 and -10 regions (positions 36–72 bp).")
    else:
        step = 5
        windows, coords = [], []
        for start in range(0, len(seq) - 81 + 1, step):
            windows.append(seq[start:start + 81])
            coords.append((start + 1, start + 81))

        X_win, _ = extract_625_features(windows, fit_objs=fit_objs)
        probs = model.predict_proba(X_win)[:, 1]

        scan_df = pd.DataFrame({
            "Start (bp)": [c[0] for c in coords],
            "End (bp)": [c[1] for c in coords],
            "Promoter Prob (%)": np.round(probs * 100, 2),
            "Status": ["✅ PROMOTER" if p >= 0.50 else "Non-promoter" for p in probs],
        })

        st.divider()
        best_row = scan_df.loc[scan_df["Promoter Prob (%)"].idxmax()]
        if best_row["Promoter Prob (%)"] >= 50.0:
            st.success(f"### 🎯 Peak Promoter Candidate at {int(best_row['Start (bp)'])}–{int(best_row['End (bp)'])} bp ({best_row['Promoter Prob (%)']:.1f}%)")
        else:
            st.info(f"### No promoter windows above 50% threshold (Max score: {best_row['Promoter Prob (%)']:.1f}%)")

        st.line_chart(scan_df.set_index("Start (bp)")["Promoter Prob (%)"])
        st.dataframe(scan_df.sort_values("Promoter Prob (%)", ascending=False).head(10), use_container_width=True)