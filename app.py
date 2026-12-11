import io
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


def parse_uploaded_file(filename: str, content_bytes: bytes):
    """Parse CSV, FASTA (.fasta/.fa/.fna), or plain TXT files into (id, sequence) pairs."""
    text = content_bytes.decode("utf-8", errors="ignore").strip()
    records = []

    if filename.lower().endswith(".csv"):
        df = pd.read_csv(io.StringIO(text))
        seq_col = None
        for cand in ["text", "sequence", "seq", "dna"]:
            for col in df.columns:
                if col.strip().lower() == cand:
                    seq_col = col
                    break
            if seq_col:
                break
        if seq_col is None:
            seq_col = df.columns[0]

        id_col = None
        for cand in ["id", "name", "header", "gene"]:
            for col in df.columns:
                if col.strip().lower() == cand and col != seq_col:
                    id_col = col
                    break
            if id_col:
                break

        for idx, row in df.iterrows():
            seq_val = "".join(str(row[seq_col]).split()).upper()
            rec_id = str(row[id_col]) if id_col else f"Seq_{idx + 1}"
            if seq_val and seq_val != "NAN":
                records.append((rec_id, seq_val))

    elif text.startswith(">") or filename.lower().endswith((".fasta", ".fa", ".fna")):
        curr_id, curr_seq = None, []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if curr_id is not None:
                    records.append((curr_id, "".join(curr_seq).upper()))
                curr_id = line[1:].strip() or f"Seq_{len(records) + 1}"
                curr_seq = []
            else:
                curr_seq.append("".join(line.split()))
        if curr_id is not None:
            records.append((curr_id, "".join(curr_seq).upper()))

    else:
        for idx, line in enumerate(text.splitlines()):
            clean = "".join(line.split()).upper()
            if clean and not clean.startswith("#"):
                records.append((f"Seq_{idx + 1}", clean))

    return records


def predict_batch(records, threshold: float = 0.50, step: int = 5):
    """Run fast vectorized prediction across a list of (id, sequence) pairs."""
    exact_idx, exact_seqs = [], []
    long_windows, long_map = [], []
    invalid_rows = []

    for i, (rec_id, seq) in enumerate(records):
        if len(seq) < 81 or (set(seq) - {"A", "C", "G", "T"}):
            invalid_rows.append((i, rec_id, seq))
        elif len(seq) == 81:
            exact_idx.append(i)
            exact_seqs.append(seq)
        else:
            for start in range(0, len(seq) - 81 + 1, step):
                long_windows.append(seq[start:start + 81])
                long_map.append((i, start + 1, start + 81))

    results = [None] * len(records)

    for i, rec_id, seq in invalid_rows:
        reason = "Too short (<81 bp)" if len(seq) < 81 else "Invalid chars (non-ACGT)"
        results[i] = {
            "ID": rec_id,
            "Length (bp)": len(seq),
            "GC (%)": None,
            "Promoter Prob (%)": None,
            "Best Window": "-",
            "Prediction": f"⚠️ Skipped ({reason})",
            "Sequence": seq[:40] + ("..." if len(seq) > 40 else "")
        }

    if exact_seqs:
        X_exact, _ = extract_625_features(exact_seqs, fit_objs=fit_objs)
        probs_exact = model.predict_proba(X_exact)[:, 1]
        for idx_pos, orig_i in enumerate(exact_idx):
            rec_id, seq = records[orig_i]
            p = float(probs_exact[idx_pos])
            gc = (seq.count("G") + seq.count("C")) / len(seq) * 100
            results[orig_i] = {
                "ID": rec_id,
                "Length (bp)": 81,
                "GC (%)": round(gc, 1),
                "Promoter Prob (%)": round(p * 100, 2),
                "Best Window": "1–81 bp",
                "Prediction": "✅ PROMOTER" if p >= threshold else "Non-promoter",
                "Sequence": seq
            }

    if long_windows:
        X_long, _ = extract_625_features(long_windows, fit_objs=fit_objs)
        probs_long = model.predict_proba(X_long)[:, 1]
        best_per_seq = {}
        for w_idx, (orig_i, s_bp, e_bp) in enumerate(long_map):
            p = float(probs_long[w_idx])
            if orig_i not in best_per_seq or p > best_per_seq[orig_i][0]:
                best_per_seq[orig_i] = (p, s_bp, e_bp)

        for orig_i, (best_p, s_bp, e_bp) in best_per_seq.items():
            rec_id, seq = records[orig_i]
            gc = (seq.count("G") + seq.count("C")) / len(seq) * 100
            results[orig_i] = {
                "ID": rec_id,
                "Length (bp)": len(seq),
                "GC (%)": round(gc, 1),
                "Promoter Prob (%)": round(best_p * 100, 2),
                "Best Window": f"{s_bp}–{e_bp} bp",
                "Prediction": "✅ PROMOTER" if best_p >= threshold else "Non-promoter",
                "Sequence": seq[:40] + "..."
            }

    return pd.DataFrame(results)


# --- UI ---
st.title("🧬 Bacterial Promoter Predictor (Campylobacter jejuni 81-176)")
st.caption("Model: Tuned HistGradientBoosting · 625 Engineered Features · Hold-Out Test PR-AUC: 0.9266 | MCC: 0.7770")

tab_single, tab_batch = st.tabs(["🔬 Single Sequence / Contig Scan", "📂 Batch File Upload (CSV / FASTA / TXT)"])

# === TAB 1: SINGLE SEQUENCE ===
with tab_single:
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

# === TAB 2: BATCH FILE UPLOAD ===
with tab_batch:
    st.subheader("Upload a File with Multiple DNA Sequences")
    st.markdown(
        "Supported formats: **`.csv`** (with a `text` or `sequence` column, like `6_test.csv`), "
        "**`.fasta` / `.fa`**, or plain **`.txt`** (one DNA sequence per line)."
    )

    col_up, col_thr = st.columns([2, 1])
    with col_up:
        uploaded_file = st.file_uploader("Choose a DNA file", type=["csv", "fasta", "fa", "fna", "txt"])
    with col_thr:
        batch_thr = st.slider("Classification Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

    if uploaded_file is not None:
        records = parse_uploaded_file(uploaded_file.name, uploaded_file.getvalue())
        if not records:
            st.error("No valid DNA sequences found in the uploaded file.")
        else:
            with st.spinner(f"Analyzing {len(records)} DNA sequences..."):
                batch_df = predict_batch(records, threshold=batch_thr)

            valid_mask = batch_df["Promoter Prob (%)"].notna()
            n_valid = int(valid_mask.sum())
            n_promoters = int((batch_df["Prediction"] == "✅ PROMOTER").sum())
            mean_prob = float(batch_df.loc[valid_mask, "Promoter Prob (%)"].mean()) if n_valid > 0 else 0.0

            st.divider()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Sequences", len(records))
            k2.metric("Promoters Detected", f"{n_promoters} ({(n_promoters / max(n_valid, 1) * 100):.1f}%)")
            k3.metric("Non-Promoters", n_valid - n_promoters)
            k4.metric("Avg. Promoter Score", f"{mean_prob:.1f}%")

            st.dataframe(batch_df, use_container_width=True, height=380)

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Full Predictions (CSV)",
                data=csv_out,
                file_name=f"predictions_{os.path.splitext(uploaded_file.name)[0]}.csv",
                mime="text/csv",
                type="primary"
            )
