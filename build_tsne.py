#!/usr/bin/env python3
"""
Genera data.js + thumbs/ + img/ per la mappa t-SNE 3D.

Uso:
    python build_tsne.py --images 01_immagini_ --csv 02_database_/database_immagini.csv

Dipendenze: numpy pandas pillow opencv-python scikit-learn
Parametri utili: --perplexity, --seed
Si rilancia ogni volta che aggiungi/modifichi immagini o righe del CSV.
"""
import argparse, json, os, re
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--images", default="01_immagini_")
ap.add_argument("--csv", default="02_database_/database_immagini.csv")
ap.add_argument("--out", default=".")
ap.add_argument("--perplexity", type=float, default=10)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

df = pd.read_csv(a.csv)
df["category"] = df["category"].str.strip().str.lower()
df["notes"] = df["notes"].fillna("")
# toglie i segnaposto "Autore: ..... Link: ....." dalle note
df["notes"] = df["notes"].apply(lambda s: re.sub(r"\s*Autore:\s*\.*\s*Link:\s*\.*\s*", "", s).strip())

# ---- risolve i nomi file (tollera IMG_007 vs IMG_0007, jpg/jpeg) ----
on_disk = {os.path.splitext(f)[0].lower(): f for f in os.listdir(a.images)}
def resolve(row):
    if row.filename in os.listdir(a.images): return row.filename
    return on_disk.get(row.id.lower())
df["file"] = df.apply(resolve, axis=1)
miss = df[df.file.isna()]
if len(miss): print("ATTENZIONE file non trovati:", miss.id.tolist()); df = df.dropna(subset=["file"])
df = df.reset_index(drop=True)

os.makedirs(f"{a.out}/thumbs", exist_ok=True); os.makedirs(f"{a.out}/img", exist_ok=True)

# ---- feature visive ----
def visual_features(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((256, 256))
    bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    # 1) istogramma colore HSV (tinta pesata per saturazione)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    h = np.sqrt(h / h.sum())
    # 2) composizione: colore medio LAB su griglia 4x4
    g = cv2.resize(lab, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32).flatten() / 255
    # 3) texture/bordi: istogramma orientamenti del gradiente (HOG globale)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy)
    ho, _ = np.histogram(ang, bins=12, range=(0, 2*np.pi), weights=mag); ho = ho / (ho.sum() + 1e-9)
    stats = np.array([mag.mean()/255, gray.std()/255, hsv[..., 1].mean()/255, hsv[..., 2].mean()/255])
    return np.concatenate([h * 1.5, g, ho, stats * 2])

X_vis = np.array([visual_features(f"{a.images}/{f}") for f in df.file])
X_vis = StandardScaler().fit_transform(X_vis)

# ---- feature testuali (soggetto + note) ----
txt = (df.subject + ". " + df.notes).tolist()
tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
X_txt = tf.fit_transform(txt).toarray()

def tsne3(X, name):
    X = PCA(n_components=min(30, len(X)-1), random_state=a.seed).fit_transform(X)
    Y = TSNE(n_components=3, perplexity=min(a.perplexity, (len(X)-1)/3), init="pca",
             learning_rate="auto", random_state=a.seed, max_iter=2000).fit_transform(X)
    Y = (Y - Y.mean(0)); Y = Y / np.abs(Y).max()      # normalizza in [-1,1]
    print(name, "ok"); return Y

layouts = {
    "visivo": tsne3(X_vis, "visivo"),
    "testo": tsne3(X_txt, "testo"),
    "misto": tsne3(np.hstack([X_vis / np.sqrt(X_vis.shape[1]), X_txt / np.sqrt(X_txt.shape[1])]), "misto"),
}

# ---- miniature + immagini medie ----
for f in df.file:
    im = ImageOps.exif_transpose(Image.open(f"{a.images}/{f}")).convert("RGB")
    t = im.copy(); t.thumbnail((160, 160)); t.save(f"{a.out}/thumbs/{os.path.splitext(f)[0]}.jpg", quality=82)
    m = im.copy(); m.thumbnail((900, 900)); m.save(f"{a.out}/img/{os.path.splitext(f)[0]}.jpg", quality=84)

items = []
for i, r in df.iterrows():
    stem = os.path.splitext(r.file)[0]
    items.append({"id": r.id, "subject": r.subject, "category": r.category, "notes": r.notes,
                  "thumb": f"thumbs/{stem}.jpg", "img": f"img/{stem}.jpg",
                  "pos": {k: [round(float(v), 4) for v in L[i]] for k, L in layouts.items()}})

with open(f"{a.out}/data.js", "w", encoding="utf-8") as fh:
    fh.write("// Generato da build_tsne.py — non modificare a mano\nwindow.TSNE_DATA = ")
    json.dump(items, fh, ensure_ascii=False); fh.write(";\n")
print(len(items), "elementi scritti in data.js")
