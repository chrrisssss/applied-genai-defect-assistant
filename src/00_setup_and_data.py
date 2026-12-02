"""Setup, personal parameters, data download and own sentences
Extracted from the notebook for reading; run the notebook for the full pipeline."""

# [notebook magic] !pip -q install transformers datasets diffusers accelerate gradio scikit-learn seaborn kagglehub

import os, re, random, glob, json, math, subprocess, numpy as np, torch, tensorflow as tf
import matplotlib.pyplot as plt, seaborn as sns
from tensorflow import keras
from tensorflow.keras import layers

for g in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(g, True)   # lets torch + TF share the GPU

# ---- personal parameters ----
SEED, TOPK, LR, RES, ZDIM = 8308, 10, 3e-5, 32, 128
BETA, T_STEPS, N_IMG = 1.0, 250, 1200
SCHEDULE = "cosine"

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); tf.random.set_seed(s)
set_seed()
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, "| TF GPUs:", tf.config.list_physical_devices('GPU'))

# ---- next cell ----

CATS = ["bottle", "cable", "capsule", "hazelnut", "metal_nut"]
ROOT = "/content/mvtec_ad"
URL = ("https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/"
       "download/420938113-1629952094/mvtec_anomaly_detection.tar.xz")

def count_images():
    return {c: (len(glob.glob(f"{ROOT}/{c}/train/good/*.png")),
                len(glob.glob(f"{ROOT}/{c}/test/*/*.png"))) for c in CATS}

def ready():
    return all(tr > 0 and te > 0 for tr, te in count_images().values())

# Source 1: official MVTec server (full archive ~4.9 GB, only 5 categories are extracted)
if not ready():
    os.makedirs(ROOT, exist_ok=True)
    members = " ".join(f"'{c}'" for c in CATS)
    r = subprocess.run(f'wget -q --show-progress -O /content/mvtec.tar.xz "{URL}" && '
                       f'tar -xJf /content/mvtec.tar.xz -C {ROOT} {members}', shell=True)
    if os.path.exists("/content/mvtec.tar.xz"): os.remove("/content/mvtec.tar.xz")
    print("official download exit code:", r.returncode)

# Source 2 (fallback): Kaggle mirror via kagglehub. Needs Kaggle credentials (Colab Secrets
# KAGGLE_USERNAME and KAGGLE_KEY, or a kaggle.json) for some accounts.
if not ready():
    try:
        from google.colab import userdata
        os.environ.setdefault("KAGGLE_USERNAME", userdata.get("KAGGLE_USERNAME"))
        os.environ.setdefault("KAGGLE_KEY", userdata.get("KAGGLE_KEY"))
    except Exception as e:
        print("no Colab Kaggle secrets found:", e)
    try:
        import kagglehub
        p = kagglehub.dataset_download("ipythonx/mvtec-ad")
        cand = [d for d, _, _ in os.walk(p) if os.path.isdir(os.path.join(d, "bottle"))]
        src = cand[0] if cand else p
        if os.path.isdir(ROOT) and not os.listdir(ROOT): os.rmdir(ROOT)
        if not os.path.exists(ROOT): os.symlink(src, ROOT)
    except Exception as e:
        print("kaggle fallback failed:", e)

print(count_images())
assert ready(), ("MVTec AD not found. Add KAGGLE_USERNAME / KAGGLE_KEY in Colab Secrets and re-run, "
                 "or check the official download link at mvtec.com/company/research/datasets/mvtec-ad")

# ---- next cell ----

own_sentences = """My blender arrived with a crack running along the side of the jug.
The metal nut that came with the kit has a visible dent on one edge.
I opened the box and found the cable frayed near the connector.
The bottle cap was loose and the seal underneath was broken.
One of the capsules in the pack is split in half.
The hazelnut chocolate spread jar has a scratch across the label and a dent in the lid.
Please send a replacement because the item I received is defective.
The product stopped working after two days of normal use.
I would like a full refund since the device never turned on.
The screws in the package are rusty and cannot be used.
There is a visible chip on the rim of the glass bottle.
The cable insulation is damaged and exposes the wire inside.
My order was delivered with the packaging crushed and the item scratched.
The surface of the metal part is uneven and has rough marks.
I am writing to report a manufacturing defect in the item I bought last week.
The capsule shell is cracked and the powder is leaking out.
Can you tell me how to return a damaged product under warranty?
The nut does not thread properly onto the bolt because the edge is deformed.
The product photo on your website showed a smooth finish but mine has stains.
Please confirm whether the replacement will be shipped free of charge.
The bottle neck has a hairline crack that I only noticed after unpacking.
I received the wrong colour and the item also has a small hole in it.
The wire inside the cable is bent and the plug does not fit the socket.
How long will it take to inspect the defective item once I send it back?
The packaging said the item was new, but it clearly shows signs of previous use.
My refund has not arrived yet even though you approved it ten days ago.
The label on the bottle is peeling off and the contents smell strange.
I have attached photos showing the scratches and the broken corner.
This is the second defective unit I have received from your store.
The hazelnut shell fragments found in the product are a safety concern.
Could you arrange a pickup for the faulty item from my address?
The metal surface has oxidised spots that were not mentioned in the description.
The product feels cheap and the plastic housing is warped.
I am not satisfied with the quality and want to exchange the item.
The cable connector overheats after a few minutes of charging.
Your quality control team should check this batch because several items are faulty.
The capsule blister pack was already opened when it reached me.
Please provide a return label for the damaged order.
The bottle leaks from the base even when the cap is tightly closed.
I was charged twice for the same defective product.
The gap between the two parts of the nut is too wide for it to grip.
Thank you for the quick response, but the replacement also has a defect.
The item arrived on time, but the finish is full of tiny scratches.
Can I get a partial refund if I decide to keep the slightly damaged product?
The cable is shorter than advertised and the outer coating is cracked.
I need to escalate this complaint because the issue is still not resolved.
The inner lining of the bottle cap is missing, so it does not seal.
My warranty card is missing from the box, so can you verify my purchase by order number?
The product has a visible stain on the front that does not wash off.
I would appreciate an update on the status of my defect claim.
The metal nut set was supposed to contain ten pieces but two are bent.
The capsule colour looks faded and uneven compared with what I ordered last time.
Please explain what the warranty covers if the defect appears after thirty days.
The hazelnut container lid does not close properly because the hinge is broken.
I am disappointed that the defect was not detected before the item was shipped.
The surface coating peeled off after the first wash.
Kindly let me know whether I need to ship the damaged goods back at my own cost.
The delivery box was soaked and the item inside is now corroded.
I contacted you yesterday about the faulty cable and still have no reply.
Thank you for helping me with the refund request for the broken product."""
with open("own_sentences.txt", "w") as f: f.write(own_sentences + "\n")
print(len([l for l in open("own_sentences.txt") if l.strip()]), "sentences written to own_sentences.txt")
