"""Integration: Gradio app (GPT-2 + Stable Diffusion + CNN + BERT)
Extracted from the notebook for reading; run the notebook for the full pipeline."""

import gradio as gr
# SECURITY: never paste a Hugging Face token in this notebook or report (costs 2 marks).
# If one is ever needed: from google.colab import userdata; userdata.get("HF_TOKEN")

ft_app = GPT2LMHeadModel.from_pretrained("gpt2_ft").to(dev).eval()

def refine(prompt):
    set_seed()
    g = sample_text(ft_app, prompt, max_new=25, temperature=0.8)
    extra = re.split(r"[.!?\n]", g[len(prompt):])[0].strip()
    return f"{prompt} {extra}, visible defect, {STYLE}".strip()

def app_fn(user_prompt):
    refined = refine(user_prompt)
    img = pipe(refined, guidance_scale=7.5, num_inference_steps=25,
               generator=torch.Generator("cuda").manual_seed(SEED)).images[0]
    arr = np.asarray(img.resize((RES, RES), Image.LANCZOS), dtype=np.float32)[None] / 127.5 - 1
    probs = cnn.predict(arr, verbose=0)[0]
    cls = f"{CLASS_NAMES[int(probs.argmax())]}  (p={probs.max():.2f})"
    e = normalize(embed([user_prompt, refined]))
    return refined, img, cls, f"{float(e[0] @ e[1]):.3f}"

demo = gr.Interface(
    fn=app_fn,
    inputs=gr.Textbox(label="Your prompt", value="A cracked metal nut with a visible defect"),
    outputs=[gr.Textbox(label="GPT-2 refined prompt"), gr.Image(label="Stable Diffusion image"),
             gr.Textbox(label="CNN predicted class"), gr.Textbox(label="BERT similarity (prompt vs refined)")],
    title="Product-Defect Support Ticket Assistant")
demo.launch(share=True, debug=False)

# ---- next cell ----

ai_use = """# AI_USE.md
Declare every use of AI tools in this project. Edit this file honestly.

| Part | AI tool used | What it did | What I changed / verified myself |
|---|---|---|---|
| Notebook skeleton and code | Claude | Drafted the first version of all cells | I read, ran and can explain each cell |
| own_sentences.txt | Claude | Drafted starter sentences | I edited / replaced: (describe) |
| Report text | (fill in) | (fill in) | (fill in) |

Personal parameters: seed 8308, k=10, LR 3e-5, 32 px, latent 128, beta 1.0, Twist 3, T=250 cosine, N=1200.
No API tokens are stored in the notebook or report.
"""
with open("AI_USE.md", "w") as f: f.write(ai_use)

import shutil
os.makedirs("submission", exist_ok=True)
for fn in ["own_sentences.txt", "image_prompts.json", "AI_USE.md"]:
    if os.path.exists(fn): shutil.copy(fn, "submission/")
shutil.make_archive("submission_files", "zip", "submission")
print("Created submission_files.zip with:", os.listdir("submission"))
try:
    from google.colab import files; files.download("submission_files.zip")
except Exception: pass

# ---- next cell ----

import os, subprocess
from google.colab import userdata

GH_USER  = "chrrisssss"
GH_REPO  = "applied-genai-defect-assistant"
GH_NAME  = "Chris Catherin Cyriac"
GH_EMAIL = "chriscatherincyriac@gmail.com"

TOKEN = userdata.get("GITHUB_TOKEN")
REPO_DIR = f"/content/{GH_REPO}"
os.makedirs(REPO_DIR, exist_ok=True)
for d in ("src", "data", "results", "docs", "notebooks"):
    os.makedirs(f"{REPO_DIR}/{d}", exist_ok=True)

def git(*args, show=True):
    r = subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(TOKEN, "***").strip()
    if show and out: print(out)
    if r.returncode: raise RuntimeError(f"git {' '.join(args)} failed")

def write(path, text):
    with open(f"{REPO_DIR}/{path}", "w") as f: f.write(text)

def commit_push(message, paths):
    git("add", *paths)
    git("commit", "-m", message)
    git("push", f"https://x-access-token:{TOKEN}@github.com/{GH_USER}/{GH_REPO}.git", "HEAD:main")
    print("\nPushed:", message)

git("init", "-b", "main")
git("config", "user.name", GH_NAME)
git("config", "user.email", GH_EMAIL)
git("remote", "add", "origin", f"https://github.com/{GH_USER}/{GH_REPO}.git")
print("Ready:", REPO_DIR)

# ---- next cell ----

write("README.md", """# Product-Defect Support Ticket Assistant
ESE Assessment A: Applied Generative AI Mini Project (MDS510A-5), M.Sc. Data Science.

Domain: Customer Service. Text source: Bitext Customer Support dataset (CC BY).
Images: MVTec AD, 5 categories (bottle, cable, capsule, hazelnut, metal_nut), CC BY-NC-SA, non-commercial academic use only.

## Personal parameters
| Parameter | Value |
|---|---|
| Seed (R = 8308) | 8308 |
| Top-k | 10 |
| Fine-tune learning rate | 3e-5 |
| Image resolution | 32 px |
| GAN latent dim | 128 |
| VAE beta | 1.0 |
| Twist | 3: add 200 DCGAN images of the smallest class to the CNN training data |
| Diffusion T / schedule | 250 / cosine |
| Training images N | 1200 |

## Repository layout
- `notebooks/Applied_GenAI_Mini_Project.ipynb`: the full runnable Colab notebook (T4 GPU)
- `src/`: the notebook code split by section, for reading
- `data/own_sentences.txt`: 50+ sentences written by me, kept separate from Bitext
- `results/`: generated image prompts and outputs
- `docs/MODEL_CARD.md`, `AI_USE.md`: model card and AI-use declaration

## How to run
Open the notebook in Google Colab, set Runtime to T4 GPU, and Run all.
All datasets and pretrained models are downloaded by the code. No dataset images are stored in this repository.

## Secrets
No API or Hugging Face tokens are stored in this repository.
""")

write(".gitignore", """# data and models are downloaded by the notebook, never committed
mvtec_ad/
*.tar.xz
gpt2_ft/
logs/
__pycache__/
.ipynb_checkpoints/
*.pt
*.safetensors
*.zip
.env
""")

commit_push("Add README with project overview and personal parameters", ["README.md", ".gitignore"])

# ---- next cell ----

write("requirements.txt", """transformers
datasets
diffusers
accelerate
gradio
scikit-learn
seaborn
matplotlib
numpy
pillow
tensorflow
torch
kagglehub
""")
commit_push("Add requirements.txt for the Colab environment", ["requirements.txt"])

# ---- next cell ----

import shutil
shutil.copy("/content/own_sentences.txt", f"{REPO_DIR}/data/own_sentences.txt")
write("data/DATA.md", """# Data sources (downloaded in code, not stored here)
- Bitext Customer Support dataset (CC BY): loaded from the Hugging Face Hub.
- MVTec AD (CC BY-NC-SA 4.0, non-commercial academic use only): downloaded from the official MVTec server, only the 5 categories used.
- ag_news (negatives for the on-domain classifier): loaded from the Hugging Face Hub.
- own_sentences.txt: 50+ sentences written by me, kept separate from the Bitext corpus.
""")
commit_push("Add my own customer-service sentences and data source notes",
            ["data/own_sentences.txt", "data/DATA.md"])

# ---- next cell ----

from google.colab import files
up = files.upload()                       # pick Applied_GenAI_Mini_Project.ipynb
NB_NAME = list(up.keys())[0]
shutil.copy(NB_NAME, f"{REPO_DIR}/notebooks/Applied_GenAI_Mini_Project.ipynb")
commit_push("Add full Colab notebook with all sections and outputs",
            ["notebooks/Applied_GenAI_Mini_Project.ipynb"])

# ---- next cell ----


