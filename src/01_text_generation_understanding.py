"""Subsection 1: Text generation and understanding (1a to 1d)
Extracted from the notebook for reading; run the notebook for the full pipeline."""

from datasets import load_dataset
from transformers import GPT2TokenizerFast, BertTokenizerFast

ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")["train"]
print(ds.column_names, sorted(set(ds["category"])))

def clean(s):
    s = re.sub(r"\{\{(.*?)\}\}", r"\1", s)      # {{Order Number}} -> Order Number
    return re.sub(r"\s+", " ", s).strip()

def build_sents(keep=None):
    out = set()
    for row in ds:
        if keep and row["category"] not in keep: continue
        for txt in [row["instruction"]] + re.split(r"(?<=[.!?])\s+", row["response"]):
            txt = clean(txt)
            if 5 <= len(txt.split()) <= 40: out.add(txt)
    return sorted(out)

KEEP = {"ORDER", "REFUND", "FEEDBACK", "DELIVERY", "CONTACT"}   # complaint / defect-related
sents = build_sents(KEEP)
if len(sents) < 800: sents = build_sents(None)                  # safety net
rng = random.Random(SEED); rng.shuffle(sents)
bitext = sents[:1500]                                           # >= 800 required
print("Bitext sentences used:", len(bitext))

own = [l.strip() for l in open("own_sentences.txt") if l.strip()]
assert len(own) >= 50 and len(bitext) >= 800

corpus = bitext + own
rng.shuffle(corpus)
n = len(corpus); a, b = int(.8*n), int(.9*n)
train_s, val_s, test_s = corpus[:a], corpus[a:b], corpus[b:]
print("corpus", len(corpus), "| train", len(train_s), "val", len(val_s), "test", len(test_s))

gpt_tok = GPT2TokenizerFast.from_pretrained("gpt2"); gpt_tok.pad_token = gpt_tok.eos_token
bert_tok = BertTokenizerFast.from_pretrained("bert-base-uncased")

gl = [len(gpt_tok.tokenize(s)) for s in train_s]
bl = [len(bert_tok.tokenize(s)) for s in train_s]
print(f"Tokens/sentence  GPT-2 BPE: {np.mean(gl):.1f}   BERT WordPiece: {np.mean(bl):.1f}")
plt.hist([gl, bl], bins=25, label=["GPT-2 BPE", "BERT WordPiece"]); plt.legend()
plt.xlabel("tokens per sentence"); plt.show()

for w in ["refund", "defective", "malfunctioning", "warranty", "replacement", "cracked", "unacceptable"]:
    print(f"{w:15s} BPE: {gpt_tok.tokenize(' '+w)}   WordPiece: {bert_tok.tokenize(w)}")

# ---- next cell ----

from transformers import GPT2LMHeadModel
base = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()

@torch.no_grad()
def sample_text(model, prompt, max_new=40, temperature=1.0, top_k=TOPK, greedy=False):

    ids = gpt_tok(prompt, return_tensors="pt").input_ids.to(dev)
    for _ in range(max_new):
        logits = model(ids).logits[:, -1, :]
        if greedy:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / temperature
            kth = torch.topk(logits, top_k).values[:, -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        ids = torch.cat([ids, nxt], 1)
        if nxt.item() == gpt_tok.eos_token_id: break
    return gpt_tok.decode(ids[0], skip_special_tokens=True)

@torch.no_grad()
def topp_text(model, prompt, p=0.9, max_new=40):
    ids = gpt_tok(prompt, return_tensors="pt").input_ids.to(dev)
    out = model.generate(ids, do_sample=True, top_p=p, top_k=0, max_new_tokens=max_new,
                         pad_token_id=gpt_tok.eos_token_id)
    return gpt_tok.decode(out[0], skip_special_tokens=True)

def ngrams(toks, n): return list(zip(*[toks[i:] for i in range(n)]))
def distinct2(texts):
    bg = [g for t in texts for g in ngrams(gpt_tok.tokenize(t), 2)]
    return len(set(bg)) / max(len(bg), 1)
def repetition_rate(texts):                       # share of repeated trigrams per generation
    r = []
    for t in texts:
        tg = ngrams(gpt_tok.tokenize(t), 3)
        r.append(1 - len(set(tg)) / max(len(tg), 1))
    return float(np.mean(r))

PROMPTS = ["My order arrived and the product is",
           "I want to report a defect in",
           "The item I received is damaged because",
           "Customer support, I need a refund since",
           "The replacement I got still"]

def run_decoding(model):
    configs = {"greedy": lambda p: sample_text(model, p, greedy=True),
               "T=0.5":  lambda p: sample_text(model, p, temperature=0.5),
               "T=1.0":  lambda p: sample_text(model, p, temperature=1.0),
               "T=1.5":  lambda p: sample_text(model, p, temperature=1.5),
               "top-p 0.9": lambda p: topp_text(model, p)}
    res = {}
    for name, fn in configs.items():
        set_seed()
        gens = [fn(p) for p in PROMPTS]           # 5 generations each
        res[name] = gens
        print(f"{name:10s} distinct-2={distinct2(gens):.3f}  repetition={repetition_rate(gens):.3f}")
    return res

dec_res = run_decoding(base)
for k, v in dec_res.items():
    print(f"\n=== {k} ===")
    for g in v: print("-", g)

# ---- next cell ----

from torch.utils.data import DataLoader

def make_loader(texts, bs=16, shuffle=True):
    enc = [gpt_tok(t + gpt_tok.eos_token, truncation=True, max_length=64) for t in texts]
    def collate(batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), gpt_tok.eos_token_id)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"]); ids[i, :n] = torch.tensor(b["input_ids"]); att[i, :n] = 1
        labels = ids.clone(); labels[att == 0] = -100
        return ids, att, labels
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(enc, batch_size=bs, shuffle=shuffle, collate_fn=collate, generator=g)

@torch.no_grad()
def perplexity(model, texts):
    model.eval(); tot, cnt = 0.0, 0
    for ids, att, lab in make_loader(texts, shuffle=False):
        ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
        loss = model(ids, attention_mask=att, labels=lab).loss
        ntok = (lab[:, 1:] != -100).sum().item()
        tot += loss.item() * ntok; cnt += ntok
    return math.exp(tot / cnt)

ppl_before = perplexity(base, val_s)

set_seed()
ft = GPT2LMHeadModel.from_pretrained("gpt2").to(dev)
opt = torch.optim.AdamW(ft.parameters(), lr=LR)
for ep in range(2):
    ft.train()
    for ids, att, lab in make_loader(train_s):
        ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
        loss = ft(ids, attention_mask=att, labels=lab).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(ft.parameters(), 1.0)
        opt.step(); opt.zero_grad()
    print(f"epoch {ep+1}  last train loss {loss.item():.3f}  val ppl {perplexity(ft, val_s):.2f}")
ft.eval()
ppl_after = perplexity(ft, val_s)
print(f"\nValidation perplexity  before: {ppl_before:.2f}   after: {ppl_after:.2f}")
ft.save_pretrained("gpt2_ft"); gpt_tok.save_pretrained("gpt2_ft")

set_seed(); base_gens = [sample_text(base, p, temperature=0.8) for p in PROMPTS]
set_seed(); ft_gens   = [sample_text(ft,   p, temperature=0.8) for p in PROMPTS]
for p, b_, f_ in zip(PROMPTS, base_gens, ft_gens):
    print(f"\nPROMPT: {p}\n  BASE : {b_}\n  FT   : {f_}")

# 5 detailed image prompts from the fine-tuned model (used in 2(d) and the Gradio app)
seeds = ["The product I received has a", "The surface of the item is", "There is a visible",
         "The packaging was opened and the item is", "The customer photo shows that the"]
STYLE = "close-up product photograph, macro detail, studio lighting, sharp focus, high resolution"
set_seed()
IMG_PROMPTS = []
for s in seeds:
    t = sample_text(ft, s, max_new=18, temperature=0.8)
    t = re.split(r"[.!?\n]", t)[0].strip()
    IMG_PROMPTS.append(f"{t}, visible defect on an industrial object, {STYLE}")
print()
for i, p in enumerate(IMG_PROMPTS): print(i+1, p)
json.dump(IMG_PROMPTS, open("image_prompts.json", "w"), indent=2)

# ---- next cell ----

from transformers import BertModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import normalize

bert = BertModel.from_pretrained("bert-base-uncased").to(dev).eval()

@torch.no_grad()
def embed(texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        enc = bert_tok(texts[i:i+bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
        h = bert(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.vstack(out)

def gen_pool(model, n=40):
    set_seed(); pool = []
    for i in range(n):
        g = sample_text(model, PROMPTS[i % 5], max_new=30, temperature=0.9)
        pool.append(re.split(r"(?<=[.!?])\s", g)[0])
    return pool
base_pool, ft_pool = gen_pool(base), gen_pool(ft)

# 20 sentences: 8 real + 6 base GPT-2 + 6 fine-tuned GPT-2
real20, b20, f20 = test_s[:8], base_pool[:6], ft_pool[:6]
S20 = real20 + b20 + f20
E20 = normalize(embed(S20))
labels = [f"real{i+1}" for i in range(8)] + [f"base{i+1}" for i in range(6)] + [f"ft{i+1}" for i in range(6)]
plt.figure(figsize=(10, 8))
sns.heatmap(E20 @ E20.T, xticklabels=labels, yticklabels=labels, cmap="viridis")
plt.title("BERT cosine similarity"); plt.show()

# novelty check: closest training sentence
E_train = normalize(embed(train_s))
for name, pool in [("base GPT-2", b20), ("fine-tuned GPT-2", f20)]:
    E = normalize(embed(pool)); sim = E @ E_train.T
    j = sim.argmax(1)
    print(f"\n{name}: mean max-similarity to training set {sim.max(1).mean():.3f}")
    for s, k, v in zip(pool, j, sim.max(1)):
        print(f"  [{v:.2f}] GEN: {s}\n         NN : {train_s[k]}")

# on-domain classifier (domain = 1, ag_news first sentences = 0)
try:
    neg_raw = load_dataset("fancyzhx/ag_news")["train"]
except Exception as e:
    print("fancyzhx/ag_news failed, trying legacy name:", e)
    neg_raw = load_dataset("ag_news")["train"]
neg_ds = neg_raw.shuffle(seed=SEED).select(range(len(corpus)))
neg = [re.split(r"(?<=[.!?])\s", t)[0] for t in neg_ds["text"]]
Xe = np.vstack([embed(corpus), embed(neg)]); ye = np.array([1]*len(corpus) + [0]*len(neg))
idx = np.random.RandomState(SEED).permutation(len(ye)); cut = int(.8 * len(ye))
clf = LogisticRegression(max_iter=2000).fit(Xe[idx[:cut]], ye[idx[:cut]])
print("\nOn-domain classifier test accuracy:", accuracy_score(ye[idx[cut:]], clf.predict(Xe[idx[cut:]])))
print("Predicted on-domain rate  base GPT-2:", clf.predict(embed(base_pool)).mean(),
      "| fine-tuned:", clf.predict(embed(ft_pool)).mean())
