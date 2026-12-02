"""Subsection 2: Image generation and analysis (2a to 2e, Twist 3)
Extracted from the notebook for reading; run the notebook for the full pipeline."""

from PIL import Image
from sklearn.model_selection import train_test_split

CLASS_NAMES = ["good", "defect"]
items = []
for c in CATS:
    for p in glob.glob(f"{ROOT}/{c}/train/good/*.png"): items.append((p, 0, c))
    for p in glob.glob(f"{ROOT}/{c}/test/*/*.png"):
        items.append((p, 0 if "/good/" in p else 1, c))
print("pool size:", len(items))

rs = np.random.RandomState(SEED)
sel = rs.choice(len(items), size=min(N_IMG, len(items)), replace=False)
items = [items[i] for i in sel]

def load(p):
    return np.asarray(Image.open(p).convert("RGB").resize((RES, RES), Image.LANCZOS), dtype=np.float32) / 127.5 - 1
X = np.stack([load(p) for p, _, _ in items]); y = np.array([l for _, l, _ in items])

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
print("train/val/test:", X_tr.shape, X_va.shape, X_te.shape)

cnt = np.bincount(y_tr); SMALL = int(cnt.argmin())
print("class balance (train):", dict(zip(CLASS_NAMES, cnt)), "-> smallest class:", CLASS_NAMES[SMALL])
plt.bar(CLASS_NAMES, cnt); plt.title("Class balance (train)"); plt.show()

def show_grid(imgs, nrow=8, title=None, labels=None):
    imgs = (np.clip(imgs, -1, 1) + 1) / 2; n = len(imgs); ncol = int(np.ceil(n / nrow))
    fig, ax = plt.subplots(ncol, nrow, figsize=(nrow*1.2, ncol*1.2))
    for i, a in enumerate(np.array(ax).ravel()):
        a.axis("off")
        if i < n:
            a.imshow(imgs[i])
            if labels is not None: a.set_title(labels[i], fontsize=7)
    if title: fig.suptitle(title)
    plt.show()
show_grid(X_tr[:32], title="Training sample grid", labels=[CLASS_NAMES[i] for i in y_tr[:32]])

# ---- next cell ----

def make_G_fc():
    return keras.Sequential([layers.Input((ZDIM,)), layers.Dense(256), layers.LeakyReLU(0.2),
        layers.Dense(512), layers.LeakyReLU(0.2), layers.Dense(RES*RES*3, activation="tanh"),
        layers.Reshape((RES, RES, 3))])
def make_D_fc():
    return keras.Sequential([layers.Input((RES, RES, 3)), layers.Flatten(), layers.Dense(512),
        layers.LeakyReLU(0.2), layers.Dense(256), layers.LeakyReLU(0.2), layers.Dense(1)])

def make_G():
    return keras.Sequential([
        layers.Input((ZDIM,)),
        layers.Dense(4*4*256, use_bias=False), layers.BatchNormalization(), layers.LeakyReLU(0.2),
        layers.Reshape((4, 4, 256)),
        layers.Conv2DTranspose(128, 4, 2, "same", use_bias=False), layers.BatchNormalization(), layers.LeakyReLU(0.2),
        layers.Conv2DTranspose(64, 4, 2, "same", use_bias=False), layers.BatchNormalization(), layers.LeakyReLU(0.2),
        layers.Conv2DTranspose(3, 4, 2, "same", activation="tanh")], name="G")

def make_D():
    return keras.Sequential([
        layers.Input((RES, RES, 3)),
        layers.Conv2D(64, 4, 2, "same"), layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Conv2D(128, 4, 2, "same"), layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Conv2D(256, 4, 2, "same"), layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Flatten(), layers.Dense(1)], name="D")

bce = keras.losses.BinaryCrossentropy(from_logits=True)

def train_gan(images, epochs=150, bs=64, logdir="logs/dcgan", conv=True, snap_epochs=None):
    set_seed()
    G, D = (make_G(), make_D()) if conv else (make_G_fc(), make_D_fc())
    gO = keras.optimizers.Adam(2e-4, beta_1=0.5); dO = keras.optimizers.Adam(2e-4, beta_1=0.5)
    writer = tf.summary.create_file_writer(logdir)
    fixed = tf.random.normal((32, ZDIM), seed=SEED)
    snap_epochs = snap_epochs or [max(1, epochs//20), epochs//2, epochs]   # 3 points in training

    @tf.function
    def step(real):
        z = tf.random.normal((tf.shape(real)[0], ZDIM))
        with tf.GradientTape() as gt, tf.GradientTape() as dt:
            fake = G(z, training=True)
            ro, fo = D(real, training=True), D(fake, training=True)
            d_loss = bce(tf.ones_like(ro) * 0.9, ro) + bce(tf.zeros_like(fo), fo)   # one-sided label smoothing
            g_loss = bce(tf.ones_like(fo), fo)
        dO.apply_gradients(zip(dt.gradient(d_loss, D.trainable_variables), D.trainable_variables))
        gO.apply_gradients(zip(gt.gradient(g_loss, G.trainable_variables), G.trainable_variables))
        return d_loss, g_loss

    data = tf.data.Dataset.from_tensor_slices(images).shuffle(2000, seed=SEED).batch(bs, drop_remainder=True)
    snaps = {}
    for ep in range(1, epochs + 1):
        dl, gl_ = [], []
        for b in data:
            d, g = step(b); dl.append(d.numpy()); gl_.append(g.numpy())
        with writer.as_default():
            tf.summary.scalar("D_loss", np.mean(dl), step=ep); tf.summary.scalar("G_loss", np.mean(gl_), step=ep)
            if ep in snap_epochs:
                tf.summary.image("samples", (G(fixed, training=False) + 1) / 2, step=ep, max_outputs=16)
        if ep in snap_epochs: snaps[ep] = G(fixed, training=False).numpy()
        if ep % 10 == 0: print(f"ep {ep}  D {np.mean(dl):.3f}  G {np.mean(gl_):.3f}")
    return G, D, snaps

# baseline: fully connected GAN (from class)
_, _, snaps_fc = train_gan(X_tr, epochs=60, logdir="logs/fcgan", conv=False)
show_grid(snaps_fc[60], title="FC-GAN (baseline) final samples")

# DCGAN
G, D, snaps = train_gan(X_tr, epochs=150, logdir="logs/dcgan")
for ep, im in snaps.items(): show_grid(im, title=f"DCGAN samples at epoch {ep}")

# ---- next cell ----

# [notebook magic] %load_ext tensorboard
# [notebook magic] %tensorboard --logdir logs

# ---- next cell ----

LAT = 16

class Sampling(layers.Layer):
    def call(self, inp):
        m, lv = inp
        return m + tf.exp(0.5 * lv) * tf.random.normal(tf.shape(m))

def build_encoder():
    x = inp = layers.Input((RES, RES, 3))
    for f in (32, 64, 128): x = layers.Conv2D(f, 3, 2, "same", activation="relu")(x)
    x = layers.Dense(256, activation="relu")(layers.Flatten()(x))
    m, lv = layers.Dense(LAT)(x), layers.Dense(LAT)(x)
    return keras.Model(inp, [m, lv, Sampling()([m, lv])], name="enc")

def build_decoder():
    inp = layers.Input((LAT,))
    x = layers.Dense(4*4*128, activation="relu")(inp); x = layers.Reshape((4, 4, 128))(x)
    for f in (128, 64, 32): x = layers.Conv2DTranspose(f, 3, 2, "same", activation="relu")(x)
    return keras.Model(inp, layers.Conv2D(3, 3, padding="same", activation="tanh")(x), name="dec")

class VAE(keras.Model):
    def __init__(self, enc, dec, beta):
        super().__init__(); self.enc, self.dec, self.beta = enc, dec, beta
        self.loss_t = keras.metrics.Mean(name="loss")
        self.recon_t = keras.metrics.Mean(name="recon")
        self.kl_t = keras.metrics.Mean(name="kl")
    @property
    def metrics(self): return [self.loss_t, self.recon_t, self.kl_t]
    def _loss(self, x):
        m, lv, z = self.enc(x); xr = self.dec(z)
        recon = tf.reduce_mean(tf.reduce_sum(tf.square(x - xr), axis=(1, 2, 3)))
        kl = tf.reduce_mean(-0.5 * tf.reduce_sum(1 + lv - tf.square(m) - tf.exp(lv), axis=1))
        return recon + self.beta * kl, recon, kl      # beta = KL weight
    def _upd(self, loss, r, k):
        self.loss_t.update_state(loss); self.recon_t.update_state(r); self.kl_t.update_state(k)
        return {"loss": self.loss_t.result(), "recon": self.recon_t.result(), "kl": self.kl_t.result()}
    def train_step(self, x):
        with tf.GradientTape() as t: loss, r, k = self._loss(x)
        self.optimizer.apply_gradients(zip(t.gradient(loss, self.trainable_variables), self.trainable_variables))
        return self._upd(loss, r, k)
    def test_step(self, x):
        return self._upd(*self._loss(x))

set_seed()
enc, dec = build_encoder(), build_decoder()
vae = VAE(enc, dec, BETA); vae.compile(optimizer=keras.optimizers.Adam(1e-3))
val_ds = tf.data.Dataset.from_tensor_slices(X_va).batch(64)
hist = vae.fit(X_tr, epochs=80, batch_size=64, validation_data=val_ds, verbose=0)
plt.plot(hist.history["loss"], label="train"); plt.plot(hist.history["val_loss"], label="val")
plt.legend(); plt.title(f"VAE loss (beta={BETA})"); plt.show()

rec = dec(enc(X_te[:16])[2]).numpy()
show_grid(np.concatenate([X_te[:16], rec]), nrow=16, title="Top: real   Bottom: VAE reconstructions")

from sklearn.decomposition import PCA
mu = enc(X_te)[0].numpy(); p2 = PCA(2, random_state=SEED).fit_transform(mu)
for c in (0, 1): plt.scatter(*p2[y_te == c].T, s=10, label=CLASS_NAMES[c], alpha=.7)
plt.legend(); plt.title("VAE latent space (PCA to 2-D)"); plt.show()

a_img = X_te[np.where(y_te == 0)[0][0]][None]; b_img = X_te[np.where(y_te == 1)[0][0]][None]
za, zb = enc(a_img)[0].numpy(), enc(b_img)[0].numpy()
interp = np.concatenate([dec(((1-t)*za + t*zb).astype("float32")).numpy() for t in np.linspace(0, 1, 10)])
show_grid(interp, nrow=10, title="Interpolation: good -> defect")

set_seed()
show_grid(dec(tf.random.normal((32, LAT))).numpy(), title="VAE samples")
show_grid(snaps[max(snaps)], title="DCGAN samples (for comparison)")

# ---- next cell ----

def cosine_alpha_bar(T, s=0.008):
    t = np.arange(T + 1) / T
    f = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    return np.clip(f / f[0], 1e-5, 1.0)           # index 0..T, abar_0 = 1

abar = cosine_alpha_bar(T_STEPS)
def q_sample(x0, t, noise):                       # x_t = sqrt(abar) x0 + sqrt(1-abar) noise
    return np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * noise

x0 = X_tr[0]; noise = np.random.RandomState(SEED).randn(*x0.shape).astype("float32")
steps = [0, 25, 75, 125, 200, 250]                # 6 time steps
fig, ax = plt.subplots(1, 6, figsize=(14, 2.6))
for a_, t in zip(ax, steps):
    a_.imshow((np.clip(q_sample(x0, t, noise), -1, 1) + 1) / 2); a_.set_title(f"t={t}"); a_.axis("off")
plt.show()
plt.plot(abar); plt.title("cosine alpha_bar"); plt.xlabel("t"); plt.show()

from diffusers import StableDiffusionPipeline
pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5",
                                               torch_dtype=torch.float16).to("cuda")
pipe.set_progress_bar_config(disable=True)

sd_imgs = {}
for i, prompt in enumerate(IMG_PROMPTS):
    for gs in (3, 7.5):
        for st in (25, 50):
            g = torch.Generator("cuda").manual_seed(SEED)
            sd_imgs[(i, gs, st)] = pipe(prompt, guidance_scale=gs, num_inference_steps=st, generator=g).images[0]

fig, ax = plt.subplots(5, 4, figsize=(12, 15))
for i in range(5):
    for j, (gs, st) in enumerate([(3, 25), (3, 50), (7.5, 25), (7.5, 50)]):
        ax[i, j].imshow(sd_imgs[(i, gs, st)]); ax[i, j].axis("off")
        ax[i, j].set_title(f"P{i+1} gs={gs} steps={st}", fontsize=8)
plt.tight_layout(); plt.show()

# ---- next cell ----

def make_cnn():
    return keras.Sequential([
        layers.Input((RES, RES, 3)),
        layers.RandomFlip("horizontal"), layers.RandomRotation(0.05),
        layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dropout(0.4), layers.Dense(128, activation="relu"),
        layers.Dense(2, activation="softmax")])

def train_cnn(Xtr, ytr, seed=SEED, epochs=40):
    set_seed(seed)
    m = make_cnn()
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    cw = {c: len(ytr) / (2 * np.sum(ytr == c)) for c in (0, 1)}
    m.fit(Xtr, ytr, validation_data=(X_va, y_va), epochs=epochs, batch_size=32, class_weight=cw,
          callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)], verbose=0)
    return m

def class_acc(m, Xe_, ye_):
    p = m.predict(Xe_, verbose=0).argmax(1)
    return (p == ye_).mean(), {CLASS_NAMES[c]: float((p[ye_ == c] == c).mean()) for c in (0, 1)}

cnn = train_cnn(X_tr, y_tr)
acc, per = class_acc(cnn, X_te, y_te)
print(f"CNN test accuracy {acc:.3f}  per-class {per}   (target >= 0.75)")

def pred_dist(imgs):
    p = cnn.predict(imgs, verbose=0).argmax(1)
    return {CLASS_NAMES[c]: float((p == c).mean()) for c in (0, 1)}

set_seed()
dcgan_imgs = G(tf.random.normal((200, ZDIM)), training=False).numpy()
vae_imgs = dec(tf.random.normal((200, LAT))).numpy()
sd_arr = np.stack([np.asarray(im.resize((RES, RES), Image.LANCZOS), dtype=np.float32) / 127.5 - 1
                   for im in sd_imgs.values()])
print("DCGAN predicted-class share:", pred_dist(dcgan_imgs))
print("VAE   predicted-class share:", pred_dist(vae_imgs))
print("SD (prompts describe defects) predicted-class share:", pred_dist(sd_arr))

# ---- copy check: 50 generated images vs nearest training image ----
Xf = X_tr.reshape(len(X_tr), -1)
def nn_check(gen, n=50):
    g = gen[:n].reshape(n, -1)
    d = ((g[:, None, :] - Xf[None]) ** 2).mean(-1)
    return d.min(1), d.argmin(1)
ref = (((X_va[:50].reshape(50, -1)[:, None] - Xf[None]) ** 2).mean(-1)).min(1)
print(f"\nReal val->train nearest-neighbour MSE (reference): {ref.mean():.4f}")
for name, gen in [("DCGAN", dcgan_imgs), ("VAE", vae_imgs), ("SD", sd_arr)]:
    gen50 = gen if len(gen) >= 50 else np.concatenate([gen]*3)
    dmin, idx_ = nn_check(gen50)
    print(f"{name}: mean NN MSE {dmin.mean():.4f}  min {dmin.min():.4f}  (copying suspected if far below the reference)")
    if name == "DCGAN":
        show_grid(np.concatenate([gen50[:8], X_tr[idx_[:8]]]), nrow=8,
                  title="Top: DCGAN generated   Bottom: nearest training image")

# ============ TWIST 3: add 200 DCGAN images of the smallest class ============
print("\nSmallest class:", CLASS_NAMES[SMALL])
G_small, _, _ = train_gan(X_tr[y_tr == SMALL], epochs=300, bs=32, logdir="logs/dcgan_small")
set_seed()
fake = G_small(tf.random.normal((200, ZDIM)), training=False).numpy()
show_grid(fake[:32], title=f"DCGAN images of smallest class ({CLASS_NAMES[SMALL]}), first 32")

X_aug = np.concatenate([X_tr, fake]); y_aug = np.concatenate([y_tr, np.full(200, SMALL)])
rows = []
for sd in (SEED, SEED+1, SEED+2):                 # 3 runs to show variance
    a0 = class_acc(train_cnn(X_tr, y_tr, sd), X_te, y_te)[1][CLASS_NAMES[SMALL]]
    a1 = class_acc(train_cnn(X_aug, y_aug, sd), X_te, y_te)[1][CLASS_NAMES[SMALL]]
    rows.append((sd, a0, a1)); print(f"seed {sd}: baseline {a0:.3f} -> augmented {a1:.3f}")
r = np.array(rows)
print(f"\nMean '{CLASS_NAMES[SMALL]}' accuracy: {r[:,1].mean():.3f} -> {r[:,2].mean():.3f}  "
      f"(change {r[:,2].mean()-r[:,1].mean():+.3f})")
