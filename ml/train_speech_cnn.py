# =============================================================================
# 3) SPEECH EMOTION MODEL  —  log-mel CNN on RAVDESS (Audios/)
# Runs on CUDA (Kaggle T4) / MPS (Mac) / CPU automatically.
# KEY: speaker-independent split (whole actors held out).
# Saves: speech_cnn_best.pth  and  speech_meta.json
# =============================================================================
import os, glob, json, random, numpy as np, librosa, torch, torch.nn as nn
from contextlib import nullcontext
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------- config -----------------------------------------
SEED, SR, DURATION = 42, 16000, 3.0
N_MELS, N_FFT, HOP, MAX_FRAMES = 64, 1024, 512, 128
BATCH, EPOCHS, LR = 32, 60, 1e-3
VAL_ACTORS, TEST_ACTORS = {3, 4}, {21, 22}          # held-out speakers (no overlap)
EMOTION_CODE = {1:"neutral",2:"calm",3:"happy",4:"sad",5:"angry",6:"fearful",7:"disgust",8:"surprised"}
EMOTIONS = list(EMOTION_CODE.values()); EMO2IDX = {e:i for i,e in enumerate(EMOTIONS)}
SPEECH_STRESS_MAP = {"neutral":"Healthy","calm":"Healthy","happy":"Healthy",
    "sad":"Mild_Stress","surprised":"Mild_Stress","fearful":"Moderate_Stress",
    "angry":"Moderate_Stress","disgust":"Severe_Stress"}

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

# ---------------------------- environment / paths ----------------------------
def find_dir(name):
    for p in (glob.glob(f'/kaggle/input/**/{name}', recursive=True)
              + glob.glob(f'**/{name}', recursive=True)):
        if os.path.isdir(p): return p
    raise FileNotFoundError(f"{name} not found")
AUDIO = find_dir('Audios')
OUT   = '/kaggle/working' if os.path.isdir('/kaggle/working') else './artifacts'
os.makedirs(OUT, exist_ok=True)
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
          else "cpu")
USE_AMP = DEVICE == "cuda"; PIN = DEVICE == "cuda"
amp_ctx = (lambda: torch.cuda.amp.autocast()) if USE_AMP else nullcontext
scaler  = torch.cuda.amp.GradScaler(enabled=USE_AMP)
print("AUDIO:", AUDIO, "| OUT:", OUT, "| device:", DEVICE)

# ---------------------------- load + featurize -------------------------------
def parse(fp):
    p = os.path.basename(fp).replace(".wav", "").split("-"); return int(p[2]), int(p[6])
def logmel(fp):
    y, _ = librosa.load(fp, sr=SR, mono=True); y, _ = librosa.effects.trim(y, top_db=25)
    tgt = int(SR * DURATION); y = np.pad(y, (0, max(0, tgt - len(y))))[:tgt]
    m = librosa.power_to_db(librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS), ref=np.max)
    if m.shape[1] < MAX_FRAMES: m = np.pad(m, ((0,0),(0,MAX_FRAMES-m.shape[1])))
    m = m[:, :MAX_FRAMES]; return (m - m.mean()) / (m.std() + 1e-8)

files = sorted(glob.glob(os.path.join(AUDIO, "**", "*.wav"), recursive=True))
print("wav files:", len(files))
X, y_emo, actors = [], [], []
for fp in files:
    code, act = parse(fp); X.append(logmel(fp)); y_emo.append(EMO2IDX[EMOTION_CODE[code]]); actors.append(act)
X = np.stack(X)[:, None].astype(np.float32); y_emo = np.array(y_emo); actors = np.array(actors)
tr = ~np.isin(actors, list(VAL_ACTORS | TEST_ACTORS))
va = np.isin(actors, list(VAL_ACTORS)); te = np.isin(actors, list(TEST_ACTORS))
print(f"train {tr.sum()}  val {va.sum()}  test {te.sum()} (speaker-independent)")

class SpecDS(Dataset):
    def __init__(s, Xa, ya, aug=False): s.X, s.y, s.aug = Xa, ya, aug
    def __len__(s): return len(s.X)
    def __getitem__(s, i):
        x = s.X[i].copy()
        if s.aug:
            if random.random() < .5:
                f = random.randint(0,12); f0 = random.randint(0,N_MELS-f); x[:,f0:f0+f,:] = 0
            if random.random() < .5:
                t = random.randint(0,20); t0 = random.randint(0,MAX_FRAMES-t); x[:,:,t0:t0+t] = 0
        return torch.from_numpy(x), int(s.y[i])

mk = lambda m, a: DataLoader(SpecDS(X[m], y_emo[m], a), BATCH, shuffle=a, num_workers=2, pin_memory=PIN)
train_dl, val_dl, test_dl = mk(tr, True), mk(va, False), mk(te, False)
cls_w = torch.tensor(compute_class_weight("balanced", classes=np.arange(len(EMOTIONS)), y=y_emo[tr]),
                     dtype=torch.float32, device=DEVICE)

# ---------------------------- model ------------------------------------------
class SpeechCNN(nn.Module):
    def __init__(s, n=8):
        super().__init__()
        blk = lambda ci, co: nn.Sequential(nn.Conv2d(ci,co,3,padding=1), nn.BatchNorm2d(co), nn.ReLU(), nn.MaxPool2d(2))
        s.f = nn.Sequential(blk(1,32), blk(32,64), blk(64,128), blk(128,128))
        s.pool = nn.AdaptiveAvgPool2d(1)
        s.head = nn.Sequential(nn.Flatten(), nn.Linear(128,64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64,n))
    def forward(s, x): return s.head(s.pool(s.f(x)))

model = SpeechCNN(len(EMOTIONS)).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched     = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

@torch.no_grad()
def evaluate(dl):
    model.eval(); ys, ps = [], []
    for x, yb in dl:
        x = x.to(DEVICE)
        with amp_ctx(): out = model(x)
        ps.append(out.argmax(1).cpu().numpy()); ys.append(yb.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return f1_score(y, p, average="macro"), y, p

best = 0.0
for ep in range(EPOCHS):
    model.train(); run = 0.0
    for x, yb in train_dl:
        x, yb = x.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx(): loss = criterion(model(x), yb)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        run += loss.item() * x.size(0)
    sched.step()
    vmacro, _, _ = evaluate(val_dl)
    if (ep+1) % 5 == 0 or vmacro > best:
        print(f"epoch {ep+1:02d}/{EPOCHS}  loss {run/tr.sum():.4f}  val_macroF1 {vmacro:.4f}")
    if vmacro > best:
        best = vmacro; torch.save(model.state_dict(), os.path.join(OUT, "speech_cnn_best.pth"))

model.load_state_dict(torch.load(os.path.join(OUT, "speech_cnn_best.pth"), map_location=DEVICE))
tmacro, yt, pt = evaluate(test_dl)
present = sorted(set(yt) | set(pt))
print("\n=== TEST (held-out actors) ===  acc", (yt == pt).mean(), " macroF1", tmacro)
print(classification_report(yt, pt, labels=present, target_names=[EMOTIONS[i] for i in present], digits=4))
print("Confusion matrix:\n", confusion_matrix(yt, pt))
json.dump({"emotions": EMOTIONS, "index_to_emotion": {i:e for i,e in enumerate(EMOTIONS)},
           "emotion_to_stress": SPEECH_STRESS_MAP, "sr": SR, "duration": DURATION,
           "n_mels": N_MELS, "n_fft": N_FFT, "hop": HOP, "max_frames": MAX_FRAMES,
           "val_actors": sorted(VAL_ACTORS), "test_actors": sorted(TEST_ACTORS),
           "test_macro_f1": float(tmacro)},
          open(os.path.join(OUT, "speech_meta.json"), "w"), indent=2)
print("Saved: speech_cnn_best.pth + speech_meta.json ->", OUT)
