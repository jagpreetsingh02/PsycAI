# =============================================================================
# 2) FACE EMOTION MODEL  —  EfficientNet-B0 on FER2013 (Extracted_images)
# Runs on CUDA (Kaggle T4) / MPS (Mac) / CPU automatically.
# Saves: face_effb0_best.pth  and  face_meta.json
# =============================================================================
import os, json, glob, random, numpy as np, torch, torch.nn as nn
from contextlib import nullcontext
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------- config -----------------------------------------
SEED, IMG_SIZE, BATCH, EPOCHS, LR = 42, 224, 128, 25, 3e-4
WARMUP_FREEZE_EPOCHS = 1
FACE_STRESS_MAP = {"happy":"Healthy","neutral":"Healthy","sad":"Mild_Stress",
    "surprise":"Mild_Stress","fear":"Moderate_Stress","disgust":"Moderate_Stress",
    "angry":"Severe_Stress"}

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

# ---------------------------- environment / paths ----------------------------
def find_dir(name):
    for p in (glob.glob(f'/kaggle/input/**/{name}', recursive=True)
              + glob.glob(f'**/{name}', recursive=True)):
        if os.path.isdir(p): return p
    raise FileNotFoundError(f"{name} not found")
FACES = find_dir('Extracted_images')
OUT   = '/kaggle/working' if os.path.isdir('/kaggle/working') else './artifacts'
os.makedirs(OUT, exist_ok=True)
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
          else "cpu")
USE_AMP = DEVICE == "cuda"; PIN = DEVICE == "cuda"
amp_ctx = (lambda: torch.cuda.amp.autocast()) if USE_AMP else nullcontext
scaler  = torch.cuda.amp.GradScaler(enabled=USE_AMP)
print("FACES:", FACES, "| OUT:", OUT, "| device:", DEVICE)

# ---------------------------- data (self split 80/10/10) ---------------------
MEAN, STD = [0.485,0.456,0.406], [0.229,0.224,0.225]
train_tf = transforms.Compose([transforms.Grayscale(3), transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.05,0.05), scale=(0.95,1.05)),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([transforms.Grayscale(3), transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

base    = datasets.ImageFolder(FACES)
classes = base.classes; targets = np.array(base.targets); n_classes = len(classes)
print("Detected classes:", list(enumerate(classes)))   # <-- confirm 7 emotion names
idx = np.arange(len(targets))
tr_idx, tmp = train_test_split(idx, test_size=0.2, stratify=targets, random_state=SEED)
va_idx, te_idx = train_test_split(tmp, test_size=0.5, stratify=targets[tmp], random_state=SEED)
train_ds = Subset(datasets.ImageFolder(FACES, transform=train_tf), tr_idx)
val_ds   = Subset(datasets.ImageFolder(FACES, transform=eval_tf),  va_idx)
test_ds  = Subset(datasets.ImageFolder(FACES, transform=eval_tf),  te_idx)
train_dl = DataLoader(train_ds, BATCH, shuffle=True,  num_workers=2, pin_memory=PIN)
val_dl   = DataLoader(val_ds,   BATCH, shuffle=False, num_workers=2, pin_memory=PIN)
test_dl  = DataLoader(test_ds,  BATCH, shuffle=False, num_workers=2, pin_memory=PIN)

cls_w = compute_class_weight("balanced", classes=np.arange(n_classes), y=targets[tr_idx])
cls_w = torch.tensor(cls_w, dtype=torch.float32, device=DEVICE)

# ---------------------------- model ------------------------------------------
model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
model = model.to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched     = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
freeze = lambda f: [setattr(p, 'requires_grad', not f)
                    for n, p in model.named_parameters() if not n.startswith("classifier")]

@torch.no_grad()
def evaluate(dl):
    model.eval(); ys, ps = [], []
    for x, y in dl:
        x = x.to(DEVICE)
        with amp_ctx(): out = model(x)
        ps.append(out.argmax(1).cpu().numpy()); ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return f1_score(y, p, average="macro"), y, p

# ---------------------------- train ------------------------------------------
best = 0.0
for ep in range(EPOCHS):
    freeze(ep < WARMUP_FREEZE_EPOCHS); model.train(); run = 0.0
    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx(): loss = criterion(model(x), y)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        run += loss.item() * x.size(0)
    sched.step()
    vmacro, _, _ = evaluate(val_dl)
    print(f"epoch {ep+1:02d}/{EPOCHS}  loss {run/len(train_ds):.4f}  val_macroF1 {vmacro:.4f}")
    if vmacro > best:
        best = vmacro; torch.save(model.state_dict(), os.path.join(OUT, "face_effb0_best.pth"))

# ---------------------------- test + save ------------------------------------
model.load_state_dict(torch.load(os.path.join(OUT, "face_effb0_best.pth"), map_location=DEVICE))
tmacro, yt, pt = evaluate(test_dl)
print("\n=== TEST ===  acc", (yt == pt).mean(), " macroF1", tmacro,
      " weightedF1", f1_score(yt, pt, average="weighted"))
print(classification_report(yt, pt, target_names=classes, digits=4))
print("Confusion matrix:\n", confusion_matrix(yt, pt))
json.dump({"classes": classes, "index_to_emotion": {i: c for i, c in enumerate(classes)},
           "emotion_to_stress": FACE_STRESS_MAP, "img_size": IMG_SIZE,
           "normalize": {"mean": MEAN, "std": STD}, "test_macro_f1": float(tmacro)},
          open(os.path.join(OUT, "face_meta.json"), "w"), indent=2)
print("Saved: face_effb0_best.pth + face_meta.json ->", OUT)

# ---------------------------- Grad-CAM (for backend explainability) ----------
def grad_cam(img_tensor, target_class=None):
    model.eval(); feats, grads = {}, {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: feats.__setitem__("v", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    out = model(img_tensor.unsqueeze(0).to(DEVICE))
    cls = out.argmax(1).item() if target_class is None else target_class
    model.zero_grad(); out[0, cls].backward()
    w = grads["v"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats["v"]).sum(1)).squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    h1.remove(); h2.remove(); return cam, classes[cls]
