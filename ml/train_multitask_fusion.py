# =============================================================================
# ADVANCED FUSION CORE  (retrain — replaces/augments the GBM tabular core)
# One network on mental_health_multimodal.csv that does ALL of:
#   * grouped CROSS-ATTENTION between modality tokens (facial/acoustic/physio/behavioral)
#   * GATED fusion (learned per-modality weights -> explainability bar)
#   * FOCAL loss on the imbalanced 4-class head
#   * UNCERTAINTY-WEIGHTED multi-task loss (class + Depression/Anxiety/Stress)
# Trains on the 4000-row table only (no paired data needed). CPU/MPS/CUDA auto.
# Saves: fusion_mtl.pth, fusion_scalers.pkl, fusion_meta.json
# =============================================================================
import os, glob, json, numpy as np, pandas as pd, joblib
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
    confusion_matrix, mean_absolute_error, r2_score)
from sklearn.utils.class_weight import compute_class_weight

SEED = 42; torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if getattr(torch.backends,"mps",None) and torch.backends.mps.is_available() else "cpu")

def find_csv():
    for c in (glob.glob('/kaggle/input/**/mental_health_multimodal.csv', recursive=True)
              + glob.glob('**/mental_health_multimodal.csv', recursive=True)):
        if os.path.isfile(c): return c
    raise FileNotFoundError("csv")
CSV = find_csv(); OUT = '/kaggle/working' if os.path.isdir('/kaggle/working') else './artifacts'
os.makedirs(OUT, exist_ok=True); print("CSV:", CSV, "| device:", DEVICE)

# ---- modality feature groups (the 18 features split by source) --------------
GROUPS = {
 "behavioral":   ["Sleep_Quality","Social_Engagement","Daily_App_Usage_Min",
                  "Typing_Speed_WPM","Session_Frequency","Idle_Time_Min"],
 "facial":       ["Facial_Emotion_Variance","Eye_Blink_Rate","Smile_Intensity","Head_Motion_Index"],
 "acoustic":     ["MFCC_Mean","MFCC_Variance","Pitch_Mean","Speech_Rate"],
 "physiological":["Heart_Rate_BPM","HRV_Index","Skin_Temperature","GSR_Level"],
}
CLASS_ORDER = ["Healthy","Mild_Stress","Moderate_Stress","Severe_Stress"]
REG = ["Depression_Score","Anxiety_Score","Stress_Score"]

df = pd.read_csv(CSV)
FEATURES = [c for cols in GROUPS.values() for c in cols]
missing = [c for c in FEATURES if c not in df.columns]; assert not missing, f"missing cols: {missing}"
y = df["Mental_Health_Status"].astype(str).str.replace(" ","_").map({c:i for i,c in enumerate(CLASS_ORDER)}).values
X = df[FEATURES].values.astype("float32"); R = df[REG].values.astype("float32")

Xtr,Xte,ytr,yte,Rtr,Rte = train_test_split(X,y,R,test_size=0.2,stratify=y,random_state=SEED)
xs = StandardScaler().fit(Xtr); rs = StandardScaler().fit(Rtr)     # scale targets too (balances MTL)
Xtr_s,Xte_s = xs.transform(Xtr).astype("float32"), xs.transform(Xte).astype("float32")
Rtr_s = rs.transform(Rtr).astype("float32")

sl, i = {}, 0
for g,cols in GROUPS.items(): sl[g] = (i, i+len(cols)); i += len(cols)
alpha = torch.tensor(compute_class_weight("balanced", classes=np.arange(4), y=ytr),
                     dtype=torch.float32, device=DEVICE)

# ---- model: project groups -> tokens -> cross-attention -> gate -> heads -----
D, HEADS = 32, 4
class GroupedFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.ModuleDict({g: nn.Linear(len(c), D) for g,c in GROUPS.items()})
        self.type_emb = nn.Parameter(torch.randn(len(GROUPS), D) * 0.02)
        enc = nn.TransformerEncoderLayer(D, HEADS, dim_feedforward=64, dropout=0.1, batch_first=True)
        self.attn = nn.TransformerEncoder(enc, num_layers=2)
        self.gate = nn.Linear(D, 1)
        self.cls_head = nn.Sequential(nn.Linear(D,32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32,4))
        self.reg_head = nn.Sequential(nn.Linear(D,32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32,3))
    def forward(self, x, return_gate=False):
        toks = [self.proj[g](x[:, a:b]) + self.type_emb[k]
                for k,(g,(a,b)) in enumerate(sl.items())]
        h = self.attn(torch.stack(toks, dim=1))            # (B,4,D) modalities talk
        gate = torch.softmax(self.gate(h).squeeze(-1), dim=1)   # (B,4) per-modality weight
        fused = (h * gate.unsqueeze(-1)).sum(1)
        c, r = self.cls_head(fused), self.reg_head(fused)
        return (c, r, gate) if return_gate else (c, r)

# ---- uncertainty-weighted multi-task loss (focal for the class head) --------
class MTLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0):
        super().__init__(); self.alpha, self.gamma = alpha, gamma
        self.log_var = nn.Parameter(torch.zeros(4))        # [class, dep, anx, stress]
    def focal(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.alpha, reduction="none")
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()
    def forward(self, logits, reg_pred, target, reg_true):
        loss = torch.exp(-self.log_var[0]) * self.focal(logits, target) + self.log_var[0]
        for j in range(3):
            mse = F.mse_loss(reg_pred[:, j], reg_true[:, j])
            loss = loss + 0.5*torch.exp(-self.log_var[j+1])*mse + 0.5*self.log_var[j+1]
        return loss

model = GroupedFusion().to(DEVICE); crit = MTLoss(alpha).to(DEVICE)
opt = torch.optim.AdamW(list(model.parameters()) + list(crit.parameters()), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)

Xtr_t = torch.tensor(Xtr_s, device=DEVICE); ytr_t = torch.tensor(ytr, device=DEVICE)
Rtr_t = torch.tensor(Rtr_s, device=DEVICE); Xte_t = torch.tensor(Xte_s, device=DEVICE)
loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(Xtr_t, ytr_t, Rtr_t), batch_size=128, shuffle=True)

# ---- train ------------------------------------------------------------------
best = 0.0
for ep in range(200):
    model.train()
    for xb, yb, rb in loader:
        opt.zero_grad(); c, r = model(xb); loss = crit(c, r, yb, rb)
        loss.backward(); opt.step()
    sched.step()
    if (ep+1) % 20 == 0:
        model.eval()
        with torch.no_grad():
            vc, _ = model(Xte_t); vpred = vc.argmax(1).cpu().numpy()
        vmacro = f1_score(yte, vpred, average="macro")
        print(f"epoch {ep+1:03d}  val_macroF1 {vmacro:.4f}  gate_logvars {crit.log_var.data.cpu().numpy().round(2)}")
        if vmacro > best:
            best = vmacro; torch.save(model.state_dict(), os.path.join(OUT, "fusion_mtl.pth"))

# ---- final eval -------------------------------------------------------------
model.load_state_dict(torch.load(os.path.join(OUT, "fusion_mtl.pth"), map_location=DEVICE)); model.eval()
with torch.no_grad():
    logits, regp, gate = model(Xte_t, return_gate=True)
    proba = torch.softmax(logits, 1).cpu().numpy(); pred = proba.argmax(1)
    regp = rs.inverse_transform(regp.cpu().numpy())
print("\n=== CLASSIFICATION ===")
print(classification_report(yte, pred, target_names=CLASS_ORDER, digits=4))
print("Macro-F1", f1_score(yte, pred, average="macro"), "| Acc", accuracy_score(yte, pred))
print("Confusion:\n", confusion_matrix(yte, pred))
print("\n=== REGRESSION ===")
for j, t in enumerate(REG):
    print(f"{t:16s} MAE {mean_absolute_error(Rte[:,j], regp[:,j]):.3f}  R2 {r2_score(Rte[:,j], regp[:,j]):.3f}")
print("\nAvg modality gate weights:", dict(zip(GROUPS, gate.mean(0).cpu().numpy().round(3))))

# ---- save -------------------------------------------------------------------
joblib.dump({"feature_scaler": xs, "target_scaler": rs}, os.path.join(OUT, "fusion_scalers.pkl"))
json.dump({"features": FEATURES, "groups": GROUPS, "class_order": CLASS_ORDER,
           "reg_targets": REG, "d_model": D, "heads": HEADS, "best_macro_f1": float(best)},
          open(os.path.join(OUT, "fusion_meta.json"), "w"), indent=2)
print("\nSaved: fusion_mtl.pth + fusion_scalers.pkl + fusion_meta.json ->", OUT)

# ---- inference helper for the backend (probs + D/A/S + modality weights) ----
@torch.no_grad()
def predict(feature_row_dict):
    x = np.array([[feature_row_dict[c] for c in FEATURES]], dtype="float32")
    xt = torch.tensor(xs.transform(x).astype("float32"), device=DEVICE)
    logits, regp, gate = model(xt, return_gate=True)
    return {"class_probs": dict(zip(CLASS_ORDER, torch.softmax(logits,1)[0].cpu().numpy().round(4).tolist())),
            "scores": dict(zip(REG, rs.inverse_transform(regp.cpu().numpy())[0].round(2).tolist())),
            "modality_weights": dict(zip(GROUPS, gate[0].cpu().numpy().round(3).tolist()))}
