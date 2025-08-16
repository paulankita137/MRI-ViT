#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul  3 15:18:30 2025

@author: apaul2
"""

import os
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from monai.networks.nets import ViT
import torch.nn as nn
from pycox.models.loss import CoxPHLoss

import pandas as pd

cox_loss_fn = CoxPHLoss()




# ==== FOLDER SETTINGS ====
#MR_FOLDER = '/path/to/NIfTI-files/images_structural'
#SEG_FOLDER = '/path/to/NIfTI-files/images_segm'

MR_FOLDER = '/Users/apaul2/Downloads/PKG - UPENN-GBM-NIfTI/UPENN-GBM/NIfTI-files/images_structural'            # Root of MR DICOM folders
SEG_FOLDER = '/Users/apaul2/Downloads/PKG - UPENN-GBM-NIfTI/UPENN-GBM/NIfTI-files/images_segm'       # Root of NIfTI segmentations
     


MODALITIES = ['T1', 'T1Gd', 'T2', 'FLAIR']
IMG_SIZE = 128  # Downsample to this size if needed

# ==== DATASET DEFINITION ====
class GBMSurvivalDataset(Dataset):
    def __init__(self, patient_folders, seg_folder, modalities, img_size=128):
        #self.mr_folder = mr_folder
        self.patient_folders = patient_folders 
    

        self.seg_folder = seg_folder
        self.modalities = modalities
        self.img_size = img_size
        self.clinical_df = pd.read_csv('/Users/apaul2/Downloads/PKG - UPENN-GBM-NIfTI/UPENN-GBM/UPENN-GBM_clinical_info.csv')   # <- EDIT PATH
        # Standardize the patient ID to match your folders
        self.clinical_df['ID'] = self.clinical_df['ID'].astype(str)
        self.clinical_df = self.clinical_df.set_index('ID')

        # List patient subfolders
        #self.patient_folders = sorted([
        #    os.path.join(mr_folder, d) for d in os.listdir(mr_folder)
        #    if os.path.isdir(os.path.join(mr_folder, d))
        #])

    def __len__(self):
        return len(self.patient_folders)
    
    def _load_volume(self, fn):
        img = nib.load(fn).get_fdata()
        # Simple resizing for demo, for production use MONAI transforms
        if img.shape[0] != self.img_size:
            from scipy.ndimage import zoom
            zooms = [self.img_size/s for s in img.shape]
            img = zoom(img, zooms, order=1)
        return img.astype(np.float32)
    
    def __getitem__(self, idx):
        patient_folder = self.patient_folders[idx]
        patient_id = os.path.basename(patient_folder)
        imgs = []
        # Load all modalities
        for mod in self.modalities:
            mod_files = [f for f in os.listdir(patient_folder) if mod in f and (f.endswith('.nii') or f.endswith('.nii.gz'))]
            if not mod_files:
                imgs.append(np.zeros((self.img_size, self.img_size, self.img_size), dtype=np.float32))
            else:
                img = self._load_volume(os.path.join(patient_folder, mod_files[0]))
                imgs.append(img)
        img_stack = np.stack(imgs, axis=0)  # (channels, X, Y, Z)

        # Find matching segmentation
        # Example assumes seg folder uses patient_id in filename
        seg_files = [f for f in os.listdir(self.seg_folder) if patient_id in f and (f.endswith('.nii') or f.endswith('.nii.gz'))]
        if seg_files:
            seg = self._load_volume(os.path.join(self.seg_folder, seg_files[0]))
        else:
            seg = np.zeros((self.img_size, self.img_size, self.img_size), dtype=np.float32)

        # Dummy survival info for illustration
        #survival_time = np.random.randint(2, 48)  # months
        #event = np.random.randint(0, 2)
        try:
           clinical_row = self.clinical_df.loc[patient_id]
           surv_val = clinical_row['Survival_from_surgery_days_UPDATED']  # column name
           status_val = clinical_row['Survival_Status']                   # column name
        # Only proceed if available and numeric
           if (str(surv_val).lower() not in ['not available', '', 'nan', 'na']) and (str(status_val).strip() != ''):
              survival_time = float(surv_val)
        # Map event: Deceased→1, anything else→0
              if str(status_val).strip().lower() in ['deceased', '1', 'death']:
                 event = 1
              else:
                 event = 0
           else:
        # If missing/NA, skip this sample by loading the next one
              return self.__getitem__((idx + 1) % len(self))
        except KeyError:
    # Patient not in clinical table, skip
              return self.__getitem__((idx + 1) % len(self))


        
        #return torch.tensor(img_stack), torch.tensor(survival_time).float(), torch.tensor(event).float(), torch.tensor(seg)
        return (torch.from_numpy(img_stack),torch.tensor(survival_time, dtype=torch.float32),torch.tensor(event, dtype=torch.float32),torch.from_numpy(seg.astype(np.float32))            # (X, Y, Z)
)    
    
    
    
    
# Example DataLoader
#dataset = GBMSurvivalDataset(MR_FOLDER, SEG_FOLDER, MODALITIES, img_size=IMG_SIZE)
#print(f"Number of patients: {len(dataset)}")
#dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)

from sklearn.model_selection import train_test_split
from lifelines.utils import concordance_index


# Suppose patient_folders is a list of paths to each patient's data
#all_patient_folders = sorted([
#    os.path.join(MR_FOLDER, d) for d in os.listdir(MR_FOLDER)
#    if os.path.isdir(os.path.join(MR_FOLDER, d))
#])


all_patient_folders = sorted([
    os.path.join(MR_FOLDER, d) for d in os.listdir(MR_FOLDER)
    if os.path.isdir(os.path.join(MR_FOLDER, d))
])



print("All patient folders:", all_patient_folders)


train_folders, val_folders = train_test_split(
    all_patient_folders, test_size=0.2, random_state=42
)


# Test: Print first batch shapes
#for batch in dataloader:
#    imgs, times, events, segs = batch
#    print("Batch image shape:", imgs.shape)  # (B, 4, 128, 128, 128)
#    print("Batch seg shape:", segs.shape)
#    break

        
# ==== MODEL ====
class ViTSurvivalModel(nn.Module):
    def __init__(self, img_size=128, in_channels=4, dropout=0.1):
        super().__init__()
        self.vit = ViT(
            in_channels=in_channels,  # 4 for T1, T1Gd, T2, FLAIR
            img_size=(img_size, img_size, img_size),
            patch_size=(16,16,16),
            hidden_size=256,
            mlp_dim=512,
            num_layers=8,
            num_heads=8,
            classification=False
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, 1)  # Predicts risk score

    def forward1(self, x):
        x = self.vit(x)     # (batch, 256)
        x = self.dropout(x)
        out = self.fc(x)
        return out.squeeze(-1)  # (batch,)
    
    def forward2(self, x_img, x_clinical=None):
        x = self.vit(x_img)
        if isinstance(x, tuple):
           x = x[0]  # Take the tensor part
        if x_clinical is not None:
           x = torch.cat([x, x_clinical], dim=1)
        x = self.dropout(x)
        risk = self.fc(x)
        return risk.squeeze(-1)
    
    
    def forward(self, x_img, x_clinical=None):
        x = self.vit(x_img)
        if isinstance(x, tuple):
           x = x[0]
           x = x.mean(dim=1)  # Mean pool over tokens/patches
        if x_clinical is not None:
           x = torch.cat([x, x_clinical], dim=1)
        x = self.dropout(x)
        risk = self.fc(x)
        return risk.squeeze(-1)






clinical_csv_path = "/path/to/your/clinical.csv"
train_dataset = GBMSurvivalDataset(
    train_folders, SEG_FOLDER, MODALITIES, img_size=IMG_SIZE
)
val_dataset = GBMSurvivalDataset(
    val_folders, SEG_FOLDER, MODALITIES, img_size=IMG_SIZE
)

train_dataloader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
val_dataloader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=0)


# ==== TRAINING LOOP SKELETON ====
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = ViTSurvivalModel(img_size=IMG_SIZE, in_channels=len(MODALITIES)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

best_cindex = 0  # or float('-inf') for C-index, or float('inf') for loss


resume = True  # Set to True to resume, False to start fresh
checkpoint_path = "vit_survival_epoch10.pt"  # Example: change as needed

start_epoch = 0
best_cindex = 0
'''
if resume and os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_cindex = checkpoint['best_cindex']
    print(f"Resumed from epoch {start_epoch}, best_cindex={best_cindex:.4f}")
else:
    print("Starting training from scratch.")

for epoch in range(30):
    model.train()
    for i, (X, y_time, y_event, seg) in enumerate(train_dataloader):
        X = X.to(device)                  # (batch, channels, X, Y, Z)
        y_time = y_time.to(device)
        y_event = y_event.to(device)
        risk_pred = model(X)              # (batch,)
        # Placeholder loss, use Cox/DeepSurv for real survival
        #loss = risk_pred.mean() 
        # y_time: survival times (shape [B]), y_event: events (1=death, 0=censored)
        loss = cox_loss_fn(risk_pred, y_time, y_event)
          # Dummy: replace with real survival loss!
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch}, Batch {i}, Loss: {loss.item():.4f}")
    #torch.save(model.state_dict(), f"vit_survival_epoch{epoch}.pt") 
    torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'best_cindex': best_cindex
}, f"vit_survival_epoch{epoch}.pt")

        # break  # Uncomment to just test 1 batch
    
    # ---- VALIDATION (at end of epoch) ----
    model.eval()
    all_pred, all_time, all_event = [], [], []
    with torch.no_grad():
        for X, y_time, y_event, seg in val_dataloader:
            X = X.to(device)
            risk_pred = model(X)
            all_pred.append(risk_pred.cpu())
            all_time.append(y_time)
            all_event.append(y_event)
    # Concatenate all
    all_pred = torch.cat(all_pred).numpy()
    all_time = torch.cat(all_time).numpy()
    all_event = torch.cat(all_event).numpy()
    # Compute C-index (using pycox or lifelines)
    from pycox.evaluation import EvalSurv
    import pandas as pd
    ev = EvalSurv(
        pd.Series(all_pred, index=np.arange(len(all_pred))),
        all_time,
        all_event,
        censor_surv='km'
    )
    cindex = concordance_index(all_time, -all_pred, all_event)
    print(f"Epoch {epoch}, Validation C-index: {cindex:.4f}")
    #cindex = ev.concordance_td('antolini')
    #print(f"Epoch {epoch}, Validation C-index: {cindex:.4f}")

    # ---- BEST MODEL CHECKPOINTING ----
    if cindex > best_cindex:
        best_cindex = cindex
        torch.save(model.state_dict(), "best_vit_survival.pt")
        print(f"Best model updated at epoch {epoch}, C-index: {cindex:.4f}")

    # (Optional) Save every epoch if you want as backup
    torch.save(model.state_dict(), f"vit_survival_epoch{epoch}.pt")
print("Done!")

'''





test_dataset = GBMSurvivalDataset(
    val_folders, SEG_FOLDER, MODALITIES, img_size=IMG_SIZE
)
test_dataloader = DataLoader(test_dataset, batch_size=2, shuffle=False, num_workers=0)



model = ViTSurvivalModel(img_size=IMG_SIZE, in_channels=len(MODALITIES)).to(device)
#checkpoint = torch.load("best_vit_survival.pt", map_location=device)


#checkpoint = torch.load("best_vit_survival.pt", map_location=device)
#print("Checkpoint keys:", checkpoint.keys())

checkpoint = torch.load("best_vit_survival.pt", map_location=device)
model.load_state_dict(checkpoint)
model.eval()



all_pred, all_time, all_event = [], [], []
with torch.no_grad():
    for X, y_time, y_event, seg in test_dataloader:
        X = X.to(device)
        risk_pred = model(X)
        all_pred.append(risk_pred.cpu())
        all_time.append(y_time)
        all_event.append(y_event)

all_pred = torch.cat(all_pred).numpy()
all_time = torch.cat(all_time).numpy()
all_event = torch.cat(all_event).numpy()

from lifelines.utils import concordance_index
test_cindex = concordance_index(all_time, -all_pred, all_event)
print(f"Test C-index: {test_cindex:.4f}")



import numpy as np

# High risk: predicted score > median
risk_group = all_pred > np.median(all_pred)  # Boolean array




from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt

kmf = KaplanMeierFitter()

plt.figure(figsize=(7, 5))

for label, group in zip(['Low risk', 'High risk'], [~risk_group, risk_group]):
    kmf.fit(all_time[group], all_event[group], label=label)
    kmf.plot_survival_function()

plt.title("Kaplan-Meier Survival by Predicted Risk Group")
plt.xlabel("Time (days)")
plt.ylabel("Survival probability")
plt.legend()
plt.grid(True)
plt.show()


from lifelines.statistics import logrank_test

results = logrank_test(
    all_time[risk_group], all_time[~risk_group],
    all_event[risk_group], all_event[~risk_group]
)
print("Logrank p-value:", results.p_value)



import matplotlib.pyplot as plt
n_low = np.sum(~risk_group)
n_high = np.sum(risk_group)
print(f"Low risk group: {n_low} patients")
print(f"High risk group: {n_high} patients")

plt.figure(figsize=(4,4))
plt.bar(['Low risk', 'High risk'], [n_low, n_high], color=['royalblue','orangered'])
plt.ylabel('Number of patients')
plt.title('Patient count by risk group')
plt.tight_layout()
plt.show()


from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt

kmf = KaplanMeierFitter()

plt.figure(figsize=(8, 6))
colors = {'Low risk':'royalblue', 'High risk':'orangered'}

for label, group in zip(['Low risk', 'High risk'], [~risk_group, risk_group]):
    kmf.fit(all_time[group], all_event[group], label=f"{label} (n={np.sum(group)})")
    ax = kmf.plot_survival_function(
        ci_show=True, 
        linewidth=2.5, 
        color=colors[label]
    )

plt.title("Kaplan-Meier Survival by Predicted Risk Group", fontsize=15)
plt.xlabel("Time (days)", fontsize=13)
plt.ylabel("Survival probability", fontsize=13)
plt.legend(fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


plt.figure(figsize=(5,4))
plt.hist(all_pred[~risk_group], alpha=0.7, color='royalblue', label=f'Low risk (n={n_low})')
plt.hist(all_pred[risk_group], alpha=0.7, color='orangered', label=f'High risk (n={n_high})')
plt.xlabel("Predicted Risk Score")
plt.ylabel("Number of patients")
plt.title("Distribution of Predicted Risk Scores")
plt.legend()
plt.tight_layout()
plt.show()


###### Feature Importance ########




import torch
import matplotlib.pyplot as plt
import numpy as np

def get_attention_rollout(model, x):
    attention_maps = []
    def hook_fn(module, input, output):
        attention_maps.append(output.detach().cpu())
    handles = []
    for blk in model.vit.blocks:
        h = blk.attn.register_forward_hook(hook_fn)
        handles.append(h)
    with torch.no_grad():
        _ = model.vit(x)
    # Stack all [num_layers, batch, heads, tokens, tokens]
    attns = torch.stack(attention_maps)    # [L, B, H, N, N]
    attns = attns.mean(2)                  # average over heads: [L, B, N, N]
    attn_rollout = attns.mean(0)[0]        # average over layers, take batch 0: [N, N]
    
    for h in handles: h.remove()
    return attn_rollout  # [N, N]

# Grab the first batch from the test dataloader
test_iter = iter(test_dataloader)
img_batch, times, events, segs = next(test_iter)

img = img_batch[0].unsqueeze(0).to(device)  # (1, C, X, Y, Z)
mid_slice = img.shape[2] // 2
slice_img = img[0, 0, mid_slice, :, :].cpu().numpy()  # First modality, middle axial slice

# Get attention rollout (N, N)
attn_map = get_attention_rollout(model, img)
# Only keep patch-to-patch attention (remove class token if present)
if attn_map.shape[0] == ((img.shape[-1] // 16) ** 2 + 1):
    attn_map = attn_map[1:, 1:]  # remove class token
num_patches = img.shape[-1] // 16  # 128 // 16 = 8
# For 2D visualization: collapse to mean attention per patch (mean over rows)
attn_1d = attn_map.mean(0)  # average over all tokens
print("attn_map shape:", attn_map.shape)        # Should be (N, N)
attn_1d = attn_map.mean(0)
print("attn_1d shape:", attn_1d.shape)          # Should be (N,)
num_patches = img.shape[-1] // 16               # if patch size = 16, and image size = 128 --> 8
print("num_patches:", num_patches)

print("attn_map.shape:", attn_map.shape)  # Should be [num_patches**2]
num_patches = int(np.sqrt(attn_map.numel()))
print("num_patches per side:", num_patches)

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

# --- Assuming attn_map is [256], img.shape[-1] == 128 (image size), patch_size == 8
num_patches = int(np.sqrt(attn_map.numel()))   # 16
attn_2d = attn_map.reshape(num_patches, num_patches)

# Upsample attention heatmap to full slice resolution
upsample_factor = img.shape[-1] // num_patches   # 128 // 16 = 8
attn_img_upsampled = zoom(attn_2d, upsample_factor, order=1)

# Select the image slice to overlay (e.g., central slice of first modality)
mid_slice = img.shape[2] // 2
slice_img = img[0, 0, mid_slice, :, :].cpu().numpy()

plt.figure(figsize=(7,5))
plt.imshow(slice_img, cmap='gray', alpha=0.8)
plt.imshow(attn_img_upsampled, cmap='hot', alpha=0.45)
plt.colorbar(label="Attention")
plt.title("ViT Attention Heatmap Overlay (Central Axial Slice)")
plt.axis('off')
plt.tight_layout()
plt.show()





all_test_attn_maps = []  # This will store one attention vector per test subject

for img_batch, times, events, segs in test_dataloader:
    # (Assume batch size is 1; if not, iterate within batch)
    for i in range(img_batch.shape[0]):
        img = img_batch[i].unsqueeze(0).to(device)  # (1, C, X, Y, Z)
        attn_map = get_attention_rollout(model, img)
        # Make sure attn_map is 1D, e.g., shape (256,)
        if attn_map.ndim > 1:
            attn_map = attn_map.flatten()
        all_test_attn_maps.append(attn_map.cpu().numpy())

freq_map = np.zeros((16, 16))
for attn_map in all_test_attn_maps:  # List of 256-long vectors from each subject
    top5 = np.argsort(attn_map)[::-1][:5]
    for idx in top5:
        row, col = divmod(idx, 16)
        freq_map[row, col] += 1

plt.figure(figsize=(7,6))
plt.imshow(freq_map, cmap='hot')
plt.colorbar(label="Frequency (Top 5 Attention)")
plt.title("Hotspot Map: Most Attended Patches Across Test Set")
plt.xlabel("Patch Column")
plt.ylabel("Patch Row")
plt.tight_layout()
plt.show()




freq_map = np.zeros((16, 16))
for attn_map in all_test_attn_maps:  # List of 256-long vectors from each subject
    top5 = np.argsort(attn_map)[::-1][:20]
    for idx in top5:
        row, col = divmod(idx, 16)
        freq_map[row, col] += 1

plt.figure(figsize=(7,6))
plt.imshow(freq_map, cmap='hot')
plt.colorbar(label="Frequency (Top 50 Attention)")
plt.title("Hotspot Map: Most Attended Patches Across Test Set")
plt.xlabel("Patch Column")
plt.ylabel("Patch Row")
plt.tight_layout()
plt.show()


freq_map = np.zeros((16, 16))
for attn_map in all_test_attn_maps:  # List of 256-long vectors from each subject
    top5 = np.argsort(attn_map)[::-1][:50]
    for idx in top5:
        row, col = divmod(idx, 16)
        freq_map[row, col] += 1

plt.figure(figsize=(7,6))
plt.imshow(freq_map, cmap='hot')
plt.colorbar(label="Frequency (Top 50 Attention)")
plt.title("Hotspot Map: Most Attended Patches Across Test Set")
plt.xlabel("Patch Column")
plt.ylabel("Patch Row")
plt.tight_layout()
plt.show()


