# reproduce_paper_exact_final.py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.io import loadmat
from scipy.signal import stft, butter, filtfilt, iirnotch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pywt
import gc

# ---------- Exact preprocessing from paper Section 3.2 ----------
def preprocess_channel(sig, fs=2000):
    # Notch 50Hz
    b, a = iirnotch(50, Q=30, fs=fs)
    sig = filtfilt(b, a, sig)
    # Lowpass 500Hz
    b, a = butter(4, 500, 'low', fs=fs)
    sig = filtfilt(b, a, sig)
    # Wavelet denoise (db4, level 4)
    coeffs = pywt.wavedec(sig, 'db4', level=4)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(sig)))
    coeffs = [coeffs[0]] + [pywt.threshold(c, thr, 'soft') for c in coeffs[1:]]
    rec = pywt.waverec(coeffs, 'db4')
    # Ensure same length (pywt may add extra sample)
    return rec[:len(sig)]

# ---------- Dataset with full sliding windows (paper style) ----------
class PaperDataset(Dataset):
    def __init__(self, data_path, subjects, reps, augment=False):
        self.samples = []
        self.augment = augment
        # Fixed global label mapping for NinaPro DB2 (0-48)
        # E1: original 1-12 → 0-11
        # E2: original 13-29 → 12-28
        # E3: original 30-49 → 29-48
        label_ranges = {
            'E1': (1, 12, 0),
            'E2': (13, 29, 12),
            'E3': (30, 49, 29)
        }
        for ex, (g_start, g_end, offset) in label_ranges.items():
            for subj in subjects:
                fname = Path(data_path) / f"DB2_s{subj}" / f"S{subj}_{ex}_A1.mat"
                if not fname.exists():
                    continue
                mat = loadmat(fname)
                emg = mat['emg']
                stim = mat['restimulus'].flatten()
                rerep = mat['rerepetition'].flatten() if 'rerepetition' in mat else None
                for g in range(g_start, g_end+1):
                    if rerep is not None:
                        idx = np.where((stim == g) & np.isin(rerep, reps))[0]
                    else:
                        idx = np.where(stim == g)[0]
                    if len(idx) == 0:
                        continue
                    # Use ALL possible windows (sliding with stride 50ms = 100 samples)
                    stride = 100  # samples (50ms)
                    # Take every `stride`-th index
                    chosen = idx[::stride]
                    for i in chosen:
                        if i + 600 <= emg.shape[0]:
                            self.samples.append((emg[i:i+600], offset + (g - g_start)))
        print(f"Subjects {subjects}, reps {reps}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        win, label = self.samples[idx]
        # Preprocess each channel
        proc = np.zeros_like(win)
        for ch in range(12):
            proc[:, ch] = preprocess_channel(win[:, ch])
        # STFT
        specs = []
        for ch in range(12):
            _, _, Zxx = stft(proc[:, ch], fs=2000, nperseg=128, noverlap=96)
            specs.append(np.abs(Zxx))
        spec = np.stack(specs)  # (12, 65, 19)
        # Normalize
        spec = (spec - spec.mean()) / (spec.std() + 1e-8)
        # Augmentation (random masking)
        if self.augment and np.random.rand() > 0.5:
            spec_t = torch.from_numpy(spec)
            freq_mask = torch.randperm(65)[:6]   # 10% of 65
            time_mask = torch.randperm(19)[:3]   # 15% of 19
            spec_t[:, freq_mask, :] = 0
            spec_t[:, :, time_mask] = 0
            spec = spec_t.numpy()
        return torch.FloatTensor(spec), torch.LongTensor([label])[0]

# ---------- DSRANet Model (exact architecture from paper) ----------
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_c, out_c, k, p):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, k, padding=p, groups=in_c)
        self.pw = nn.Conv2d(in_c, out_c, 1)
    def forward(self, x):
        return self.pw(self.dw(x))

class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c, dropout_rate=0.3):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(in_c, out_c, 3, 1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.silu = nn.SiLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout_rate)
        self.conv2 = DepthwiseSeparableConv(out_c, out_c, 3, 1)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.downsample = nn.Sequential(
            DepthwiseSeparableConv(in_c, out_c, 1, 0),
            nn.BatchNorm2d(out_c)
        )
    def forward(self, x):
        identity = x
        out = self.conv1(x); out = self.bn1(out); out = self.silu(out); out = self.dropout(out)
        out = self.conv2(out); out = self.bn2(out)
        out += self.downsample(identity)
        return self.silu(out)

class MACA(nn.Module):
    def __init__(self, in_c, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv_freq = DepthwiseSeparableConv(in_c, in_c, (kernel_size, 1), (padding, 0))
        self.conv_time = DepthwiseSeparableConv(in_c, in_c, (1, kernel_size), (0, padding))
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_c, in_c // 2),
            nn.SiLU(inplace=True),
            nn.Linear(in_c // 2, in_c)
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        attn = self.sigmoid(self.conv_freq(x)) * self.sigmoid(self.conv_time(x))
        out = x * attn
        se = self.sigmoid(self.fc(self.global_pool(x).view(x.size(0), -1))).view(x.size(0), -1, 1, 1)
        return out * se

class DSRANet(nn.Module):
    def __init__(self, num_classes=49):
        super().__init__()
        self.initial = nn.Sequential(
            DepthwiseSeparableConv(12, 32, 3, 1),
            nn.BatchNorm2d(32), nn.SiLU(inplace=True)
        )
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 64, 0.5),
            nn.MaxPool2d((2,1)),
            MACA(64)
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(64, 128, 0.4),
            nn.MaxPool2d((2,1)),
            MACA(128)
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(128, 256, 0.3),
            nn.MaxPool2d((2,1)),
            MACA(256)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.initial(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.classifier(x)

# ---------- Train one subject ----------
def train_subject(subj, data_path, device, epochs=150):
    train_reps = [1,3,4,6]
    val_reps = [2,5]
    print(f"\n========== Training subject {subj} ==========")
    train_ds = PaperDataset(data_path, [subj], train_reps, augment=True)
    val_ds   = PaperDataset(data_path, [subj], val_reps, augment=False)
    if len(train_ds) == 0 or len(val_ds) == 0:
        print(f"Skipping subject {subj} – no data.")
        return None
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4)
    model = DSRANet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss()
    best_val = 0
    for epoch in range(epochs):
        model.train()
        corr, tot = 0, 0
        loop = tqdm(train_loader, desc=f"Subj {subj} Epoch {epoch+1}")
        for x, y in loop:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            _, pred = out.max(1)
            tot += y.size(0)
            corr += (pred == y).sum().item()
            loop.set_postfix(loss=loss.item(), acc=100*corr/tot)
        train_acc = 100 * corr / tot
        model.eval()
        corr, tot = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                _, pred = out.max(1)
                tot += y.size(0)
                corr += (pred == y).sum().item()
        val_acc = 100 * corr / tot
        scheduler.step(val_acc)
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), f'subj{subj}_best.pth')
        print(f"Subj {subj} epoch {epoch+1}: Train Acc = {train_acc:.2f}%, Val Acc = {val_acc:.2f}%")
    return best_val

# ---------- Main ----------
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    data_path = Path('/home/haseeb/dsranet')
    # For full reproduction, use subjects 1-40. For quick test, use 1-3
    subjects = range(1, 41)   # <-- change to range(1,4) for quick test
    accuracies = []
    for subj in subjects:
        acc = train_subject(subj, data_path, device, epochs=150)
        if acc is not None:
            accuracies.append(acc)
    if accuracies:
        avg = np.mean(accuracies)
        print(f"\n🎯 Average accuracy over {len(accuracies)} subjects: {avg:.2f}% (Paper: 92.13%)")
        if avg >= 90:
            print("✅ Successfully reproduced paper accuracy!")
        else:
            print("⚠️ Below paper. Try increasing epochs or check data.")
    else:
        print("No subjects trained.")

if __name__ == '__main__':
    main()
