import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm

# ============ CONFIG ============
DATA_DIR = "dataset"
SAVE_PATH = "models/mobilenetv2_lora_manual.pt"
BATCH_SIZE = 2
EPOCHS = 5
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============ DATA ============
train_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
val_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_dir = os.path.join(DATA_DIR, "train")
val_dir = os.path.join(DATA_DIR, "val")

train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
val_ds = datasets.ImageFolder(val_dir, transform=val_tfms)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

print(f"✅ Dataset loaded: {len(train_ds)} train | {len(val_ds)} val | Classes: {train_ds.classes}")

# ============ LORA MODULE ============
class LoRAConv2d(nn.Module):
    def __init__(self, orig_conv, r=4, alpha=8):
        super().__init__()
        self.orig = orig_conv
        self.r = r
        self.alpha = alpha

        in_channels = orig_conv.in_channels
        out_channels = orig_conv.out_channels
        stride = orig_conv.stride
        padding = orig_conv.padding
        groups = orig_conv.groups

        # LoRA path mirrors stride and padding of original conv
        self.lora_A = nn.Conv2d(
            in_channels, r, kernel_size=1, stride=stride,
            padding=0, bias=False, groups=1
        )
        self.lora_B = nn.Conv2d(
            r, out_channels, kernel_size=1, stride=1,
            padding=0, bias=False, groups=1
        )

        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)

        self.scaling = alpha / r

    def forward(self, x):
        out = self.orig(x)
        lora_out = self.lora_B(self.lora_A(x)) * self.scaling

        # Fix potential shape mismatch
        if lora_out.shape != out.shape:
            lora_out = torch.nn.functional.interpolate(
                lora_out, size=out.shape[2:], mode="nearest"
            )
        return out + lora_out


# ============ MODEL ============
base_model = models.mobilenet_v2(pretrained=True)
base_model.classifier[1] = nn.Linear(base_model.last_channel, len(train_ds.classes))

# Freeze most weights except classifier
for name, param in base_model.named_parameters():
    param.requires_grad = False

# Apply LoRA to Conv2d layers
for name, module in base_model.features.named_modules():
    if isinstance(module, nn.Conv2d) and module.groups == 1:
        parent = base_model.features
        parts = name.split('.')
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], LoRAConv2d(module))
print("🔍 LoRA manually applied to convolution layers.")

base_model = base_model.to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, base_model.parameters()), lr=LR)

# ============ TRAIN LOOP ============
for epoch in range(EPOCHS):
    base_model.train()
    running_loss = 0
    correct = 0
    total = 0

    loop = tqdm(train_dl, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for imgs, labels in loop:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = base_model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        loop.set_postfix(loss=running_loss / (len(loop) + 1))

    acc = 100. * correct / total
    print(f"✅ Epoch {epoch+1} - Loss: {running_loss:.3f} | Train Acc: {acc:.2f}%")

    # Validation
    base_model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for imgs, labels in val_dl:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = base_model(imgs)
            _, preds = outputs.max(1)
            val_correct += preds.eq(labels).sum().item()
            val_total += labels.size(0)
    val_acc = 100. * val_correct / val_total
    print(f"🎯 Validation Accuracy: {val_acc:.2f}%")

# ============ SAVE ============
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
torch.save(base_model.state_dict(), SAVE_PATH)
print(f"💾 Model saved to {SAVE_PATH}")
