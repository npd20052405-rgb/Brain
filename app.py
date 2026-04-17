"""
Brain Tumor MRI Classifier — Streamlit App
Đặt file này tại: C:\\Users\\npd20\\Downloads\\ThayBao_Brain_v3\\app.py
Chạy: streamlit run app.py
"""

import streamlit as st
import torch
import torch.nn as nn
import timm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm_module
import cv2
import json
import io
import time
from pathlib import Path
from PIL import Image
import torchvision.transforms as T

# ── XAI imports ───────────────────────────────────────────────
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from lime import lime_image
from skimage.segmentation import mark_boundaries
import shap

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
PROJECT_DIR   = Path(r"C:\Users\npd20\Downloads\ThayBao_Brain_v3")
CKPT_DIR      = PROJECT_DIR / "checkpoints"
META_DIR      = PROJECT_DIR / "artifacts"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMG_SIZE      = 224
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_COLORS = {
    "glioma"     : "#E74C3C",
    "meningioma" : "#3498DB",
    "notumor"    : "#2ECC71",
    "pituitary"  : "#F39C12",
}
CLASS_LABELS = {
    "glioma"     : "🔴 Glioma",
    "meningioma" : "🔵 Meningioma",
    "notumor"    : "🟢 Không có u",
    "pituitary"  : "🟡 Pituitary",
}

GRADCAM_SUPPORTED = {"efficientnet", "densenet", "swin", "vit"}
MODEL_DISPLAY = {
    "efficientnet" : "EfficientNet-B0",
    "densenet"     : "DenseNet121",
    "cnn_cbam_vit" : "CNN+CBAM+ViT",
    "vit"          : "ViT-Small",
    "swin"         : "Swin-Tiny",
    "levit"        : "LeViT-128",
}

# ─────────────────────────────────────────────────────────────
# STREAMLIT PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Brain Tumor MRI Classifier",
    page_icon   = "🧠",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# White background CSS
st.markdown("""
<style>
    .stApp { background-color: #FFFFFF; }
    .main  { background-color: #FFFFFF; }
    .block-container { padding-top: 1.5rem; background-color: #FFFFFF; }
    .metric-card {
        background: #F8F9FA;
        border-radius: 12px;
        padding: 16px 20px;
        border-left: 5px solid;
        margin-bottom: 10px;
    }
    .pred-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 1.1rem;
        color: white;
        margin: 4px 0;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 700;
        color: #2C3E50;
        border-bottom: 2px solid #ECF0F1;
        padding-bottom: 6px;
        margin-top: 20px;
        margin-bottom: 12px;
    }
    .stDataFrame { background-color: #FFFFFF; }
    div[data-testid="stSidebar"] { background-color: #F4F6F9; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# MODEL DEFINITIONS (copy từ notebook)
# ─────────────────────────────────────────────────────────────
class ChannelAttention(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.fc  = nn.Sequential(
            nn.Linear(in_ch, in_ch // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_ch // reduction, in_ch, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        b, c, _, _ = x.shape
        a = self.fc(self.avg(x).view(b, c))
        m = self.fc(self.max(x).view(b, c))
        return x * self.sigmoid((a + m).view(b, c, 1, 1))

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx  = x.max(dim=1, keepdim=True).values
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))

class CBAM(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(in_ch, reduction)
        self.sa = SpatialAttention()
    def forward(self, x):
        return self.sa(self.ca(x))

class CNNCBAMViT(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        cnn_base   = timm.create_model("efficientnet_b0", pretrained=False, features_only=True)
        self.cnn   = cnn_base
        cnn_out_ch = cnn_base.feature_info[-1]["num_chs"]
        self.cbam  = CBAM(cnn_out_ch)
        self.vit_dim = 192
        self.proj    = nn.Conv2d(cnn_out_ch, self.vit_dim, kernel_size=1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.vit_dim, nhead=6, dim_feedforward=768,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, self.vit_dim))
        self.head        = nn.Sequential(
            nn.LayerNorm(self.vit_dim),
            nn.Linear(self.vit_dim, num_classes)
        )
    def forward(self, x):
        feats  = self.cnn(x)[-1]
        feats  = self.cbam(feats)
        feats  = self.proj(feats)
        B,C,H,W = feats.shape
        tokens = feats.flatten(2).transpose(1,2)
        cls    = self.cls_token.expand(B,-1,-1)
        tokens = torch.cat([cls, tokens], dim=1)
        out    = self.transformer(tokens)
        return self.head(out[:, 0])

def build_model(name, num_classes=4):
    if name == "vit":
        m = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=num_classes)
    elif name == "levit":
        m = timm.create_model("levit_128", pretrained=False, num_classes=num_classes)
    elif name == "swin":
        m = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=num_classes)
    elif name == "densenet":
        m = timm.create_model("densenet121", pretrained=False, num_classes=num_classes)
    elif name == "efficientnet":
        m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=num_classes)
    elif name == "cnn_cbam_vit":
        m = CNNCBAMViT(num_classes=num_classes)
    return m

# ─────────────────────────────────────────────────────────────
# TRANSFORM & PREPROCESSING
# ─────────────────────────────────────────────────────────────
val_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

def get_brain_mask(img_np):
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bg_mask = np.zeros((H+2, W+2), dtype=np.uint8)
    for pt in [(0,0),(0,W-1),(H-1,0),(H-1,W-1)]:
        cv2.floodFill(otsu.copy(), bg_mask, (pt[1], pt[0]), 128)
    bg    = (bg_mask[1:-1, 1:-1] == 1).astype(np.uint8) * 255
    brain = cv2.bitwise_not(bg)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11,11))
    brain  = cv2.morphologyEx(brain, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(brain)
    if n > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        brain   = (labels == largest).astype(np.uint8) * 255
    return brain

def remove_background(img_np, fill=128):
    mask   = get_brain_mask(img_np)
    result = img_np.copy()
    for c in range(3):
        result[:,:,c][mask == 0] = fill
    return result

def preprocess_image(pil_img):
    img_224 = np.array(pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
    tensor  = val_transform(Image.fromarray(img_224)).unsqueeze(0).to(DEVICE)
    return img_224, tensor

# ─────────────────────────────────────────────────────────────
# LOAD MODELS (cached)
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_all_models():
    _MODEL_NAMES = ["efficientnet", "densenet", "cnn_cbam_vit", "vit", "swin", "levit"]
    models = {}
    class_mapping = json.load(open(META_DIR / "class_mapping.json"))
    idx2class = {int(k): v for k, v in class_mapping["idx2class"].items()}

    for name in _MODEL_NAMES:
        ckpt_path = CKPT_DIR / f"{name}_best.pt"
        if not ckpt_path.exists():
            continue
        m    = build_model(name).to(DEVICE)
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        models[name] = {"model": m, "val_f1": ckpt.get("val_f1", 0)}
    return models, idx2class

# ─────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────
def predict(model, tensor):
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return probs

# ─────────────────────────────────────────────────────────────
# XAI: ATTENTION ROLLOUT (ViT)
# ─────────────────────────────────────────────────────────────
def attention_rollout_vit(model, tensor):
    """
    Attention Rollout cho ViT — dùng register_forward_hook
    hook vào qkv projection để tính attention weights thủ công.
    Tương thích với timm ViT có attn_mask.
    """
    attention_maps = []
    hooks = []

    def make_hook(attn_module):
        def hook_fn(module, input, output):
            # input[0] shape: (B, N, C)
            x = input[0]
            B, N, C = x.shape
            num_heads = attn_module.num_heads
            head_dim  = C // num_heads
            scale     = head_dim ** -0.5

            with torch.no_grad():
                qkv = attn_module.qkv(x)                    # (B, N, 3C)
                qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2,0,3,1,4)
                q, k, _ = qkv.unbind(0)                     # each: (B, heads, N, head_dim)
                attn_w  = (q @ k.transpose(-2,-1)) * scale  # (B, heads, N, N)
                attn_w  = attn_w.softmax(dim=-1)             # (B, heads, N, N)
            attention_maps.append(attn_w.detach().cpu())
        return hook_fn

    # Hook vào norm1 output (input của attn)
    for block in model.blocks:
        h = block.attn.register_forward_hook(make_hook(block.attn))
        hooks.append(h)

    with torch.no_grad():
        _ = model(tensor)

    for h in hooks:
        h.remove()

    if not attention_maps:
        return np.zeros((224, 224), dtype=np.float32)

    # Attention Rollout
    result = None
    for attn in attention_maps:
        attn_mean = attn.mean(dim=1)[0]                          # (N, N)
        attn_mean = attn_mean + torch.eye(attn_mean.size(-1))    # residual
        attn_mean = attn_mean / attn_mean.sum(dim=-1, keepdim=True)
        result    = attn_mean if result is None else torch.matmul(attn_mean, result)

    # CLS token → patch tokens
    cls_attn = result[0, 1:]                                     # (196,)
    h = w    = int(cls_attn.size(0) ** 0.5)                      # 14×14
    attn_map = cls_attn.reshape(h, w).numpy()
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

    import cv2
    attn_map = cv2.resize(attn_map, (224, 224))
    return attn_map
def run_gradcam(model, model_name, tensor, class_idx):
    if model_name == "efficientnet":
        cam = GradCAM(
            model         = model,
            target_layers = [model.conv_head],
        )
    elif model_name == "densenet":
        cam = GradCAM(
            model         = model,
            target_layers = [model.features.denseblock4.denselayer16.conv2],
        )
    elif model_name == "vit":
        def reshape_vit(t):
            B, N, C = t.shape
            h = w   = int((N - 1) ** 0.5)
            return t[:, 1:, :].reshape(B, h, w, C).permute(0, 3, 1, 2)
        cam = GradCAM(
            model             = model,
            target_layers     = [model.blocks[-1].norm1],
            reshape_transform = reshape_vit,
        )
    elif model_name == "swin":
        # Cấu hình gốc — tốt nhất dù có grid nhẹ
        def reshape_swin(t, h=7, w=7):
            B, N, C = t.shape
            return t.reshape(B, h, w, C).permute(0, 3, 1, 2)
        cam = GradCAM(
            model             = model,
            target_layers     = [model.layers[-1].blocks[-1].norm2],
            reshape_transform = reshape_swin,
        )
    elif model_name in ["levit", "cnn_cbam_vit"]:
        # Không hỗ trợ Grad-CAM
        return None
    else:
        return None

    grayscale = cam(
        input_tensor = tensor,
        targets      = [ClassifierOutputTarget(class_idx)]
    )[0]
    return grayscale

def overlay_gradcam(img_np, cam_mask, alpha=0.5):
    img_f   = img_np.astype(np.float32) / 255.0
    heatmap = cm_module.jet(cam_mask)[:,:,:3]
    overlay = (1-alpha)*img_f + alpha*heatmap
    return np.clip(overlay, 0, 1)

# ─────────────────────────────────────────────────────────────
# XAI: LIME
# ─────────────────────────────────────────────────────────────
def run_lime(model, img_masked_np, class_idx):
    def lime_predict(images):
        batch = []
        for img in images:
            pil = Image.fromarray(img.astype(np.uint8))
            t   = val_transform(pil)
            batch.append(t)
        batch = torch.stack(batch).to(DEVICE)
        with torch.no_grad():
            probs = torch.softmax(model(batch), dim=1).cpu().numpy()
        return probs

    explainer   = lime_image.LimeImageExplainer(random_state=42)
    explanation = explainer.explain_instance(
        image         = img_masked_np,
        classifier_fn = lime_predict,
        top_labels    = 4,
        hide_color    = None,
        num_samples   = 800,
        random_seed   = 42,
    )
    temp, mask = explanation.get_image_and_mask(
        label         = class_idx,
        positive_only = True,
        num_features  = 12,
        hide_rest     = False,
    )
    return mark_boundaries(temp / 255.0, mask)

# ─────────────────────────────────────────────────────────────
# XAI: SHAP
# ─────────────────────────────────────────────────────────────
def run_shap(model, tensor, class_idx, background_tensors):
    explainer = shap.GradientExplainer(model, background_tensors)
    shap_v    = explainer.shap_values(tensor)
    # shape: (1, 3, 224, 224, 4)
    sv        = shap_v[0][:,:,:, class_idx]   # (3, 224, 224)
    sv_mean   = np.abs(sv.mean(axis=0))
    sv_norm   = (sv_mean - sv_mean.min()) / (sv_mean.max() - sv_mean.min() + 1e-8)
    return sv_norm

@st.cache_resource
def get_shap_background(_models_dict):
    """Tạo background tensors cho SHAP từ 10 ảnh cứng."""
    bg = []
    split_df = pd.read_csv(META_DIR / "split_clean.csv")
    sample   = split_df[split_df["new_split"]=="train"].sample(10, random_state=42)
    for _, row in sample.iterrows():
        try:
            pil = Image.open(row["filepath"]).convert("RGB")
            arr = np.array(pil.resize((224,224)))
            arr = remove_background(arr)
            t   = val_transform(Image.fromarray(arr))
            bg.append(t)
        except:
            pass
    return torch.stack(bg).to(DEVICE) if bg else None

# ─────────────────────────────────────────────────────────────
# PLOT helper
# ─────────────────────────────────────────────────────────────
def fig_to_pil(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor="white", dpi=120)
    buf.seek(0)
    return Image.open(buf)

def prob_bar_fig(probs, idx2class, pred_idx):
    classes = [idx2class[i] for i in range(4)]
    colors  = [CLASS_COLORS[c] for c in classes]
    fig, ax = plt.subplots(figsize=(4, 2.2), facecolor="white")
    bars = ax.barh(classes, probs * 100, color=colors, edgecolor="none", height=0.55)
    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{p*100:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Confidence (%)", fontsize=8)
    ax.set_facecolor("white")
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    return fig

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/brain.png", width=64)
    st.title("🧠 Brain Tumor\nMRI Classifier")
    st.markdown("---")

    mode = st.radio(
        "**Chế độ**",
        ["🔬 Kiểm tra từng ảnh", "📂 Dự đoán hàng loạt"],
        index=0,
    )
    st.markdown("---")

    st.markdown("**Thiết bị**")
    st.info(f"{'🟢 GPU: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else '🟡 CPU'}")

    st.markdown("**Các lớp phân loại**")
    for cls, label in CLASS_LABELS.items():
        st.markdown(f"- {label}")

    st.markdown("---")
    st.caption("v1.0 — Swin-Tiny (best model)")

# ─────────────────────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────────────────────
with st.spinner("⏳ Đang tải models..."):
    all_models, idx2class = load_all_models()
    classes = [idx2class[i] for i in range(4)]

if not all_models:
    st.error("❌ Không tìm thấy checkpoint. Kiểm tra thư mục: " + str(CKPT_DIR))
    st.stop()

# ═════════════════════════════════════════════════════════════
# MODE 1: SINGLE IMAGE
# ═════════════════════════════════════════════════════════════
if mode == "🔬 Kiểm tra từng ảnh":

    st.markdown("## 🔬 Kiểm tra từng ảnh MRI")
    st.markdown("Tải lên ảnh MRI để phân loại và giải thích bằng XAI.")

    col_upload, col_settings = st.columns([2, 1])

    with col_upload:
        uploaded = st.file_uploader(
            "📤 Tải ảnh MRI (JPG/PNG)",
            type=["jpg","jpeg","png"],
            accept_multiple_files=False,
        )

    with col_settings:
        sel_model = st.selectbox(
            "🤖 Chọn model",
            options=list(all_models.keys()),
            format_func=lambda x: MODEL_DISPLAY[x],
            index=list(all_models.keys()).index("swin") if "swin" in all_models else 0,
        )
        show_xai = st.checkbox("🔍 Hiển thị XAI", value=True)
        if show_xai:
            xai_methods = st.multiselect(
                "Phương pháp XAI",
                ["Grad-CAM", "LIME", "SHAP"],
                default=["Grad-CAM"],
            )
        compare_all = st.checkbox("📊 So sánh tất cả 6 model", value=False)

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        img_224, tensor = preprocess_image(pil_img)

        # ── Prediction ────────────────────────────────────────
        model_obj = all_models[sel_model]["model"]
        probs     = predict(model_obj, tensor)
        pred_idx  = int(np.argmax(probs))
        pred_cls  = idx2class[pred_idx]
        conf      = probs[pred_idx]

        # ── Layout ────────────────────────────────────────────
        c1, c2, c3 = st.columns([1, 1.2, 1.8])

        with c1:
            st.markdown('<div class="section-header">📷 Ảnh gốc</div>',
                        unsafe_allow_html=True)
            st.image(pil_img, use_container_width=True)

        with c2:
            st.markdown('<div class="section-header">🎯 Kết quả dự đoán</div>',
                        unsafe_allow_html=True)
            color = CLASS_COLORS[pred_cls]
            is_tumor = pred_cls != "notumor"

            st.markdown(f"""
            <div class="metric-card" style="border-color:{color}">
                <div style="font-size:0.85rem;color:#7F8C8D">Model: {MODEL_DISPLAY[sel_model]}</div>
                <div class="pred-badge" style="background:{color}">
                    {CLASS_LABELS[pred_cls]}
                </div>
                <div style="font-size:1.6rem;font-weight:800;color:{color}">{conf*100:.1f}%</div>
                <div style="font-size:0.85rem;color:#7F8C8D">độ tin cậy</div>
            </div>
            """, unsafe_allow_html=True)

            if is_tumor:
                st.error("⚠️ Phát hiện nghi ngờ có khối u")
            else:
                st.success("✅ Không phát hiện khối u")

            st.markdown("**Phân phối xác suất:**")
            fig_bar = prob_bar_fig(probs, idx2class, pred_idx)
            st.pyplot(fig_bar, use_container_width=True)
            plt.close(fig_bar)

        with c3:
            if show_xai and xai_methods:
                st.markdown('<div class="section-header">🔍 Giải thích XAI</div>',
                            unsafe_allow_html=True)
                img_masked = remove_background(img_224)

                xai_cols = st.columns(len(xai_methods))

                for xi, method in enumerate(xai_methods):
                    with xai_cols[xi]:
                        st.markdown(f"**{method}**")
                        with st.spinner(f"Đang tính {method}..."):
                            if method == "Grad-CAM":
                                if sel_model not in GRADCAM_SUPPORTED:
                                    st.warning(
                                        f"⚠️ **{MODEL_DISPLAY[sel_model]} không hỗ trợ Grad-CAM**\n\n"
                                        "LeViT và CNN+CBAM+ViT không cho gradient spatial có ý nghĩa.\n\n"
                                        "**Hỗ trợ:** EfficientNet-B0, DenseNet121, Swin-Tiny, ViT-Small"
                                    )
                                elif sel_model == "vit":
                                    # ViT dùng Attention Rollout thay GradCAM thường
                                    with st.spinner("Đang tính Attention Rollout..."):
                                        attn_map    = attention_rollout_vit(model_obj, tensor)
                                        img_msk     = remove_background(img_224)
                                        overlay     = overlay_gradcam(img_msk, attn_map)
                                        fig, axes   = plt.subplots(1, 3, figsize=(7, 2.5),
                                                                   facecolor="white")
                                        axes[0].imshow(img_224); axes[0].axis("off")
                                        axes[0].set_title("Original", fontsize=7)
                                        axes[1].imshow(img_msk); axes[1].axis("off")
                                        axes[1].set_title("Nền đã cắt", fontsize=7)
                                        axes[2].imshow(overlay); axes[2].axis("off")
                                        axes[2].set_title("Attention Rollout", fontsize=7)
                                        plt.tight_layout()
                                        st.pyplot(fig, use_container_width=True)
                                        plt.close(fig)
                                    st.caption("ℹ️ ViT dùng **Attention Rollout** (không phải GradCAM) — phương pháp phù hợp hơn cho Vision Transformer.")
                                else:
                                    gcam = run_gradcam(model_obj, sel_model,
                                                       tensor, pred_idx)
                                    if gcam is not None:
                                        img_masked_gc = remove_background(img_224)
                                        overlay = overlay_gradcam(img_masked_gc, gcam)
                                        fig, axes = plt.subplots(1, 3, figsize=(7, 2.5),
                                                                 facecolor="white")
                                        axes[0].imshow(img_224); axes[0].axis("off")
                                        axes[0].set_title("Original", fontsize=7)
                                        axes[1].imshow(img_masked_gc); axes[1].axis("off")
                                        axes[1].set_title("Nền đã cắt", fontsize=7)
                                        axes[2].imshow(overlay); axes[2].axis("off")
                                        axes[2].set_title("Grad-CAM overlay", fontsize=7)
                                        plt.tight_layout()
                                        st.pyplot(fig, use_container_width=True)
                                        plt.close(fig)

                            elif method == "LIME":
                                lime_img = run_lime(model_obj, img_masked, pred_idx)
                                fig, ax  = plt.subplots(figsize=(3, 3),
                                                        facecolor="white")
                                ax.imshow(lime_img); ax.axis("off")
                                ax.set_title("LIME", fontsize=8)
                                plt.tight_layout()
                                st.pyplot(fig, use_container_width=True)
                                plt.close(fig)

                            elif method == "SHAP":
                                bg = get_shap_background(all_models)
                                if bg is not None:
                                    sv_norm = run_shap(model_obj, tensor,
                                                       pred_idx, bg)
                                    fig, ax = plt.subplots(figsize=(3, 3),
                                                           facecolor="white")
                                    ax.imshow(sv_norm, cmap="hot")
                                    ax.axis("off")
                                    ax.set_title("SHAP", fontsize=8)
                                    plt.tight_layout()
                                    st.pyplot(fig, use_container_width=True)
                                    plt.close(fig)

        # ── Compare all models ─────────────────────────────────
        if compare_all:
            st.markdown("---")
            st.markdown('<div class="section-header">📊 So sánh 6 Model</div>',
                        unsafe_allow_html=True)

            rows = []
            for mname, mdict in all_models.items():
                p   = predict(mdict["model"], tensor)
                pi  = int(np.argmax(p))
                rows.append({
                    "Model"          : MODEL_DISPLAY[mname],
                    "Dự đoán"        : CLASS_LABELS[idx2class[pi]],
                    "Confidence"     : f"{p[pi]*100:.1f}%",
                    "Glioma"         : f"{p[0]*100:.1f}%",
                    "Meningioma"     : f"{p[1]*100:.1f}%",
                    "Không có u"     : f"{p[2]*100:.1f}%",
                    "Pituitary"      : f"{p[3]*100:.1f}%",
                    "Val F1"         : f"{mdict['val_f1']:.4f}",
                })

            df_compare = pd.DataFrame(rows)
            st.dataframe(df_compare, use_container_width=True, hide_index=True)

    else:
        st.info("👆 Tải lên ảnh MRI để bắt đầu phân tích.")
        st.markdown("""
        **Hướng dẫn:**
        1. Chọn ảnh MRI (JPG/PNG) từ máy tính
        2. Chọn model muốn dùng (mặc định: Swin-Tiny — model tốt nhất)
        3. Bật XAI để xem giải thích trực quan
        4. Bật "So sánh 6 model" để xem kết quả tất cả model
        """)


# ═════════════════════════════════════════════════════════════
# MODE 2: BATCH PROCESSING
# ═════════════════════════════════════════════════════════════
else:
    st.markdown("## 📂 Dự đoán hàng loạt")
    st.markdown("Tải lên nhiều ảnh MRI — AI sẽ chạy tất cả 6 model và tổng hợp kết quả.")

    uploaded_batch = st.file_uploader(
        "📤 Tải nhiều ảnh MRI (giữ Ctrl để chọn nhiều file)",
        type=["jpg","jpeg","png"],
        accept_multiple_files=True,
    )

    if uploaded_batch:
        st.markdown(f"**Đã chọn {len(uploaded_batch)} ảnh.**")

        col_opt1, col_opt2, col_opt3 = st.columns(3)
        with col_opt1:
            sel_batch_model = st.selectbox(
                "🤖 Chọn model",
                options=list(all_models.keys()),
                format_func=lambda x: MODEL_DISPLAY[x],
                index=list(all_models.keys()).index("swin") if "swin" in all_models else 0,
                key="batch_model_select"
            )
        with col_opt2:
            conf_threshold = st.slider(
                "Ngưỡng tin cậy tối thiểu (%)", 50, 95, 70
            )
        with col_opt3:
            st.markdown("&nbsp;", unsafe_allow_html=True)
            st.caption(f"Val F1: **{all_models[sel_batch_model]['val_f1']:.4f}**")

        run_btn = st.button("🚀 Chạy phân tích", type="primary",
                            use_container_width=True)

        if run_btn:
            results = []
            prog    = st.progress(0, text="Đang xử lý...")
            n       = len(uploaded_batch)
            mdict   = all_models[sel_batch_model]

            for fi, f in enumerate(uploaded_batch):
                pil_img         = Image.open(f).convert("RGB")
                img_224, tensor = preprocess_image(pil_img)

                p         = predict(mdict["model"], tensor)
                pi        = int(np.argmax(p))
                final_cls = idx2class[pi]
                final_conf= p[pi]

                results.append({
                    "filename"   : f.name,
                    "_pil"       : pil_img,
                    "final_class": final_cls,
                    "final_conf" : final_conf,
                    "has_tumor"  : final_cls != "notumor",
                    "high_conf"  : final_conf >= conf_threshold / 100,
                    "all_probs"  : {idx2class[i]: float(p[i]) for i in range(4)},
                })

                prog.progress((fi+1)/n,
                              text=f"Đang xử lý {fi+1}/{n}: {f.name}")

            prog.empty()
            st.success(f"✅ Hoàn tất {n} ảnh — Model: {MODEL_DISPLAY[sel_batch_model]}")

            tumor_res   = [r for r in results if r["has_tumor"]]
            notumor_res = [r for r in results if not r["has_tumor"]]

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("📋 Tổng ảnh",    n)
            mc2.metric("⚠️ Phát hiện u", len(tumor_res),
                       delta=f"{len(tumor_res)/n*100:.0f}%")
            mc3.metric("✅ Không có u",  len(notumor_res),
                       delta=f"{len(notumor_res)/n*100:.0f}%")
            mc4.metric("🎯 Conf cao",
                       sum(1 for r in results if r["high_conf"]))

            # Phân phối class
            class_counts = {}
            for r in results:
                c = r["final_class"]
                class_counts[c] = class_counts.get(c, 0) + 1

            fig_dist, ax_dist = plt.subplots(figsize=(5, 2.5), facecolor="white")
            ax_dist.set_facecolor("white")
            bars = ax_dist.bar(
                [CLASS_LABELS[c] for c in class_counts],
                list(class_counts.values()),
                color=[CLASS_COLORS[c] for c in class_counts],
                edgecolor="none"
            )
            for b, v in zip(bars, class_counts.values()):
                ax_dist.text(b.get_x()+b.get_width()/2, b.get_height()+0.1,
                             str(v), ha="center", fontsize=9)
            ax_dist.set_ylabel("Số ảnh")
            ax_dist.set_title(f"Phân phối kết quả — {MODEL_DISPLAY[sel_batch_model]}", fontsize=10)
            ax_dist.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig_dist, use_container_width=False)
            plt.close(fig_dist)

            # Tabs
            tab1, tab2, tab3 = st.tabs([
                f"⚠️ Phát hiện u ({len(tumor_res)})",
                f"✅ Không có u ({len(notumor_res)})",
                "📋 Bảng đầy đủ",
            ])

            def show_image_grid(res_list, cols=4):
                if not res_list:
                    st.info("Không có ảnh.")
                    return
                for i in range(0, len(res_list), cols):
                    batch = res_list[i:i+cols]
                    grid  = st.columns(cols)
                    for gi, r in enumerate(batch):
                        with grid[gi]:
                            color = CLASS_COLORS[r["final_class"]]
                            st.image(r["_pil"],
                                     caption=f"{r['filename']}\n{CLASS_LABELS[r['final_class']]} {r['final_conf']*100:.1f}%",
                                     use_container_width=True)
                            st.markdown(
                                f'<div style="height:4px;background:{color};border-radius:2px;margin-top:-8px"></div>',
                                unsafe_allow_html=True
                            )

            with tab1:
                st.markdown(f"### ⚠️ {len(tumor_res)} ảnh phát hiện có khối u")
                st.caption(f"Model: {MODEL_DISPLAY[sel_batch_model]}")
                show_image_grid(tumor_res)

            with tab2:
                st.markdown(f"### ✅ {len(notumor_res)} ảnh không phát hiện khối u")
                st.caption(f"Model: {MODEL_DISPLAY[sel_batch_model]}")
                show_image_grid(notumor_res)

            with tab3:
                st.markdown("### 📋 Kết quả chi tiết")
                df_show = pd.DataFrame([{
                    "Tên file"   : r["filename"],
                    "Kết quả"    : CLASS_LABELS[r["final_class"]],
                    "Confidence" : f"{r['final_conf']*100:.1f}%",
                    "Có u?"      : "⚠️ Có" if r["has_tumor"] else "✅ Không",
                    "Conf cao?"  : "✅" if r["high_conf"] else "⚠️ Thấp",
                    "Glioma %"       : f"{r['all_probs'].get('glioma',0)*100:.1f}%",
                    "Meningioma %"   : f"{r['all_probs'].get('meningioma',0)*100:.1f}%",
                    "Không u %"      : f"{r['all_probs'].get('notumor',0)*100:.1f}%",
                    "Pituitary %"    : f"{r['all_probs'].get('pituitary',0)*100:.1f}%",
                } for r in results])
                st.dataframe(df_show, use_container_width=True, hide_index=True)

                csv = df_show.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Tải kết quả CSV",
                    data=csv,
                    file_name=f"batch_{sel_batch_model}.csv",
                    mime="text/csv",
                )

    else:
        st.info("👆 Tải lên nhiều ảnh MRI để bắt đầu phân tích hàng loạt.")
        st.markdown("""
        **Hướng dẫn:**
        1. Nhấn Browse files và chọn nhiều ảnh (Ctrl+Click)
        2. Chọn phương pháp tổng hợp kết quả
        3. Đặt ngưỡng tin cậy tối thiểu
        4. Nhấn **🚀 Chạy phân tích**
        5. Xem kết quả theo tab: Có u / Không u / Bảng đầy đủ / So sánh model
        """)
        
#  python -m streamlit run C:\Users\npd20\Downloads\ThayBao_Brain_v3\app.py