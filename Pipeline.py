"""
Knee Landmark Detection Pipeline
Detects 8 landmarks from an AP knee X-ray and computes:
- Joint Line Convergence Angle (JLCA)
- Anatomic Femorotibial Angle (FTA)
- Anatomic Medial Proximal Tibial Angle (MPTA)
- Lateral Distal Femoral Angle (LDFA)
"""

import os
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.ndimage import zoom
import segmentation_models_pytorch as smp
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

# ========================= CONFIGURATION =========================
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

FEMUR_MODEL_PATH = os.path.join(MODELS_DIR, "Femur_RNxt50_best.pth")
TIBIA_MODEL_PATH = os.path.join(MODELS_DIR, "Tibia_RNxt50_best.pth")
FEMUR_LANDMARK_MODEL_PATH = os.path.join(MODELS_DIR, "Femur_Point_Detection_1.pth")
TIBIA_LANDMARK_MODEL_PATH = os.path.join(MODELS_DIR, "Tibia_Point_Detection_1.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEG_MODEL_SIZE = (288, 288)
LANDMARK_MODEL_SIZE = (160, 160)


# ========================= SEGMENTATION MODEL =========================
def load_segmentation_model(weights_path):
    """Load UNet++ segmentation model"""
    model = smp.UnetPlusPlus(
        encoder_name="resnext50_32x4d",
        encoder_weights=None,
        in_channels=1,
        classes=1,
    ).to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.eval()
    return model


def predict_segmentation(model, img_data, original_shape):
    """Run segmentation on image data"""
    transform = T.Resize(SEG_MODEL_SIZE, interpolation=InterpolationMode.BILINEAR, antialias=True)

    # Normalize
    img_min, img_max = img_data.min(), img_data.max()
    if img_max - img_min > 1e-8:
        img_norm = (img_data - img_min) / (img_max - img_min)
    else:
        img_norm = np.zeros_like(img_data)

    # Transform and predict
    img_tensor = torch.tensor(img_norm, dtype=torch.float32).unsqueeze(0)
    img_transformed = transform(img_tensor).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img_transformed)
        probs = torch.sigmoid(output)
        mask = (probs > 0.5).squeeze().cpu().float()

    # Resize back to original
    resize_back = T.Resize(original_shape, interpolation=InterpolationMode.NEAREST)
    mask_original = resize_back(mask.unsqueeze(0)).squeeze().cpu().numpy().astype(np.uint8)

    return mask_original


def clean_mask(mask):
    """Keep largest component and fill holes"""
    structure = ndi.generate_binary_structure(2, 2)
    labeled, n = ndi.label(mask > 0, structure=structure)
    if n == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest_label = counts.argmax()
    cleaned = (labeled == largest_label)
    cleaned = ndi.binary_fill_holes(cleaned)
    return cleaned.astype(np.uint8)


# ========================= LANDMARK DETECTION MODEL =========================
class HeatmapUNet(nn.Module):
    def __init__(self, in_channels=2, num_landmarks=3):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.enc1 = conv_block(in_channels, 32)
        self.enc2 = conv_block(32, 64)
        self.enc3 = conv_block(64, 128)
        self.enc4 = conv_block(128, 256)
        self.center = conv_block(256, 512)
        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = conv_block(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = conv_block(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = conv_block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = conv_block(64, 32)
        self.out_conv = nn.Conv2d(32, num_landmarks, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        c = self.center(self.pool(e4))

        d4 = self.up4(c)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        out = self.out_conv(d1)
        return torch.sigmoid(out)


def load_landmark_model(weights_path):
    """Load heatmap landmark detection model"""
    model = HeatmapUNet(in_channels=2, num_landmarks=3).to(DEVICE)
    checkpoint = torch.load(weights_path, map_location=DEVICE)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model


def resize_image(img, size):
    """Resize image using scipy zoom"""
    h, w = img.shape
    zoom_factors = (size[0] / h, size[1] / w)
    return zoom(img, zoom_factors, order=1)


def decode_heatmaps(heatmaps):
    """Extract coordinates from heatmaps"""
    heatmaps_np = heatmaps.detach().cpu().numpy()[0]
    L, H, W = heatmaps_np.shape
    coords = []
    for l in range(L):
        hm = heatmaps_np[l]
        idx = hm.argmax()
        y, x = divmod(idx, W)
        coords.append((x, y))
    return coords


# ========================= FEMUR PROCESSING =========================
def detect_proximal_femur_center(mask, crop_px=6, mask_threshold=0.5):
    """Detect proximal femur center from cleaned mask"""
    H, W = mask.shape
    mask_float = mask.astype(np.float32)

    def check_edge(axis_top):
        if axis_top == 0:
            if crop_px >= H:
                return None
            edge_vals = mask_float[crop_px, :]
            xs = np.where(edge_vals > mask_threshold)[0]
            if xs.size == 0:
                return None
            return {
                "col": int(round((xs.min() + xs.max()) / 2)),
                "row": crop_px,
                "count": xs.size,
            }
        else:
            if crop_px >= W:
                return None
            edge_vals = mask_float[:, crop_px]
            ys = np.where(edge_vals > mask_threshold)[0]
            if ys.size == 0:
                return None
            return {
                "col": crop_px,
                "row": int(round((ys.min() + ys.max()) / 2)),
                "count": ys.size,
            }

    cand0 = check_edge(0)
    cand1 = check_edge(1)
    candidates = [c for c in (cand0, cand1) if c is not None]

    if not candidates:
        raise ValueError("No proximal edge contact found")

    best = max(candidates, key=lambda d: d["count"])
    return (best["col"], best["row"])


def crop_femur_distal(mask, xr_data, buffer=5, distal_fraction=0.2):
    """Crop femur to distal end"""
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        raise ValueError("Empty femur mask")

    x_coords, y_coords = coords[:, 0], coords[:, 1]
    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()

    mask_height = y_max - y_min
    distal_y_start = int(y_max - (distal_fraction * mask_height))

    x_start = max(0, x_min - buffer)
    x_end = min(mask.shape[0], x_max + buffer)
    y_start = max(0, distal_y_start)
    y_end = min(mask.shape[1], y_max + buffer)

    cropped_mask = mask[x_start:x_end, y_start:y_end]
    cropped_xr = xr_data[x_start:x_end, y_start:y_end]

    return cropped_mask, cropped_xr, (x_start, y_start)


# ========================= TIBIA PROCESSING =========================
def detect_distal_tibia_center(mask, crop_px=6, mask_threshold=0.5):
    """Detect distal tibia center from cleaned mask"""
    H, W = mask.shape
    mask_float = mask.astype(np.float32)

    def check_edge(axis_bottom):
        if axis_bottom == 0:
            if crop_px >= H:
                return None
            edge_vals = mask_float[H - crop_px - 1, :]
            xs = np.where(edge_vals > mask_threshold)[0]
            if xs.size == 0:
                return None
            return {
                "col": int(round((xs.min() + xs.max()) / 2)),
                "row": H - crop_px - 1,
                "count": xs.size,
            }
        else:
            if crop_px >= W:
                return None
            edge_vals = mask_float[:, W - crop_px - 1]
            ys = np.where(edge_vals > mask_threshold)[0]
            if ys.size == 0:
                return None
            return {
                "col": W - crop_px - 1,
                "row": int(round((ys.min() + ys.max()) / 2)),
                "count": ys.size,
            }

    cand0 = check_edge(0)
    cand1 = check_edge(1)
    candidates = [c for c in (cand0, cand1) if c is not None]

    if not candidates:
        raise ValueError("No distal edge contact found")

    best = max(candidates, key=lambda d: d["count"])
    return (best["col"], best["row"])


def crop_tibia_proximal(mask, xr_data, buffer=10, proximal_fraction=0.5):
    """Crop tibia to proximal end"""
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        raise ValueError("Empty tibia mask")

    x_coords, y_coords = coords[:, 0], coords[:, 1]
    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()

    mask_height = y_max - y_min
    proximal_y_end = int(y_min + (proximal_fraction * mask_height))

    x_start = max(0, x_min - buffer)
    x_end = min(mask.shape[0], x_max + buffer)
    y_start = max(0, y_min - buffer)
    y_end = min(mask.shape[1], proximal_y_end + buffer)

    cropped_mask = mask[x_start:x_end, y_start:y_end]
    cropped_xr = xr_data[x_start:x_end, y_start:y_end]

    return cropped_mask, cropped_xr, (x_start, y_start)


# ========================= REORIENTATION =========================
def reorient_image_and_landmarks(img_data, landmarks):
    """
    Apply the same transformation to the image and landmark coordinates:
    - Reflect across a horizontal line
    - Rotate 90 degrees to the right

    Net effect on the array = transpose.
    For coordinates (x, y) -> (y, x).
    """
    img_reoriented = img_data.T

    transformed_landmarks = {}
    for key, (x, y) in landmarks.items():
        transformed_landmarks[key] = (y, x)

    return img_reoriented, transformed_landmarks


# ========================= GEOMETRY HELPERS (R-LOGIC IN PYTHON) =========================
def angle_between_lines(p1, p2, p3, p4):
    """
    Angle between line p1-p2 and line p3-p4 in degrees (0–180).
    """
    v1 = p2 - p1
    v2 = p4 - p3
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return np.nan
    cosang = np.dot(v1, v2) / (n1 * n2)
    cosang = np.clip(cosang, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosang))
    return angle


def angle_ABC(A, B, C):
    """
    Angle ABC (vertex at B) in degrees.
    """
    BA = A - B
    BC = C - B
    n1 = np.linalg.norm(BA)
    n2 = np.linalg.norm(BC)
    if n1 < 1e-8 or n2 < 1e-8:
        return np.nan
    cosang = np.dot(BA, BC) / (n1 * n2)
    cosang = np.clip(cosang, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosang))
    return angle


def line_intersection(p1, p2, p3, p4):
    """
    Intersection point of lines p1-p2 and p3-p4 (infinite lines).
    Returns np.array([x, y]).
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-8:
        # Lines are parallel or nearly so
        return (p1 + p2) / 2.0

    num_x = (x1 * y2 - y1 * x2)
    num_y = (x3 * y4 - y3 * x4)
    px = (num_x * (x3 - x4) - (x1 - x2) * num_y) / denom
    py = (num_x * (y3 - y4) - (y1 - y2) * num_y) / denom

    return np.array([px, py])


def compute_alignment_angles(landmarks, side):
    """
    Compute FTA, JLCA, LDFA, MPTA using the R logic.

    IMPORTANT:
    - Current pipeline coordinates: (x_pipeline, y_pipeline)
    - R script uses: (X_R, Y_R)
    - Mapping: X_R = y_pipeline, Y_R = x_pipeline
    """
    side = side.upper()
    if side not in ("L", "R"):
        raise ValueError("side must be 'L' or 'R'")

    def to_R(point):
        x_p, y_p = point
        return np.array([y_p, x_p], dtype=float)  # (X_R, Y_R)

    # Map landmarks into R's coordinate frame
    femur_A = to_R(landmarks["proximal_femur_center"])
    femur_B = to_R(landmarks["distal_femur_center"])
    femur_C = to_R(landmarks["femur_joint_line_1"])
    femur_D = to_R(landmarks["femur_joint_line_2"])

    tibia_A = to_R(landmarks["distal_tibia_center"])
    tibia_B = to_R(landmarks["proximal_tibia_center"])
    tibia_C = to_R(landmarks["tibia_joint_line_1"])
    tibia_D = to_R(landmarks["tibia_joint_line_2"])

    # ---- FTA ----
    fta = angle_between_lines(femur_A, femur_B, tibia_A, tibia_B)
    if fta > 90:
        fta = 180 - fta

    # ---- JLCA ----
    jlca = angle_between_lines(femur_C, femur_D, tibia_C, tibia_D)
    if jlca > 90:
        jlca = 180 - jlca

    # ---- LDFA ----
    femur_int = line_intersection(femur_A, femur_B, femur_C, femur_D)
    femur_C_x = femur_C[0]
    femur_D_x = femur_D[0]

    if side == "L":  # Fixed: swapped L and R
        if femur_C_x < femur_D_x:
            ldfa = angle_ABC(femur_A, femur_int, femur_C)
        else:
            ldfa = angle_ABC(femur_A, femur_int, femur_D)
    else:  # side == "R"
        if femur_C_x > femur_D_x:
            ldfa = angle_ABC(femur_A, femur_int, femur_C)
        else:
            ldfa = angle_ABC(femur_A, femur_int, femur_D)

    # ---- MPTA ----
    tibia_int = line_intersection(tibia_A, tibia_B, tibia_C, tibia_D)
    tibia_C_x = tibia_C[0]
    tibia_D_x = tibia_D[0]

    if side == "L":  # Fixed: swapped L and R
        if tibia_C_x > tibia_D_x:
            mpta = angle_ABC(tibia_A, tibia_int, tibia_C)
        else:
            mpta = angle_ABC(tibia_A, tibia_int, tibia_D)
    else:  # side == "R"
        if tibia_C_x < tibia_D_x:
            mpta = angle_ABC(tibia_A, tibia_int, tibia_C)
        else:
            mpta = angle_ABC(tibia_A, tibia_int, tibia_D)

    return {
        "FTA": fta,
        "JLCA": jlca,
        "LDFA": ldfa,
        "MPTA": mpta,
    }


# ========================= VISUALIZATION & RESULTS =========================
def visualize_landmarks(img_data, landmarks, save_path=None):
    """Display image with annotated landmarks (points + legend only)"""
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img_data, cmap='gray')

    # Define colors and labels
    landmark_info = [
        ("proximal_femur_center", "#009e73", "Prox Femur"),
        ("distal_femur_center", "#cc79a7", "Dist Femur"),
        ("femur_joint_line_1", "#e69f00", "Femur JL1"),
        ("femur_joint_line_2", "#e69f00", "Femur JL2"),
        ("distal_tibia_center", "#0072b2", "Dist Tibia"),
        ("proximal_tibia_center", "#56b4e9", "Prox Tibia"),
        ("tibia_joint_line_1", "#d55e00", "Tibia JL1"),
        ("tibia_joint_line_2", "#d55e00", "Tibia JL2"),
    ]

    for key, color, label in landmark_info:
        x, y = landmarks[key]
        ax.plot(
            x,
            y,
            'o',
            color=color,
            markersize=10,
            markeredgewidth=2,
            markeredgecolor='white',
            label=label,
        )

    # Deduplicate legend entries (since multiple points share labels)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc='upper right', fontsize=9)

    ax.set_title("Detected Knee Landmarks", fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def visualize_lines(img_data, landmarks, save_path=None):
    """Display image with lines connecting landmarks, extended to image boundaries"""
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img_data, cmap='gray')
    
    h, w = img_data.shape
    femur_line_color = "#1966ffff"  # Blue for femur lines
    tibia_line_color = "#cf4500ff"   # Red for tibia lines
    line_width = 3
    
    # Get landmark coordinates
    prox_femur = np.array(landmarks["proximal_femur_center"])
    dist_femur = np.array(landmarks["distal_femur_center"])
    femur_jl1 = np.array(landmarks["femur_joint_line_1"])
    femur_jl2 = np.array(landmarks["femur_joint_line_2"])
    prox_tibia = np.array(landmarks["proximal_tibia_center"])
    dist_tibia = np.array(landmarks["distal_tibia_center"])
    tibia_jl1 = np.array(landmarks["tibia_joint_line_1"])
    tibia_jl2 = np.array(landmarks["tibia_joint_line_2"])
    
    def extend_line_to_boundaries(p1, p2, img_h, img_w):
        """Extend line p1-p2 to image boundaries"""
        x1, y1 = p1
        x2, y2 = p2
        
        # Calculate direction vector
        dx = x2 - x1
        dy = y2 - y1
        
        if abs(dx) < 1e-8:  # Vertical line
            return np.array([x1, 0]), np.array([x1, img_h])
        if abs(dy) < 1e-8:  # Horizontal line
            return np.array([0, y1]), np.array([img_w, y1])
        
        # Calculate intersections with boundaries
        t_values = []
        
        # Top boundary (y = 0)
        if dy != 0:
            t = -y1 / dy
            x = x1 + t * dx
            if 0 <= x <= img_w:
                t_values.append((t, np.array([x, 0])))
        
        # Bottom boundary (y = img_h)
        if dy != 0:
            t = (img_h - y1) / dy
            x = x1 + t * dx
            if 0 <= x <= img_w:
                t_values.append((t, np.array([x, img_h])))
        
        # Left boundary (x = 0)
        if dx != 0:
            t = -x1 / dx
            y = y1 + t * dy
            if 0 <= y <= img_h:
                t_values.append((t, np.array([0, y])))
        
        # Right boundary (x = img_w)
        if dx != 0:
            t = (img_w - x1) / dx
            y = y1 + t * dy
            if 0 <= y <= img_h:
                t_values.append((t, np.array([img_w, y])))
        
        if len(t_values) < 2:
            # Fallback: use original points
            return p1, p2
        
        # Get the two points with smallest and largest t values
        t_values.sort(key=lambda x: x[0])
        return t_values[0][1], t_values[-1][1]
    
    # Line 1: Proximal femur center to distal femur center (blue)
    p1, p2 = extend_line_to_boundaries(prox_femur, dist_femur, h, w)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=femur_line_color, linewidth=line_width)
    
    # Line 2: Femur joint lines (blue)
    p1, p2 = extend_line_to_boundaries(femur_jl1, femur_jl2, h, w)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=femur_line_color, linewidth=line_width)
    
    # Line 3: Tibia joint lines (red)
    p1, p2 = extend_line_to_boundaries(tibia_jl1, tibia_jl2, h, w)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=tibia_line_color, linewidth=line_width)
    
    # Line 4: Proximal tibia center to distal tibia center (red)
    p1, p2 = extend_line_to_boundaries(prox_tibia, dist_tibia, h, w)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=tibia_line_color, linewidth=line_width)
    
    ax.set_title("Alignment Lines", fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def print_results(results):
    """Print formatted landmark coordinates"""
    print("\n" + "=" * 60)
    print("DETECTED LANDMARK COORDINATES (reoriented frame)")
    print("=" * 60)
    print(
        f"1. Proximal Femur Center:  ({results['proximal_femur_center'][0]:.2f}, {results['proximal_femur_center'][1]:.2f})"
    )
    print(
        f"2. Distal Femur Center:    ({results['distal_femur_center'][0]:.2f}, {results['distal_femur_center'][1]:.2f})"
    )
    print(
        f"3. Femur Joint Line 1:     ({results['femur_joint_line_1'][0]:.2f}, {results['femur_joint_line_1'][1]:.2f})"
    )
    print(
        f"4. Femur Joint Line 2:     ({results['femur_joint_line_2'][0]:.2f}, {results['femur_joint_line_2'][1]:.2f})"
    )
    print(
        f"5. Distal Tibia Center:    ({results['distal_tibia_center'][0]:.2f}, {results['distal_tibia_center'][1]:.2f})"
    )
    print(
        f"6. Proximal Tibia Center:  ({results['proximal_tibia_center'][0]:.2f}, {results['proximal_tibia_center'][1]:.2f})"
    )
    print(
        f"7. Tibia Joint Line 1:     ({results['tibia_joint_line_1'][0]:.2f}, {results['tibia_joint_line_1'][1]:.2f})"
    )
    print(
        f"8. Tibia Joint Line 2:     ({results['tibia_joint_line_2'][0]:.2f}, {results['tibia_joint_line_2'][1]:.2f})"
    )
    print("=" * 60)


def print_angles(angles):
    """Print formatted alignment angles"""
    print("\n" + "=" * 60)
    print("COMPUTED ALIGNMENT ANGLES (degrees)")
    print("=" * 60)
    print(f"FTA  (Anatomic Femorotibial Angle):        {angles['FTA']:.2f}")
    print(f"JLCA (Joint Line Convergence Angle):       {angles['JLCA']:.2f}")
    print(f"LDFA (Lateral Distal Femoral Angle):       {angles['LDFA']:.2f}")
    print(f"MPTA (Medial Proximal Tibial Angle):       {angles['MPTA']:.2f}")
    print("=" * 60)


# ========================= MAIN PIPELINE =========================
def process_knee_xray(input_path, side):
    """
    Main pipeline to process a single knee X-ray

    Args:
        input_path: Path to input NIfTI file
        side: 'L' or 'R' indicating left or right knee

    Returns:
        landmarks_reoriented: dict with 8 landmark coordinates (reoriented frame)
        angles: dict with 4 alignment angles
    """
    print(f"Processing: {input_path}")
    print(f"Using device: {DEVICE}")
    print(f"Knee side: {side}\n")

    # Load image
    nii = nib.load(input_path)
    img_data = nii.get_fdata()
    if img_data.ndim == 3:
        img_data = img_data[:, :, 0]

    orig_h, orig_w = img_data.shape
    print(f"Image shape: {orig_h} x {orig_w}")

    # ===== FEMUR PROCESSING =====
    print("\n=== FEMUR PROCESSING ===")
    print("1. Segmenting femur...")
    femur_seg_model = load_segmentation_model(FEMUR_MODEL_PATH)
    femur_mask = predict_segmentation(femur_seg_model, img_data, (orig_h, orig_w))

    print("2. Cleaning femur mask...")
    femur_mask_clean = clean_mask(femur_mask)

    print("3. Detecting proximal femur center...")
    prox_femur = detect_proximal_femur_center(femur_mask_clean)
    print(f"   Proximal femur center: {prox_femur}")

    print("4. Cropping to distal femur...")
    femur_crop_mask, femur_crop_xr, femur_offset = crop_femur_distal(
        femur_mask_clean, img_data
    )

    print("5. Detecting femur landmarks...")
    femur_landmark_model = load_landmark_model(FEMUR_LANDMARK_MODEL_PATH)

    # Normalize cropped data
    femur_xr_norm = (femur_crop_xr - femur_crop_xr.min()) / (
        femur_crop_xr.max() - femur_crop_xr.min() + 1e-8
    )
    femur_seg_norm = (femur_crop_mask > 0).astype(np.float32)

    # Resize for model
    femur_xr_resized = resize_image(femur_xr_norm, LANDMARK_MODEL_SIZE)
    femur_seg_resized = resize_image(femur_seg_norm, LANDMARK_MODEL_SIZE)

    femur_input = torch.from_numpy(
        np.stack([femur_xr_resized, femur_seg_resized], axis=0)[None].astype(np.float32)
    ).to(DEVICE)

    with torch.no_grad():
        femur_heatmaps = femur_landmark_model(femur_input)

    femur_landmarks_resized = decode_heatmaps(femur_heatmaps)

    # Scale back to cropped space
    scale_y = femur_crop_mask.shape[0] / LANDMARK_MODEL_SIZE[0]
    scale_x = femur_crop_mask.shape[1] / LANDMARK_MODEL_SIZE[1]
    femur_landmarks_cropped = [
        (x * scale_x, y * scale_y) for x, y in femur_landmarks_resized
    ]

    # Scale back to original space
    distal_femur = (
        femur_landmarks_cropped[0][0] + femur_offset[1],
        femur_landmarks_cropped[0][1] + femur_offset[0],
    )
    femur_jl1 = (
        femur_landmarks_cropped[1][0] + femur_offset[1],
        femur_landmarks_cropped[1][1] + femur_offset[0],
    )
    femur_jl2 = (
        femur_landmarks_cropped[2][0] + femur_offset[1],
        femur_landmarks_cropped[2][1] + femur_offset[0],
    )

    print(f"   Distal femur center (raw): {distal_femur}")
    print(f"   Femur joint line 1 (raw): {femur_jl1}")
    print(f"   Femur joint line 2 (raw): {femur_jl2}")

    # ===== TIBIA PROCESSING =====
    print("\n=== TIBIA PROCESSING ===")
    print("1. Segmenting tibia...")
    tibia_seg_model = load_segmentation_model(TIBIA_MODEL_PATH)
    tibia_mask = predict_segmentation(tibia_seg_model, img_data, (orig_h, orig_w))

    print("2. Cleaning tibia mask...")
    tibia_mask_clean = clean_mask(tibia_mask)

    print("3. Detecting distal tibia center...")
    distal_tibia = detect_distal_tibia_center(tibia_mask_clean)
    print(f"   Distal tibia center: {distal_tibia}")

    print("4. Cropping to proximal tibia...")
    tibia_crop_mask, tibia_crop_xr, tibia_offset = crop_tibia_proximal(
        tibia_mask_clean, img_data
    )

    print("5. Detecting tibia landmarks...")
    tibia_landmark_model = load_landmark_model(TIBIA_LANDMARK_MODEL_PATH)

    # Normalize cropped data
    tibia_xr_norm = (tibia_crop_xr - tibia_crop_xr.min()) / (
        tibia_crop_xr.max() - tibia_crop_xr.min() + 1e-8
    )
    tibia_seg_norm = (tibia_crop_mask > 0).astype(np.float32)

    # Resize for model
    tibia_xr_resized = resize_image(tibia_xr_norm, LANDMARK_MODEL_SIZE)
    tibia_seg_resized = resize_image(tibia_seg_norm, LANDMARK_MODEL_SIZE)

    tibia_input = torch.from_numpy(
        np.stack([tibia_xr_resized, tibia_seg_resized], axis=0)[None].astype(np.float32)
    ).to(DEVICE)

    with torch.no_grad():
        tibia_heatmaps = tibia_landmark_model(tibia_input)

    tibia_landmarks_resized = decode_heatmaps(tibia_heatmaps)

    # Scale back to cropped space
    scale_y = tibia_crop_mask.shape[0] / LANDMARK_MODEL_SIZE[0]
    scale_x = tibia_crop_mask.shape[1] / LANDMARK_MODEL_SIZE[1]
    tibia_landmarks_cropped = [
        (x * scale_x, y * scale_y) for x, y in tibia_landmarks_resized
    ]

    # Scale back to original space
    prox_tibia = (
        tibia_landmarks_cropped[0][0] + tibia_offset[1],
        tibia_landmarks_cropped[0][1] + tibia_offset[0],
    )
    tibia_jl1 = (
        tibia_landmarks_cropped[1][0] + tibia_offset[1],
        tibia_landmarks_cropped[1][1] + tibia_offset[0],
    )
    tibia_jl2 = (
        tibia_landmarks_cropped[2][0] + tibia_offset[1],
        tibia_landmarks_cropped[2][1] + tibia_offset[0],
    )

    print(f"   Proximal tibia center (raw): {prox_tibia}")
    print(f"   Tibia joint line 1 (raw): {tibia_jl1}")
    print(f"   Tibia joint line 2 (raw): {tibia_jl2}")

    # ===== COMPILE RESULTS (ORIGINAL ORIENTATION) =====
    # Swap femur/tibia labels as in your original logic
    results = {
        "proximal_femur_center": prox_femur,
        "distal_femur_center": femur_jl1,  # Swapped
        "femur_joint_line_1": distal_femur,  # Swapped
        "femur_joint_line_2": femur_jl2,
        "distal_tibia_center": distal_tibia,
        "proximal_tibia_center": tibia_jl1,  # Swapped
        "tibia_joint_line_1": prox_tibia,  # Swapped
        "tibia_joint_line_2": tibia_jl2,
    }

    # ===== REORIENT FOR OUTPUT (IMAGE + COORDINATES) =====
    print("\n=== REORIENTING IMAGE AND LANDMARKS ===")
    img_reoriented, results_reoriented = reorient_image_and_landmarks(img_data, results)

    # ===== COMPUTE ALIGNMENT ANGLES (USING REORIENTED COORDS) =====
    print("\n=== COMPUTING ALIGNMENT ANGLES ===")
    angles = compute_alignment_angles(results_reoriented, side)

    # ===== VISUALIZE =====
    print("\n=== CREATING VISUALIZATION ===")
    # Visualization will be saved if save_path is provided in the calling function
    
    return results_reoriented, angles, img_reoriented


# ========================= USAGE =========================
if __name__ == "__main__":
    # Set your input image path and side here
    INPUT_IMAGE_PATH = r"C:\Users\sunde\Box\Distal Femur - SC\Alignment Quant\Final_Pipeline_Files\02_Pipeline_Output\01_Input_Testing_XR\024.nii"
    SIDE = "R"  # "L" for left knee, "R" for right knee

    try:
        landmarks, angles, img_reoriented = process_knee_xray(INPUT_IMAGE_PATH, SIDE)
        print_results(landmarks)
        print_angles(angles)
        visualize_landmarks(img_reoriented, landmarks)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
