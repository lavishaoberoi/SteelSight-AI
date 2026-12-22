"""Generate synthetic brushed-steel sheet sample images for instant testing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "samples"

SAMPLE_CATALOG = [
    {
        "filename": "sample_scratches_inclusion.png",
        "title": "Cold-Rolled Sheet #A1",
        "subtitle": "Linear Scratches & Slag Inclusion",
    },
    {
        "filename": "sample_crazing_scale.png",
        "title": "Hot-Rolled Coil #B4",
        "subtitle": "Crazing Network & Rolled-in Scale",
    },
    {
        "filename": "sample_pitted_patches.png",
        "title": "Galvanized Strip #C7",
        "subtitle": "Pitted Surface & Oxidation Patches",
    },
    {
        "filename": "sample_clean_sheet.png",
        "title": "Prime Grade Sheet #P0",
        "subtitle": "Clean Surface (Expected PASS)",
    },
]


def _create_steel_base(width: int = 800, height: int = 500, seed: int = 42) -> np.ndarray:
    """Create a realistic brushed-steel metallic texture."""
    rng = np.random.default_rng(seed)
    # Horizontal rolling grain
    row_noise = rng.normal(145, 7, size=(height, 1)).astype(np.float32)
    base = np.repeat(row_noise, width, axis=1)
    fine_noise = rng.normal(0, 4, size=(height, width)).astype(np.float32)
    # Subtle lighting gradient across sheet
    x_grad = np.linspace(-10, 12, width, dtype=np.float32)[None, :]
    img = np.clip(base + fine_noise + x_grad, 30, 235).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def generate_samples(force: bool = False) -> list[Path]:
    """Create the 4 built-in sample steel sheet images if missing or forced."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Scratches + Inclusion
    p1 = SAMPLES_DIR / "sample_scratches_inclusion.png"
    if force or not p1.exists():
        img = _create_steel_base(seed=101)
        # Bright/dark mechanical scratches
        cv2.line(img, (110, 95), (430, 225), (225, 228, 232), 3, cv2.LINE_AA)
        cv2.line(img, (112, 99), (432, 229), (70, 74, 80), 2, cv2.LINE_AA)
        cv2.line(img, (490, 310), (720, 365), (230, 232, 236), 3, cv2.LINE_AA)
        # Dark non-metallic inclusion
        cv2.ellipse(img, (240, 360), (22, 14), 25, 0, 360, (42, 44, 48), -1)
        cv2.ellipse(img, (595, 130), (16, 11), -15, 0, 360, (38, 40, 45), -1)
        cv2.imwrite(str(p1), img)
        created.append(p1)

    # 2. Crazing + Rolled-in Scale
    p2 = SAMPLES_DIR / "sample_crazing_scale.png"
    if force or not p2.exists():
        img = _create_steel_base(seed=202)
        # Crazing crack network
        pts = [
            [(130, 120), (175, 145), (210, 130), (245, 165)],
            [(175, 145), (165, 195), (195, 230)],
            [(210, 130), (235, 95), (265, 115)],
            [(165, 195), (125, 215)],
        ]
        for poly in pts:
            for a, b in zip(poly, poly[1:]):
                cv2.line(img, a, b, (48, 50, 55), 2, cv2.LINE_AA)
        # Rolled-in scale cluster
        rng = np.random.default_rng(203)
        for _ in range(38):
            cx = int(rng.integers(460, 650))
            cy = int(rng.integers(240, 370))
            rx = int(rng.integers(5, 16))
            ry = int(rng.integers(4, 11))
            shade = int(rng.integers(45, 95))
            cv2.ellipse(img, (cx, cy), (rx, ry), int(rng.integers(0, 180)), 0, 360, (shade, shade, shade + 4), -1)
        cv2.imwrite(str(p2), img)
        created.append(p2)

    # 3. Pitted Surface + Oxidation Patches
    p3 = SAMPLES_DIR / "sample_pitted_patches.png"
    if force or not p3.exists():
        img = _create_steel_base(seed=303)
        # Oxidation patch
        overlay = img.copy()
        cv2.ellipse(overlay, (560, 210), (95, 58), 12, 0, 360, (78, 88, 102), -1)
        img = cv2.addWeighted(overlay, 0.65, img, 0.35, 0)
        # Pitted surface cluster
        rng = np.random.default_rng(304)
        for _ in range(28):
            px = int(rng.integers(140, 310))
            py = int(rng.integers(170, 320))
            r = int(rng.integers(3, 8))
            cv2.circle(img, (px, py), r, (45, 48, 52), -1)
        cv2.imwrite(str(p3), img)
        created.append(p3)

    # 4. Clean Prime Sheet
    p4 = SAMPLES_DIR / "sample_clean_sheet.png"
    if force or not p4.exists():
        img = _create_steel_base(seed=404)
        cv2.imwrite(str(p4), img)
        created.append(p4)

    return created


if __name__ == "__main__":
    paths = generate_samples(force=True)
    print(f"Generated {len(paths)} sample steel sheet images in {SAMPLES_DIR}")
