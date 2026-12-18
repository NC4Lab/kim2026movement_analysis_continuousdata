#!/usr/bin/env python3
"""
Burn manuscript captions into the kinematic figure PNGs.

The figures in the live document carry their caption inside the image rather
than as document text, so this renders a caption band beneath each plot and
writes a *_captioned.png alongside the original. The originals are left
untouched, so the plain versions remain available if the caption is ever moved
back into the document.

Reads only the PNGs produced by make_figures_v3_kinematic.py. No analysis here,
no numbers computed: the caption strings below are the text as delivered, and
any number inside them is copied from that script's verified output.

Style matches the captions currently in the document: dark blue serif italic,
left aligned, wrapped to the image width.
"""
import os
import sys
import textwrap

from PIL import Image, ImageDraw, ImageFont

# Repository root, found from this file (pipeline_v3/analysis/<script>.py).
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "results", "figures_v3_kinematic")

CAPTION_COLOR = (31, 56, 100)
BG = (255, 255, 255)
PAD_X_FRAC = 0.035          # side margin as a fraction of image width
GAP_ABOVE = 18              # px between plot and first caption line
GAP_BELOW = 22              # px of white space under the last line
FONT_FRAC = 0.0145          # font size as a fraction of image width
LINE_SPACING = 1.32

# macOS serif italics, first one that exists wins.
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
    "/Library/Fonts/Times New Roman Italic.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
]

CAPTIONS = {
    "fig4_roc.png": (
        "Figure 4. Receiver operating characteristic (ROC) curves for age group "
        "classification using the three models. Curves are derived from held-out "
        "predicted probabilities pooled across all 54 leave-one-participant-out "
        "folds. The diagonal indicates chance performance. AUC values are given in "
        "the legend and correspond to those reported in Table 5."
    ),
    "fig5_confusion.png": (
        "Figure 5. Confusion matrices for the three classification models. Rows are "
        "true age group and columns are predicted age group; cells are shaded by row "
        "proportion and annotated with the number of participants. N = 54 (33 "
        "younger, 21 older). Balanced accuracy (BA) is given above each panel."
    ),
    "supp_fig2_null.png": (
        "Supplementary Figure 2. Null distribution of balanced accuracy for the "
        "kinematic SVM under 200 label permutations. Each permutation re-ran the full "
        "nested cross-validation, including hyperparameter re-selection, and applied "
        "the same per-fold Youden threshold rule as the observed analysis. The solid "
        "red line marks the observed balanced accuracy of 80.7%, exceeded by 2 of 200 "
        "permutations (p = .015 by the add-one estimator; Phipson and Smyth, 2010). "
        "The dotted line marks chance. The feature subset was held fixed across "
        "permutations, so this test addresses whether the model exceeds chance, not "
        "whether the kinematic subset outperforms the full feature set."
    ),
}


def load_font(size):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size), os.path.basename(path)
            except OSError:
                continue
    return ImageFont.load_default(), "PIL default (serif italic unavailable)"


def wrap_to_width(text, font, draw, max_px):
    """Greedy wrap on real rendered width rather than a character count."""
    words = text.split()
    lines, current = [], ""
    for word in words:
        trial = word if not current else current + " " + word
        if draw.textlength(trial, font=font) <= max_px or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def caption_image(name, caption):
    src = os.path.join(SRC, name)
    if not os.path.exists(src):
        sys.exit(f"HALT: missing {src}")

    img = Image.open(src).convert("RGB")
    w, h = img.size

    size = max(11, int(round(w * FONT_FRAC)))
    font, font_used = load_font(size)
    pad_x = int(round(w * PAD_X_FRAC))

    probe = ImageDraw.Draw(img)
    lines = wrap_to_width(caption, font, probe, w - 2 * pad_x)

    ascent, descent = font.getmetrics()
    line_h = int(round((ascent + descent) * LINE_SPACING))
    band = GAP_ABOVE + line_h * len(lines) + GAP_BELOW

    out = Image.new("RGB", (w, h + band), BG)
    out.paste(img, (0, 0))
    draw = ImageDraw.Draw(out)

    y = h + GAP_ABOVE
    for line in lines:
        draw.text((pad_x, y), line, font=font, fill=CAPTION_COLOR)
        y += line_h

    dst = os.path.join(SRC, name.replace(".png", "_captioned.png"))
    dpi = img.info.get("dpi", (300, 300))
    out.save(dst, dpi=dpi)
    print(f"{name:<24} {w}x{h} -> {out.size[0]}x{out.size[1]}  "
          f"{len(lines)} caption lines, font {size}px")
    return dst, font_used


def main():
    print(f"source {SRC}\n")
    written = []
    font_used = None
    for name, caption in CAPTIONS.items():
        dst, font_used = caption_image(name, caption)
        written.append(dst)
    print(f"\nfont: {font_used}")
    print("\nwrote:")
    for path in written:
        print("  " + path)
    print("\nOriginals are unchanged. Place the *_captioned.png files in the "
          "document and delete the separate caption text.")


if __name__ == "__main__":
    main()
