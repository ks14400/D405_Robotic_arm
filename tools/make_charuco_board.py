#!/usr/bin/env python3
"""Generate the hand-eye calibration ChArUco board as a print-ready A4 PDF.

Output goes to calibration/ (committed): charuco_a4.pdf + charuco_a4.png.
Print the PDF at 100% scale (no "fit to page"), glue to a rigid flat backing,
then verify with calipers that one square measures exactly SQUARE_MM.

Board parameters (must match the detector config on the robot PC):
  squares     : 7 x 5
  square size : 30.0 mm
  marker size : 22.0 mm
  dictionary  : DICT_5X5_100
"""

from pathlib import Path

import cv2
import numpy as np

# --- board definition (keep in sync with calibration/README.md) ---
SQUARES_X = 7
SQUARES_Y = 5
SQUARE_MM = 30.0
MARKER_MM = 22.0
DICT_NAME = "DICT_5X5_100"

# --- rendering ---
PX_PER_MM = 12  # 12 px/mm = 304.8 dpi
A4_W_MM, A4_H_MM = 297.0, 210.0  # landscape


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "calibration"
    out_dir.mkdir(exist_ok=True)

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y), SQUARE_MM / 1000.0, MARKER_MM / 1000.0, dictionary
    )

    bw_px = int(round(SQUARES_X * SQUARE_MM * PX_PER_MM))
    bh_px = int(round(SQUARES_Y * SQUARE_MM * PX_PER_MM))
    board_img = board.generateImage((bw_px, bh_px), marginSize=0, borderBits=1)

    # A4 landscape canvas, board centred horizontally, near the top.
    page = np.full((int(A4_H_MM * PX_PER_MM), int(A4_W_MM * PX_PER_MM)), 255, np.uint8)
    x0 = (page.shape[1] - bw_px) // 2
    y0 = int(8 * PX_PER_MM)
    page[y0 : y0 + bh_px, x0 : x0 + bw_px] = board_img

    # 100 mm scale bar below the board with 10 mm ticks.
    bar_y = y0 + bh_px + int(12 * PX_PER_MM)
    bar_x0 = x0
    bar_x1 = bar_x0 + int(100 * PX_PER_MM)
    cv2.line(page, (bar_x0, bar_y), (bar_x1, bar_y), 0, 3)
    for k in range(11):
        tx = bar_x0 + int(k * 10 * PX_PER_MM)
        tick = int((4 if k % 5 == 0 else 2.5) * PX_PER_MM)
        cv2.line(page, (tx, bar_y - tick), (tx, bar_y), 0, 3)

    def put(text: str, y_mm: float, scale: float = 1.4) -> None:
        cv2.putText(
            page,
            text,
            (bar_x0, int(y_mm * PX_PER_MM)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            0,
            3,
            cv2.LINE_AA,
        )

    base = (bar_y / PX_PER_MM) + 7
    put("scale bar = 100.0 mm, ticks 10 mm", base)
    put(
        f"ChArUco {SQUARES_X}x{SQUARES_Y}  square {SQUARE_MM:.1f} mm  "
        f"marker {MARKER_MM:.1f} mm  {DICT_NAME}",
        base + 8,
    )
    put("PRINT AT 100% SCALE (no fit-to-page), glue to rigid flat backing,", base + 16)
    put("then caliper-check one square = 30.0 mm before calibrating.", base + 24)

    png_path = out_dir / "charuco_a4.png"
    cv2.imwrite(str(png_path), page)

    from PIL import Image

    dpi = PX_PER_MM * 25.4
    Image.fromarray(page).convert("L").save(
        out_dir / "charuco_a4.pdf", "PDF", resolution=dpi
    )
    print(f"wrote {png_path} and charuco_a4.pdf ({dpi:.1f} dpi, A4 landscape)")


if __name__ == "__main__":
    main()
