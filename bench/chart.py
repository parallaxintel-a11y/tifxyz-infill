"""Render the numerical comparison as a self-contained SVG."""

import json
import sys
from html import escape
from pathlib import Path

names = {
    "p139-w29": "PHerc. 139",
    "p1667-w41": "PHerc. 1667",
    "p306-w74": "PHerc. 306B",
    "p500-612": "PHerc. 500P2",
    "p841-14": "PHerc. 841",
}
methods = [
    ("vc", "VC exporter", "#435f80"),
    ("biharmonic", "Biharmonic", "#a05218"),
    ("adaptive", "Local covariance", "#007267"),
]


def svg(stats):
    rows = stats["by_scroll"]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 482" width="940" height="482" role="img" aria-labelledby="title detail">',
        '<title id="title">Mean reconstruction error per gap, in voxels</title>',
        '<desc id="detail">Comparison by scroll on held-out mesh vertices, including proposals that failed the geometric checks. Smaller values mean closer agreement.</desc>',
        '<rect width="940" height="482" rx="12" fill="#f6f8fa"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#163048">',
    ]

    def label(x, y, t, size=14, bold=False, color="#163048", align="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" fill="{color}" font-weight="{700 if bold else 400}">{escape(str(t))}</text>'
        )

    label(24, 35, "Mean 3D error per gap", 22, True)
    label(
        24,
        59,
        "Distance to hidden vertices, in voxels. Shorter bars indicate closer agreement.",
        15,
    )
    for i, (_, title, color) in enumerate(methods):
        x = 24 + 194 * i
        lines.append(
            f'<rect x="{x}" y="78" width="24" height="8" rx="2" fill="{color}"/>'
        )
        label(x + 34, 88, title, 14, True, color)
    label(912, 88, str(stats["cases"]) + " paired trials", 14, True, align="end")
    left = 200
    scale = 80
    for i in (0, 2, 4, 6, 8):
        x = left + scale * i
        lines.append(f'<path d="M{x} 119v325" stroke="#ccd7df"/>')
        label(x, 113, i, 12, False, "#51697a", "middle")
    for r, key in enumerate(names):
        values = rows[key]
        y = 130 + 65 * r
        label(24, y + 13, names[key], 15, True)
        label(24, y + 32, str(values["cases"]) + " masks", 13, False, "#52677a")
        for i, (method, _, color) in enumerate(methods):
            v = values[method]
            width = scale * v
            lines.append(
                f'<rect x="{left}" y="{y + 17 * i}" width="{width:.2f}" height="10" rx="2" fill="{color}"/>'
            )
            label(
                round(left + width + 7, 2), y + 17 * i + 10, f"{v:.2f}", 13, True, color
            )
    label(
        24,
        467,
        "Each gap counts once, including proposals withheld by the geometry check. Voxel size varies by scan.",
        13,
        False,
        "#435c70",
    )
    lines.extend(["</g>", "</svg>"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    (folder / "compare.svg").write_text(
        svg(json.loads((folder / "summary.json").read_text())), encoding="utf-8"
    )
