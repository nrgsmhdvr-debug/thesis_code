import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import math
import re
import matplotlib.patheffects as pe

# ============================================================
# ★★★ FOV INPUT DATA ★★★
# ============================================================
FOV_INPUT_DATA = {
    "h1=62.26mm": {
        "3.4":  {"height_mm": 78.9, "width_mm": 58.4},
        "9.16": {"height_mm": 99.32, "width_mm": 43.70},
        "1.1":  {"height_mm": 57.7,  "width_mm": 58.5},
    },
    "h2=77.16mm": {
        "3.4":  {"height_mm": 98.68, "width_mm": 72.70},
        "9.16": {"height_mm": 99.32, "width_mm": 54.20},
        "1.1":  {"height_mm": 72.44,  "width_mm": 72.70},
    },
    "h3=90.94mm": {
        "3.4":  {"height_mm": 117.68, "width_mm": 86.50},
        "9.16": {"height_mm": 117.74, "width_mm": 64.00},
        "1.1":  {"height_mm": 86.58,  "width_mm": 86.86},
    },
}


# ============================================================
# ★ Helper Functions ★
# ============================================================
def extract_title_from_path(path):
    path = path.replace('\\', '/')
    parts = path.split('/')
    parts[-1] = os.path.splitext(parts[-1])[0]
    if len(parts) >= 3:
        return f"{parts[-3]}, {parts[-2]}, {parts[-1]}"
    elif len(parts) == 2:
        return f"{parts[-2]}, {parts[-1]}"
    else:
        return parts[-1]


def extract_root_folder(paths):
    if len(paths) == 0:
        return "."
    normalized = [p.replace('\\', '/') for p in paths]
    is_absolute = normalized[0].startswith('/')
    cleaned = [p.lstrip('/') for p in normalized]
    first_parts = [p.split('/')[0] for p in cleaned if '/' in p]
    if len(first_parts) == 0:
        return "."
    unique_roots = set(first_parts)
    if len(unique_roots) == 1:
        root = first_parts[0]
        return '/' + root if is_absolute else root
    else:
        common = os.path.commonpath(normalized)
        return common if common else "."


def extract_h_value(folder_name):
    match = re.search(r'=(\d+\.?\d*)\s*mm', folder_name)
    if match:
        return float(match.group(1))
    match = re.search(r'(\d+\.?\d*)', folder_name)
    if match:
        return float(match.group(1))
    return None


def compute_fov(width_mm, height_mm, distance_mm):
    fov_h = 2 * math.degrees(math.atan(width_mm / (2 * distance_mm)))
    fov_v = 2 * math.degrees(math.atan(height_mm / (2 * distance_mm)))
    diag_mm = math.sqrt(width_mm**2 + height_mm**2)
    fov_d = 2 * math.degrees(math.atan(diag_mm / (2 * distance_mm)))
    return fov_h, fov_v, fov_d


# ============================================================
# ★ Function: Process One Image ★
# ============================================================
def process_image(image_path, output_folder=None):
    print("\n" + "=" * 90)
    print(f"★ Processing image: {image_path}")
    print("=" * 90)

    if not os.path.isfile(image_path):
        print(f"  ⚠ Image file not found: {image_path}")
        return None

    image = cv2.imread(image_path)
    if image is None:
        print(f"  ⚠ cv2.imread could not read the image: {image_path}")
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # ================ Part 1: Circle Detection ================
    gray_blur = cv2.GaussianBlur(gray, (31, 31), 0)
    thresh = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 11, 1)

    kernel = np.ones((5, 5), np.uint8)
    closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, hierarchy = cv2.findContours(closing, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)

    drawing_image = image.copy()
    centers = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1000 or area > 50000:
            continue

        if len(cnt) < 5:
            continue

        x_bb, y_bb, cw_bb, ch_bb = cv2.boundingRect(cnt)
        touches_edge = (x_bb <= 2 or y_bb <= 2 or
                        x_bb + cw_bb >= w - 2 or y_bb + ch_bb >= h - 2)

        perimeter = cv2.arcLength(cnt, True)
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0

        ellipse = cv2.fitEllipse(cnt)
        (ccx, ccy), radius = cv2.minEnclosingCircle(cnt)

        if touches_edge:
            # Edge circle: use minEnclosingCircle only
            cx = int(round(ccx))
            cy = int(round(ccy))
            if cx < 0 or cx >= w or cy < 0 or cy >= h:
                continue
            cv2.circle(drawing_image, (cx, cy), int(radius), (0, 165, 255), 2)

        elif circularity < 0.5:
            (ex, ey), _, _ = ellipse
            cx = int(round(ex))
            cy = int(round(ey))
            cv2.ellipse(drawing_image, ellipse, (255, 0, 255), 2)

        else:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx = int(round(ccx))
                cy = int(round(ccy))
            cv2.ellipse(drawing_image, ellipse, (0, 255, 0), 2)

        centers.append((cx, cy))

    print(f"  Number of detected circles: {len(centers)}")

    if len(centers) < 5:
        print(f"  ⚠ Not enough points found")
        return None

    # ================ Finding the center ================
    pts = np.array(centers, dtype=float)

    mean_x, mean_y = np.mean(pts[:, 0]), np.mean(pts[:, 1])
    dists_to_mean = np.sqrt((pts[:, 0] - mean_x)**2 + (pts[:, 1] - mean_y)**2)

    median_dists = []
    for p in pts:
        d = np.median(np.sqrt((pts[:, 0] - p[0])**2 + (pts[:, 1] - p[1])**2))
        median_dists.append(d)
    median_dists = np.array(median_dists)

    score = dists_to_mean / (dists_to_mean.max() + 1e-9) + \
            median_dists / (median_dists.max() + 1e-9)
    center_idx = np.argmin(score)

    center_x, center_y = int(pts[center_idx][0]), int(pts[center_idx][1])

    # ================ Angle helper functions ================
    def angle_to_center(p):
        dx = p[0] - center_x
        dy = p[1] - center_y
        return math.degrees(math.atan2(dy, dx))

    def angle_diff_360(a, b):
        d = abs(a - b) % 360.0
        return min(d, 360.0 - d)

    def is_vertical_candidate(theta):
        return angle_diff_360(theta, 90.0) < INITIAL_TOLERANCE or \
               angle_diff_360(theta, 270.0) < INITIAL_TOLERANCE

    def is_horizontal_candidate(theta):
        return angle_diff_360(theta, 0.0) < INITIAL_TOLERANCE or \
               angle_diff_360(theta, 180.0) < INITIAL_TOLERANCE

    def find_reference(points, target_angles):
        if len(points) == 0:
            return None, None
        best = None
        best_diff = float('inf')
        for d_e, p, theta in points:
            diff = min(angle_diff_360(theta, ta) for ta in target_angles)
            if diff < best_diff:
                best_diff = diff
                best = (d_e, p, theta)
        return best, best_diff

    def filter_by_reference(points, ref_theta, tol):
        if ref_theta is None:
            return []
        result = []
        for d_e, p, theta in points:
            diff1 = angle_diff_360(theta, ref_theta)
            diff2 = angle_diff_360(theta, ref_theta + 180.0)
            diff = min(diff1, diff2)
            if diff < tol:
                result.append((d_e, p, theta))
        return result

    INITIAL_TOLERANCE = 8.0
    FINAL_TOLERANCE = 3.0

    cand_vertical = []
    cand_horizontal = []

    for p in pts:
        if int(p[0]) == center_x and int(p[1]) == center_y:
            continue
        theta = angle_to_center(p)
        d_e = np.sqrt((p[0]-center_x)**2 + (p[1]-center_y)**2)

        if is_vertical_candidate(theta):
            cand_vertical.append((d_e, p, theta))
        elif is_horizontal_candidate(theta):
            cand_horizontal.append((d_e, p, theta))

    cand_vertical.sort(key=lambda x: x[0])
    cand_horizontal.sort(key=lambda x: x[0])

    ref_v, _ = find_reference(cand_vertical, [90.0, 270.0])
    ref_h, _ = find_reference(cand_horizontal, [0.0, 180.0])

    vertical_raw = filter_by_reference(cand_vertical, ref_v[2] if ref_v else None, FINAL_TOLERANCE)
    horizontal_raw = filter_by_reference(cand_horizontal, ref_h[2] if ref_h else None, FINAL_TOLERANCE)

    vertical_points = [(None, p) for _, p, _ in vertical_raw]
    horizontal_points = [(None, p) for _, p, _ in horizontal_raw]

    # ================ 8 reference points ================
    img_h, img_w = gray.shape

    corners_target = {
        "top_left":     np.array([0, 0]),
        "top_right":    np.array([img_w - 1, 0]),
        "bottom_left":  np.array([0, img_h - 1]),
        "bottom_right": np.array([img_w - 1, img_h - 1]),
    }

    def find_closest_point_to(target, pts):
        best, best_d = None, float('inf')
        for p in pts:
            d = np.sqrt((p[0]-target[0])**2 + (p[1]-target[1])**2)
            if d < best_d:
                best_d = d
                best = p
        return best, best_d

    corner_points = {}
    for name, target in corners_target.items():
        p, d = find_closest_point_to(target, pts)
        corner_points[name] = p

    horizontal_right_all = sorted([p for _, p in horizontal_points if p[0] > center_x],
                                   key=lambda p: p[0])
    horizontal_left_all = sorted([p for _, p in horizontal_points if p[0] < center_x],
                                  key=lambda p: -p[0])
    vertical_above_all = sorted([p for _, p in vertical_points if p[1] < center_y],
                                 key=lambda p: p[1])
    vertical_below_all = sorted([p for _, p in vertical_points if p[1] > center_y],
                                 key=lambda p: -p[1])

    axis_points = {}
    if len(horizontal_right_all) > 0:
        axis_points["horizontal_right"] = horizontal_right_all[-1]
    if len(horizontal_left_all) > 0:
        axis_points["horizontal_left"] = horizontal_left_all[-1]
    if len(vertical_above_all) > 0:
        axis_points["vertical_above"] = vertical_above_all[0]
    if len(vertical_below_all) > 0:
        axis_points["vertical_below"] = vertical_below_all[0]

    # ================ r0 ================
    all_dists = sorted([(np.sqrt((p[0]-center_x)**2 + (p[1]-center_y)**2), p)
                        for p in pts], key=lambda x: x[0])

    near_4 = []
    for d, p in all_dists:
        if d < 1:
            continue
        near_4.append((d, p))
        if len(near_4) == 4:
            break

    r0_px = np.mean([d for d, _ in near_4])

    # ================ Computing D ================
    all_8_points = {}
    for name, p in corner_points.items():
        all_8_points[name] = p
    for name, p in axis_points.items():
        all_8_points[name] = p

    results = {}

    for name, p in all_8_points.items():
        x_measured_px = p[0] - center_x
        y_measured_px = p[1] - center_y

        r_measured_px = math.sqrt(x_measured_px**2 + y_measured_px**2)

        n_cols = int(np.floor(x_measured_px / r0_px + 0.5))
        n_rows = int(np.floor(y_measured_px / r0_px + 0.5))

        # ★★★ Print n_cols and n_rows ★★★
        print(f"  {name:<20s} → n_cols = {n_cols:>4d}, n_rows = {n_rows:>4d}")

        x_ideal_px = n_cols * r0_px
        y_ideal_px = n_rows * r0_px

        r_ideal_px = math.sqrt(x_ideal_px**2 + y_ideal_px**2)

        if r_ideal_px > 0:
            D = ((r_measured_px - r_ideal_px) / r_ideal_px) * 100.0
        else:
            D = 0.0

        results[name] = {
            "p_px": p,
            "x_measured_px": x_measured_px,
            "y_measured_px": y_measured_px,
            "x_ideal_px": x_ideal_px,
            "y_ideal_px": y_ideal_px,
            "r_measured_px": r_measured_px,
            "r_ideal_px": r_ideal_px,
            "n_cols": n_cols,
            "n_rows": n_rows,
            "D": D,
        }

    all_D = [r["D"] for r in results.values()]
    avg_D = np.mean(all_D)

    # ================ Saving the detected image ================
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)

    color_corner = (0, 165, 255)
    color_axis = (150, 50, 0)
    color_center = (0, 0, 255)

    for name, p in corner_points.items():
        cv2.line(drawing_image, (center_x, center_y),
                 (int(p[0]), int(p[1])), color_corner, 2, cv2.LINE_AA)
    for name, p in axis_points.items():
        cv2.line(drawing_image, (center_x, center_y),
                 (int(p[0]), int(p[1])), color_axis, 2, cv2.LINE_AA)

    for name, p in corner_points.items():
        p_int = (int(p[0]), int(p[1]))
        cv2.circle(drawing_image, p_int, 14, color_corner, -1)
        cv2.circle(drawing_image, p_int, 14, (255, 255, 255), 2)

    for name, p in axis_points.items():
        p_int = (int(p[0]), int(p[1]))
        cv2.circle(drawing_image, p_int, 14, color_axis, -1)
        cv2.circle(drawing_image, p_int, 14, (255, 255, 255), 2)

    cv2.drawMarker(drawing_image, (center_x, center_y),
                   color_center, cv2.MARKER_CROSS, 40, 3)
    cv2.circle(drawing_image, (center_x, center_y), 6, color_center, -1)

    image_save_path = None
    if output_folder:
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        image_save_path = os.path.join(output_folder, f"{image_name}_detected.png")
        cv2.imwrite(image_save_path, drawing_image)
        print(f"  ✓ Detected image saved: {image_save_path}")

    # ================ Computing FOV ================
    h_folder = os.path.basename(os.path.dirname(image_path))
    image_size = os.path.splitext(os.path.basename(image_path))[0]
    fov_values = None

    if h_folder in FOV_INPUT_DATA and image_size in FOV_INPUT_DATA[h_folder]:
        fov_data_input = FOV_INPUT_DATA[h_folder][image_size]
        width_mm = fov_data_input["width_mm"]
        height_mm = fov_data_input["height_mm"]
        distance_mm = extract_h_value(h_folder)

        if distance_mm is not None:
            fov_h, fov_v, fov_d = compute_fov(width_mm, height_mm, distance_mm)
            fov_values = {
                "h": distance_mm,
                "w": width_mm,
                "hgt": height_mm,
                "fov_h": fov_h,
                "fov_v": fov_v,
                "fov_d": fov_d,
            }
            print(f"  Horizontal FOV: {fov_h:.2f}° | Vertical FOV: {fov_v:.2f}° | Diagonal FOV: {fov_d:.2f}°")

    return {
        "results": results,
        "avg_D": avg_D,
        "image_path": image_path,
        "fov_values": fov_values,
        "image_size": image_size,
        "h_folder": h_folder,
    }


# ============================================================
# ★★ Batch Processing of Images ★★
# ============================================================
print("\n" + "=" * 90)
print("★ Starting Batch Processing ★")
print("=" * 90)

# ★★★ Enter the paths of the images here ★★★
image_paths = [
    "Xiaomi Redmi Note 8  pro/h1=62.26mm/3.4.jpg",  "Xiaomi Redmi Note 8  pro/h1=62.26mm/9.16.jpg",  "Xiaomi Redmi Note 8  pro/h1=62.26mm/1.1.jpg",
    "Xiaomi Redmi Note 8  pro/h2=77.16mm/3.4.jpg",  "Xiaomi Redmi Note 8  pro/h2=77.16mm/9.16.jpg",  "Xiaomi Redmi Note 8  pro/h2=77.16mm/1.1.jpg",
    "Xiaomi Redmi Note 8  pro/h3=90.94mm/3.4.jpg",  "Xiaomi Redmi Note 8  pro/h3=90.94mm/9.16.jpg",  "Xiaomi Redmi Note 8  pro/h3=90.94mm/1.1.jpg",
]

print(f"\n★ Number of input images: {len(image_paths)}")
for p in image_paths:
    print(f"  {p}")

all_results = {}

for img_path in image_paths:
    img_dir = os.path.dirname(img_path)
    result = process_image(img_path, output_folder=img_dir)

    if result is None:
        continue

    all_results[img_path] = result


# ============================================================
# ★★ Root Folder ★★
# ============================================================
combined_folder = extract_root_folder(image_paths)
os.makedirs(combined_folder, exist_ok=True)
print(f"\n★ Root folder: {combined_folder}")


# ============================================================
# ★★ FOV Summary Table ★★
# ============================================================
print("\n" + "=" * 90)
print("★ Building FOV Summary Table ★")
print("=" * 90)

size_display_map = {
    "3.4": "3:4",
    "9.16": "9:16",
    "1.1": "1:1",
}

summary_rows = []

for h_folder, sizes_dict in FOV_INPUT_DATA.items():
    h_value = extract_h_value(h_folder)
    if h_value is None:
        continue

    for size_name, dims in sizes_dict.items():
        width_mm = dims["width_mm"]
        height_mm = dims["height_mm"]
        fov_h, fov_v, fov_d = compute_fov(width_mm, height_mm, h_value)
        summary_rows.append({
            "h": h_value,
            "h_folder": h_folder,
            "size": size_name,
            "w": width_mm,
            "hgt": height_mm,
            "fov_h": fov_h,
            "fov_v": fov_v,
            "fov_d": fov_d,
        })

summary_rows.sort(key=lambda x: (x["h"], x["size"]))

fig_summary, ax_summary = plt.subplots(figsize=(16, 8))
ax_summary.axis('off')

table_rows = []
for row in summary_rows:
    table_rows.append([
        f"{row['h']:.2f}",
        size_display_map.get(row["size"], row["size"]),
        f"{row['w']:.2f} × {row['hgt']:.2f}",
        f"{row['fov_h']:.2f}",
        f"{row['fov_v']:.2f}",
        f"{row['fov_d']:.2f}",
    ])

summary_columns = ["h (mm)", "Size", "W × H (mm)",
                    "FOV-H (°)", "FOV-V (°)", "FOV-D (°)"]

summary_table = ax_summary.table(
    cellText=table_rows,
    colLabels=summary_columns,
    cellLoc='center',
    loc='center',
    colWidths=[0.12, 0.12, 0.22, 0.18, 0.18, 0.18],
)

summary_table.auto_set_font_size(False)
summary_table.set_fontsize(14)
summary_table.scale(1, 2.2)

for i in range(len(summary_columns)):
    cell = summary_table[(0, i)]
    cell.set_facecolor('#2c3e50')
    cell.set_text_props(color='white', fontweight='bold')
    cell.set_edgecolor('black')
    cell.set_linewidth(1.5)

h_to_color = {}
color_palette = ['#e8f4f8', '#fff5e6', '#e8f8e8', '#f0e8f8', '#f8e8e8', '#e8f8f8']
for idx, h_val in enumerate(sorted(set(row["h"] for row in summary_rows))):
    h_to_color[h_val] = color_palette[idx % len(color_palette)]

for i in range(1, len(table_rows) + 1):
    row_data = summary_rows[i - 1]
    row_color = h_to_color[row_data["h"]]

    for j in range(len(summary_columns)):
        cell = summary_table[(i, j)]
        cell.set_edgecolor('black')
        cell.set_linewidth(1)
        cell.set_facecolor(row_color)

        if j == 1:
            size = row_data["size"]
            if size == "3.4":
                cell.set_facecolor('#ffd9d9')
            elif size == "9.16":
                cell.set_facecolor('#d9e8ff')
            elif size == "1.1":
                cell.set_facecolor('#d9ffd9')

ax_summary.text(
    0.5, 1.00,
    "FOV Summary Table (all heights × all sizes)",
    ha='center', va='bottom',
    fontsize=16, fontweight='bold',
    transform=ax_summary.transAxes
)

plt.tight_layout()
summary_path = os.path.join(combined_folder, "FOV_Summary_Table.png")
plt.savefig(summary_path, dpi=200, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close(fig_summary)

print(f"  ✓ FOV summary table saved: {summary_path}")


# ============================================================
# ★★ D Bar Chart ★★
# ============================================================
print("\n" + "=" * 90)
print("★ Building D Bar Chart ★")
print("=" * 90)

size_display = {"3.4": "3:4", "9.16": "9:16", "1.1": "1:1"}
size_colors = {"3.4": "#000080", "9.16": "#87CEEB", "1.1": "#808080"}

points_order = [
    "top_left", "top_right", "bottom_left", "bottom_right"
]

bar_data = {}

for img_path, result in all_results.items():
    img_name = result["image_size"]
    h_folder = result["h_folder"]
    h_value = extract_h_value(h_folder)

    if h_value is None:
        continue

    if h_value not in bar_data:
        bar_data[h_value] = {}
    if img_name not in bar_data[h_value]:
        bar_data[h_value][img_name] = {}

    for point_name, point_result in result["results"].items():
        bar_data[h_value][img_name][point_name] = point_result["D"]

sorted_h_values = sorted(bar_data.keys())
n_h = len(sorted_h_values)

if n_h == 0:
    print("\n⚠ No data available for the bar chart")
else:
    n_sizes = 3
    n_points = len(points_order)

    fig_bars, axes_bars = plt.subplots(n_h, 1, figsize=(18, 5 * n_h))

    if n_h == 1:
        axes_bars = [axes_bars]

    for h_idx, h_val in enumerate(sorted_h_values):
        ax = axes_bars[h_idx]

        x_positions = []
        bar_heights = []
        bar_colors = []

        width = 0.20

        for s_idx, size_name in enumerate(["3.4", "9.16", "1.1"]):
            for p_idx, point_name in enumerate(points_order):
                x_pos = p_idx + (s_idx - 1) * width

                if (h_val in bar_data and
                    size_name in bar_data[h_val] and
                    point_name in bar_data[h_val][size_name]):
                    D_val = bar_data[h_val][size_name][point_name]
                else:
                    D_val = 0

                x_positions.append(x_pos)
                bar_heights.append(D_val)
                bar_colors.append(size_colors[size_name])

        bars = ax.bar(x_positions, bar_heights, width=width,
                      color=bar_colors, edgecolor='black', linewidth=0.8)

        for bar, val in zip(bars, bar_heights):
            h_bar = bar.get_height()
            va = 'bottom' if h_bar >= 0 else 'top'
            offset = max(abs(min(bar_heights)), abs(max(bar_heights))) * 0.02
            text_y = h_bar + offset if h_bar >= 0 else h_bar - offset
            ax.text(bar.get_x() + bar.get_width() / 2, text_y,
                    f'{val:+.1f}', ha='center', va=va,
                    fontsize=19, fontweight='bold')

        ax.axhline(0, color='black', linestyle='--', linewidth=1)

        ax.set_xticks(np.arange(len(points_order)))
        ax.set_xticklabels(points_order, fontsize=17, rotation=0, ha='right')
        ax.set_ylabel('D (%)', fontsize=14, fontweight='bold')
        ax.set_title(f"h = {h_val:.2f} mm", fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=size_colors["3.4"], edgecolor='black', label='3:4'),
            Patch(facecolor=size_colors["9.16"], edgecolor='black', label='9:16'),
            Patch(facecolor=size_colors["1.1"], edgecolor='black', label='1:1'),
        ]
        ax.legend(handles=legend_elements, fontsize=11, loc='best')

    plt.suptitle("Xiaomi Redmi Note 8 pro",
                 fontsize=18, fontweight='bold', y=1.00)

    plt.tight_layout()

    bars_path = os.path.join(combined_folder, "D_Comparison_Bars.png")
    plt.savefig(bars_path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig_bars)

    print(f"  ✓ D bar chart saved: {bars_path}")


print("\n" + "=" * 90)
print("★ Processing Complete ★")
print("=" * 90)
print(f"\n★ Final Outputs:")
print(f"  Root folder: {combined_folder}")
print(f"  1. FOV_Summary_Table.png    — FOV summary table")
print(f"  2. D_Comparison_Bars.png    — D bar chart")
print(f"  + detected images inside each image's folder")