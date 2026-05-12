"""
severity.py — Pothole Severity Classification Module

Classifies detected potholes into severity levels (Small, Medium, Large)
based on bounding box area relative to image area. This module is imported
by detect_image.py, detect_video.py, and detect_webcam.py.

========================================================
TERMINAL COMMAND (standalone test):
    python severity.py
========================================================

EXPECTED OUTPUT:
    ✅ Severity classification test results
    ✅ All edge cases handled

USAGE IN OTHER MODULES:
    from severity import classify_severity, get_severity_color, SEVERITY_CONFIG
========================================================

DEBUGGING:
    - If severity seems wrong, adjust thresholds in SEVERITY_CONFIG
    - Area percentage = (bbox_area / image_area) * 100
"""

# ========================== SEVERITY CONFIGURATION ==========================
# Thresholds are based on bbox area as a percentage of total image area.
# These can be adjusted based on real-world testing and domain expertise.

SEVERITY_CONFIG = {
    "Small": {
        "min_pct": 0.0,
        "max_pct": 1.5,
        "color_bgr": (0, 200, 0),       # Green
        "color_rgb": (0, 200, 0),        # Green
        "hex": "#00C800",
        "risk_level": 1,
        "description": "Minor surface damage, low risk",
    },
    "Medium": {
        "min_pct": 1.5,
        "max_pct": 4.0,
        "color_bgr": (0, 200, 255),      # Yellow/Orange
        "color_rgb": (255, 200, 0),      # Yellow/Orange
        "hex": "#FFC800",
        "risk_level": 2,
        "description": "Moderate damage, needs attention",
    },
    "Large": {
        "min_pct": 4.0,
        "max_pct": 100.0,
        "color_bgr": (0, 0, 255),        # Red
        "color_rgb": (255, 0, 0),        # Red
        "hex": "#FF0000",
        "risk_level": 3,
        "description": "Severe damage, urgent repair needed",
    },
}


# ========================== CLASSIFICATION FUNCTIONS ==========================
def classify_severity(bbox_area, img_area):
    """
    Classify pothole severity based on bounding box area relative to image area.

    Args:
        bbox_area (float): Area of the bounding box in pixels (width * height).
        img_area (float): Total area of the image in pixels (img_w * img_h).

    Returns:
        str: Severity level — "Small", "Medium", or "Large".

    Raises:
        ValueError: If img_area is zero or negative.

    Example:
        >>> classify_severity(5000, 640*480)
        'Small'
        >>> classify_severity(20000, 640*480)
        'Large'
    """
    if img_area <= 0:
        raise ValueError(f"img_area must be positive, got {img_area}")

    percentage = (bbox_area / img_area) * 100

    for severity, config in SEVERITY_CONFIG.items():
        if config["min_pct"] <= percentage < config["max_pct"]:
            return severity

    # Fallback (should not reach here with proper config)
    return "Large"


def classify_severity_detailed(bbox_area, img_area):
    """
    Classify pothole severity and return detailed information.

    Args:
        bbox_area (float): Area of the bounding box in pixels.
        img_area (float): Total area of the image in pixels.

    Returns:
        dict: Dictionary containing:
            - severity (str): "Small", "Medium", or "Large"
            - percentage (float): Area percentage
            - color_bgr (tuple): BGR color for OpenCV drawing
            - color_rgb (tuple): RGB color
            - risk_level (int): 1 (low) to 3 (high)
            - description (str): Human-readable description
    """
    if img_area <= 0:
        raise ValueError(f"img_area must be positive, got {img_area}")

    percentage = (bbox_area / img_area) * 100
    severity = classify_severity(bbox_area, img_area)
    config = SEVERITY_CONFIG[severity]

    return {
        "severity": severity,
        "percentage": round(percentage, 4),
        "color_bgr": config["color_bgr"],
        "color_rgb": config["color_rgb"],
        "hex": config["hex"],
        "risk_level": config["risk_level"],
        "description": config["description"],
    }


def get_severity_color(severity, color_space="bgr"):
    """
    Get the color associated with a severity level.

    Args:
        severity (str): "Small", "Medium", or "Large".
        color_space (str): "bgr" for OpenCV or "rgb" for other uses.

    Returns:
        tuple: Color tuple (B, G, R) or (R, G, B).
    """
    config = SEVERITY_CONFIG.get(severity, SEVERITY_CONFIG["Large"])
    if color_space == "rgb":
        return config["color_rgb"]
    return config["color_bgr"]


def get_severity_from_bbox(x1, y1, x2, y2, img_w, img_h):
    """
    Convenience function: classify severity from raw bounding box coordinates.

    Args:
        x1, y1, x2, y2 (int): Bounding box pixel coordinates.
        img_w, img_h (int): Image dimensions.

    Returns:
        tuple: (severity_str, color_bgr, percentage)
    """
    bbox_area = abs(x2 - x1) * abs(y2 - y1)
    img_area = img_w * img_h
    severity = classify_severity(bbox_area, img_area)
    color = get_severity_color(severity)
    percentage = (bbox_area / img_area) * 100
    return severity, color, round(percentage, 4)


# ========================== SELF-TEST ==========================
def _run_tests():
    """
    Run self-tests to verify severity classification logic.
    """
    print("=" * 60)
    print("  SEVERITY MODULE — SELF-TEST")
    print("=" * 60)

    # Test image: 640x480 = 307200 pixels
    img_w, img_h = 640, 480
    img_area = img_w * img_h

    test_cases = [
        # (bbox_w, bbox_h, expected_severity)
        (20, 15, "Small"),       # 300 px = 0.098% — Small
        (50, 40, "Small"),       # 2000 px = 0.651% — Small
        (80, 60, "Medium"),      # 4800 px = 1.56% — Medium
        (120, 90, "Medium"),     # 10800 px = 3.52% — Medium
        (200, 150, "Large"),     # 30000 px = 9.77% — Large
        (400, 300, "Large"),     # 120000 px = 39.06% — Large
    ]

    all_pass = True
    for bbox_w, bbox_h, expected in test_cases:
        bbox_area = bbox_w * bbox_h
        result = classify_severity(bbox_area, img_area)
        pct = (bbox_area / img_area) * 100
        passed = result == expected
        icon = "PASS" if passed else "FAIL"
        print(f"  [{icon}] {bbox_w}x{bbox_h} = {pct:.2f}% -> {result} "
              f"(expected: {expected})")
        if not passed:
            all_pass = False

    # Test detailed function
    print("\n  Detailed classification test:")
    detail = classify_severity_detailed(10800, img_area)
    print(f"  {detail}")

    # Test convenience function
    print("\n  Convenience function test:")
    sev, col, pct = get_severity_from_bbox(100, 100, 300, 250, img_w, img_h)
    print(f"  BBox (100,100)-(300,250): {sev}, color={col}, area={pct}%")

    # Edge case: zero area
    print("\n  Edge case tests:")
    try:
        classify_severity(0, img_area)
        print("  [PASS] Zero bbox area handled")
    except Exception as e:
        print(f"  [FAIL] Zero bbox area: {e}")

    try:
        classify_severity(100, 0)
        print("  [FAIL] Zero image area should raise ValueError")
    except ValueError:
        print("  [PASS] Zero image area correctly raises ValueError")

    print()
    if all_pass:
        print("  ✅ ALL TESTS PASSED")
    else:
        print("  ❌ SOME TESTS FAILED")
    print()


if __name__ == "__main__":
    _run_tests()
