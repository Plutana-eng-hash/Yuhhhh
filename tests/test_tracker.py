from yuhhhh.tracker import Detection, choose_nearest_detection


def test_choose_nearest_detection():
    center = (100, 100)
    detections = [
        Detection(0, 0, 20, 20, 0.9, 1),
        Detection(90, 90, 110, 110, 0.8, 2),
        Detection(180, 180, 200, 200, 0.7, 3),
    ]
    selected = choose_nearest_detection(detections, center)
    assert selected is detections[1]


def test_empty_detections_return_none():
    assert choose_nearest_detection([], (50, 50)) is None


def test_center_uses_box_midpoint():
    detection = Detection(10, 20, 30, 60, 0.5)
    assert detection.center == (20, 40)
