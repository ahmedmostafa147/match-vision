import numpy as np

from match_vision.detection.onnx import boxes, prepare


def test_the_picture_fits_the_network():
    x, scale, border = prepare(np.zeros((600, 1280, 3), np.uint8))
    assert x.shape == (1, 3, 928, 1920) and scale == 1.5 and border == (0, 14)
    assert x.max() < 0.5 and x[0, 0, 0, 0] == np.float32(114) / 255  # grey border, black picture


def test_boxes_come_back_to_the_picture():
    out = np.zeros((1, 84, 5), np.float32)
    #               cx   cy   w   h   person
    out[0, :5, 0] = 300, 314, 60, 150, 0.9
    out[0, :5, 1] = 303, 314, 60, 150, 0.8  # the same person again
    out[0, :5, 2] = 900, 314, 60, 150, 0.1  # not sure enough
    out[0, :5, 3] = 600, 314, 60, 150, 0.5
    out[0, 6, 3] = 0.7  # more like another class
    out[0, :5, 4] = 0, 314, 60, 150, 0.4  # half outside the picture
    found = boxes(out, 1.5, (0, 14), (600, 1280, 3))
    assert found.round().tolist() == [[180, 150, 220, 250], [0, 150, 20, 250]]


def test_an_empty_pitch():
    assert boxes(np.zeros((1, 84, 9), np.float32), 1, (0, 0), (600, 1280, 3)).shape == (0, 4)
