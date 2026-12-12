"""NumPy and OpenCV appearance template for standalone CPU deployments."""
import cv2
import numpy as np


def template_features(rgb, mode):
    image = rgb.astype(np.float32) / 255
    if mode == "texture":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        local = cv2.GaussianBlur(gray, (0, 0), 3)
        return np.stack([local, np.abs(gray - local)], axis=-1)
    return image


class Template:
    def __init__(self, mean, std, mode="rgb", floor=0.025, smoothing=1, top=0.01):
        self.mean, self.std, self.mode = mean, std, mode
        self.floor, self.smoothing, self.top = floor, smoothing, top

    def __call__(self, rgb):
        features = template_features(rgb, self.mode)
        anomaly = (np.abs(features - self.mean) / np.maximum(self.std, self.floor)).mean(axis=-1)
        if self.smoothing:
            anomaly = cv2.GaussianBlur(anomaly, (0, 0), self.smoothing)
        flat = anomaly.ravel()
        count = max(1, round(len(flat) * self.top))
        return float(np.partition(flat, len(flat) - count)[-count:].mean()), anomaly

    def save(self, path):
        np.savez_compressed(path, mean=self.mean, std=self.std, mode=self.mode, floor=self.floor,
                            smoothing=self.smoothing, top=self.top)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls(data["mean"], data["std"], str(data["mode"]), float(data["floor"]),
                       float(data["smoothing"]), float(data["top"]))
