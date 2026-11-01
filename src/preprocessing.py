"""Preprocessing for Pedestrian Object Detection."""
def prepare_data(samples: list[dict], max_eval: int = 25):
    return samples[:max_eval]
