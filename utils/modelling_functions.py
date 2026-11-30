import os

import numpy as np
import tensorflow as tf

def encode_labels(frame, class_to_index):
    encoded = frame["description"].map(class_to_index)

    if encoded.isna().any():
        raise ValueError("Unknown labels found in the dataset.")

    return encoded.to_numpy(dtype=np.int32)