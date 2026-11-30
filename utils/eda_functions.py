import matplotlib as plt
import tensorflow as tf

def get_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = image / 255
    return image