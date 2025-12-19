from keras.saving import register_keras_serializable
from keras import backend as K
import tensorflow as tf

@register_keras_serializable()
def euclidean_distance(vectors):
    x, y = vectors
    return K.sqrt(K.maximum(K.sum(K.square(x - y), axis=1, keepdims=True), K.epsilon()))

m = tf.keras.models.load_model(
    "siamese_surface_defect_model.h5",
    custom_objects={"euclidean_distance": euclidean_distance},
    compile=False
)

m.summary()
