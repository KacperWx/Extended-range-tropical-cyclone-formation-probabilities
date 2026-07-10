import cpuinfo
print(cpuinfo.get_cpu_info()['flags'])

import tensorflow as tf

print(tf.__version__)
print("Num GPUs:", len(tf.config.list_physical_devices('GPU')))
print("TensorFlow working!")

# Used this to check for my device's eligibility to run the model