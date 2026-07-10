# Training data and forming the model

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
import numpy as np
import os

# tailored loss function
def weighted_bce(y_true, y_pred):
    pos_weight = 200  # strongly penalises lesser genesis pixels
    bce = -(pos_weight * y_true * tf.math.log(y_pred + 1e-7) +  # weighted positive term
            (1 - y_true) * tf.math.log(1 - y_pred + 1e-7))       # negative term
    return tf.reduce_mean(bce)  # returns the average loss

def modelprep(X, y):

    def preprocessing(X, y):
        y = np.clip(y, 0, 1) # binary labels
        X = np.clip(X, -5, 5) # clips extreme values

        #
        X = X[:, :360, :, :]
        y = y[:, :360, :, :]

        # Reduce resolution by 3x to get (N, 120, 240, channels), helping with memory usage and reducing computation
        X = X[:, ::3, ::3, :]
        y = y[:, ::3, ::3, :]

        # Splitting into training and validation sets 80 to 20
        split = int(0.8 * len(X))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        return X_train, X_val, y_train, y_val

    def build_model(input_shape=(120, 240, 3)):
        inputs = layers.Input(shape=input_shape)  # defining input layer

        # encoding (downsampling path), gradually reduced resolution and increased feature depth
        c1 = layers.Conv2D(32, 3, padding='same')(inputs) # conv layer
        c1 = layers.BatchNormalization()(c1) # normalisation
        c1 = layers.Activation('relu')(c1) # activation
        c1 = layers.Conv2D(32, 3, padding='same')(c1)
        c1 = layers.BatchNormalization()(c1)
        c1 = layers.Activation('relu')(c1)
        p1 = layers.MaxPooling2D()(c1) # downsample

        c2 = layers.Conv2D(64, 3, padding='same')(p1)
        c2 = layers.BatchNormalization()(c2)
        c2 = layers.Activation('relu')(c2)
        c2 = layers.Conv2D(64, 3, padding='same')(c2)
        c2 = layers.BatchNormalization()(c2)
        c2 = layers.Activation('relu')(c2)
        p2 = layers.MaxPooling2D()(c2)

        # Bottleneck (deepest layer), highest level features
        b = layers.Conv2D(128, 3, padding='same')(p2)
        b = layers.BatchNormalization()(b)
        b = layers.Activation('relu')(b)
        b = layers.Dropout(0.3)(b)  # regularisation to reduce overfitting

        # Decoder (upsampling path), combining highest level features and finer details
        u1 = layers.UpSampling2D()(b) # upsample
        u1 = layers.Concatenate()([u1, c2]) # skip connection
        c3 = layers.Conv2D(64, 3, padding='same')(u1)
        c3 = layers.BatchNormalization()(c3)
        c3 = layers.Activation('relu')(c3)

        u2 = layers.UpSampling2D()(c3)
        u2 = layers.Concatenate()([u2, c1]) # skip connection
        c4 = layers.Conv2D(32, 3, padding='same')(u2)
        c4 = layers.BatchNormalization()(c4)
        c4 = layers.Activation('relu')(c4)

        # output layer
        outputs = layers.Conv2D(1, 1, activation='sigmoid')(c4) # probability plot

        return Model(inputs, outputs)

    def modelcompiling(model):

        # model with optimizer, loss, and evaluation metrics
        model.compile(
            optimizer=Adam(learning_rate=1e-4), # Supports my dataset with noisy gradients
            loss=weighted_bce, #custom loss function
            metrics=[
                tf.keras.metrics.AUC(curve='PR'),  # precision-recall AUC
                tf.keras.metrics.BinaryAccuracy(threshold=0.1)  # low threshold ideal for rarer positives, identification of non-genesis pixels is much easier
            ]
        )

        model.summary()  # print architecture
        return model

    def modeltraining(model, X_train, y_train, X_val, y_val):
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),# validation monitoring
            batch_size=2, # small batch chosen due to large grid
            epochs=30,# number of batches model to be trained with
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    patience=5,
                    restore_best_weights=True
                )
            ]
        )
        return history

    def modelpredict(model, X_val):
        y_pred = model.predict(X_val)  # predictions

        # diagnostics
        print(f"Prediction shape: {y_pred.shape}")
        print(f"Prediction range: {y_pred.min()} to {y_pred.max()}")

        return y_pred

    # pipeline
    X_train, X_val, y_train, y_val = preprocessing(X, y) # pre-processing: resolution scaling and splitting of data
    model = build_model(input_shape=(120, 240, 3)) # model construction: encoding, bottleneck and decoder stages
    model = modelcompiling(model) # model compiling: with optimiser, loss, and evaluation metrics
    history = modeltraining(model, X_train, y_train, X_val, y_val) # Inputting prepared data to train model
    y_pred = modelpredict(model, X_val) # probability range output from validation set

    # Saves trained model
    output_dir = "Saved Model"
    os.makedirs(output_dir, exist_ok=True)
    model.save(os.path.join(output_dir, "tc_genesis_model.keras"))
    print(f"Model saved to {output_dir}")

# def loadmodel():
#     # Load saved model with custom loss function
#     model = tf.keras.models.load_model(
#         "Saved Model/tc_genesis_model.keras",
#         custom_objects={"weighted_bce": weighted_bce}
#     )
#     return model

