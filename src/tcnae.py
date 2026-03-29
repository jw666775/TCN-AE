import time

import numpy
import pandas
import tensorflow
import utilities
from tcn import TCN
from tensorflow.keras import optimizers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Activation
from tensorflow.keras.layers import Add
from tensorflow.keras.layers import AveragePooling1D
from tensorflow.keras.layers import Concatenate
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Lambda
from tensorflow.keras.layers import Multiply
from tensorflow.keras.layers import TimeDistributed
from tensorflow.keras.layers import UpSampling1D
from tensorflow.keras.models import Model


def _repeat_condition(condition, reference_sequence):
    steps = tensorflow.shape(reference_sequence)[1]
    expanded = tensorflow.expand_dims(condition, axis=1)
    return tensorflow.repeat(expanded, steps, axis=1)


def _expand_last_axis(values):
    return tensorflow.expand_dims(values, axis=1)


def _sequence_mean(sequence):
    return tensorflow.reduce_mean(sequence, axis=1)


def _sequence_std(sequence):
    mean = tensorflow.reduce_mean(sequence, axis=1, keepdims=True)
    variance = tensorflow.reduce_mean(tensorflow.square(sequence - mean), axis=1)
    return tensorflow.sqrt(variance + 1e-6)


def _apply_dynamic_channel_mix(sequence, mix_matrix):
    return tensorflow.matmul(sequence, mix_matrix)


def compute_mahalanobis_reconstruction_score(
    reconstructed,
    reference,
    error_window_length,
    smoothing_window,
    covariance_reg=1e-6,
    sample_fraction=0.98,
    random_seed=42,
):
    residual = numpy.asarray(reconstructed - reference)
    if residual.ndim == 3 and residual.shape[-1] == 1:
        residual = residual.squeeze(-1)
    if residual.ndim == 1:
        residual = residual[:, None]
    if residual.ndim != 2:
        raise ValueError("Expected reconstruction residuals with shape (steps, features).")
    if residual.shape[0] < error_window_length:
        return numpy.empty((0,), dtype="float32")

    error_windows = utilities.slide_window(
        pandas.DataFrame(residual),
        error_window_length,
        verbose=0,
    )
    error_windows = error_windows.reshape(-1, error_windows.shape[-1] * error_windows.shape[-2])
    if error_windows.shape[0] == 0:
        return numpy.empty((0,), dtype="float32")

    sample_size = max(1, min(error_windows.shape[0], int(round(error_windows.shape[0] * sample_fraction))))
    if sample_size < error_windows.shape[0]:
        rng = numpy.random.default_rng(random_seed)
        sel = rng.choice(error_windows.shape[0], size=sample_size, replace=False)
        fit_windows = error_windows[sel]
    else:
        fit_windows = error_windows

    mu = numpy.mean(fit_windows, axis=0)
    cov = numpy.cov(fit_windows, rowvar=False)
    cov = numpy.atleast_2d(cov)
    cov = cov + numpy.eye(cov.shape[0]) * covariance_reg

    sq_mahalanobis = utilities.mahalanobis_distance(X=error_windows, cov=cov, mu=mu)
    smoothing_window = max(1, int(smoothing_window))
    anomaly_score = numpy.convolve(
        sq_mahalanobis,
        numpy.ones((smoothing_window,), dtype="float32") / float(smoothing_window),
        mode="same",
    )
    anomaly_score = numpy.maximum(anomaly_score, 0.0)
    return numpy.sqrt(anomaly_score).astype("float32", copy=False)


class TCNAE:
    model = None

    def __init__(
        self,
        ts_dimension=1,
        dilations=(1, 2, 4, 8, 16),
        nb_filters=20,
        kernel_size=20,
        nb_stacks=1,
        padding="same",
        dropout_rate=0.00,
        filters_conv1d=8,
        activation_conv1d="linear",
        latent_sample_rate=42,
        pooler=AveragePooling1D,
        lr=0.001,
        conv_kernel_init="glorot_normal",
        loss="logcosh",
        use_early_stopping=False,
        error_window_length=128,
        validation_split=0.001,
        covariance_reg=1e-6,
        score_smoothing_window=50,
        condition_dim=0,
        condition_mode="none",
        condition_hidden_units=32,
        coupling_mode="none",
        coupling_hidden_units=32,
        verbose=1,
    ):
        self.ts_dimension = ts_dimension
        self.dilations = dilations
        self.nb_filters = nb_filters
        self.kernel_size = kernel_size
        self.nb_stacks = nb_stacks
        self.padding = padding
        self.dropout_rate = dropout_rate
        self.filters_conv1d = filters_conv1d
        self.activation_conv1d = activation_conv1d
        self.latent_sample_rate = latent_sample_rate
        self.pooler = pooler
        self.lr = lr
        self.conv_kernel_init = conv_kernel_init
        self.loss = self._resolve_loss(loss)
        self.use_early_stopping = use_early_stopping
        self.error_window_length = error_window_length
        self.validation_split = validation_split
        self.covariance_reg = covariance_reg
        self.score_smoothing_window = score_smoothing_window
        self.condition_dim = int(condition_dim or 0)
        self.condition_mode = condition_mode
        self.condition_hidden_units = condition_hidden_units
        self.requires_condition = self.condition_mode in ("concat", "film") and self.condition_dim > 0
        self.coupling_mode = coupling_mode
        self.coupling_hidden_units = coupling_hidden_units

        self.build_model(verbose=verbose)

    def _resolve_loss(self, loss):
        if loss == "logcosh":
            return tensorflow.keras.losses.LogCosh()
        return loss

    def build_model(self, verbose=1):
        tensorflow.keras.backend.clear_session()

        sampling_factor = self.latent_sample_rate
        signal_input = Input(batch_shape=(None, None, self.ts_dimension), name="signal_input")
        model_inputs = [signal_input]
        encoder_input = signal_input
        condition_input = None
        film_beta = None
        coupled_signal = signal_input

        if self.coupling_mode == "channel_mix":
            coupling_descriptor = Concatenate(name="coupling_descriptor")(
                [
                    Lambda(_sequence_mean, name="coupling_mean")(signal_input),
                    Lambda(_sequence_std, name="coupling_std")(signal_input),
                ]
            )
            coupling_hidden = Dense(
                self.coupling_hidden_units,
                activation="relu",
                name="coupling_hidden",
            )(coupling_descriptor)
            coupling_delta = Dense(
                self.ts_dimension * self.ts_dimension,
                activation="tanh",
                name="coupling_delta",
            )(coupling_hidden)
            coupling_delta = Lambda(
                lambda tensor: tensorflow.reshape(tensor, (-1, self.ts_dimension, self.ts_dimension)),
                name="coupling_delta_reshape",
            )(coupling_delta)
            coupling_identity = Lambda(
                lambda tensor: tensorflow.eye(self.ts_dimension, batch_shape=[tensorflow.shape(tensor)[0]]),
                name="coupling_identity",
            )(coupling_delta)
            coupling_matrix = Add(name="coupling_matrix")(
                [
                    coupling_identity,
                    Lambda(lambda tensor: 0.1 * tensor, name="coupling_delta_scale")(coupling_delta),
                ]
            )
            coupling_mixed = Lambda(
                lambda tensors: _apply_dynamic_channel_mix(tensors[0], tensors[1]),
                name="coupling_dynamic_mix",
            )([signal_input, coupling_matrix])
            coupling_gate = Dense(
                self.ts_dimension,
                activation="sigmoid",
                name="coupling_gate",
            )(coupling_hidden)
            coupling_gate = Lambda(_expand_last_axis, name="coupling_gate_expand")(coupling_gate)
            coupling_residual = Multiply(name="coupling_gated_mix")([coupling_mixed, coupling_gate])
            coupled_signal = Add(name="coupling_residual_add")([signal_input, coupling_residual])
            encoder_input = coupled_signal

        if self.requires_condition:
            condition_input = Input(shape=(self.condition_dim,), name="condition_input")
            model_inputs.append(condition_input)
            condition_encoded = Dense(
                self.condition_hidden_units,
                activation="relu",
                name="condition_encoder",
            )(condition_input)
            if self.condition_mode == "concat":
                repeated_condition = Lambda(
                    lambda tensors: _repeat_condition(tensors[0], tensors[1]),
                    name="repeat_condition",
                )([condition_encoded, coupled_signal])
                encoder_input = Concatenate(axis=-1, name="concat_condition")([coupled_signal, repeated_condition])
            elif self.condition_mode == "film":
                film_beta = Dense(
                    self.filters_conv1d,
                    activation="linear",
                    name="film_beta",
                )(condition_encoded)

        tcn_enc = TCN(
            nb_filters=self.nb_filters,
            kernel_size=self.kernel_size,
            nb_stacks=self.nb_stacks,
            dilations=self.dilations,
            padding=self.padding,
            use_skip_connections=True,
            dropout_rate=self.dropout_rate,
            return_sequences=True,
            kernel_initializer=self.conv_kernel_init,
            name="tcn-enc",
        )(encoder_input)

        enc_flat = Conv1D(
            filters=self.filters_conv1d,
            kernel_size=1,
            activation=self.activation_conv1d,
            padding=self.padding,
        )(tcn_enc)

        enc_pooled = self.pooler(
            pool_size=sampling_factor,
            strides=None,
            padding="valid",
            data_format="channels_last",
        )(enc_flat)
        enc_out = Activation("linear")(enc_pooled)
        if self.requires_condition and self.condition_mode == "film":
            film_beta = Lambda(_expand_last_axis, name="film_latent_beta_expand")(film_beta)
            enc_out = Add(name="film_latent_beta_apply")([enc_out, film_beta])

        dec_upsample = UpSampling1D(size=sampling_factor)(enc_out)
        dec_reconstructed = TCN(
            nb_filters=self.nb_filters,
            kernel_size=self.kernel_size,
            nb_stacks=self.nb_stacks,
            dilations=self.dilations,
            padding=self.padding,
            use_skip_connections=True,
            dropout_rate=self.dropout_rate,
            return_sequences=True,
            kernel_initializer=self.conv_kernel_init,
            name="tcn-dec",
        )(dec_upsample)
        output = Dense(self.ts_dimension, activation="linear")(dec_reconstructed)

        model = Model(inputs=model_inputs, outputs=[output])
        adam = optimizers.Adam(
            learning_rate=self.lr,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-08,
            amsgrad=True,
        )
        model.compile(loss=self.loss, optimizer=adam, metrics=[self.loss])

        if verbose > 1:
            model.summary()

        self.model = model

    def _prepare_inputs(self, X, condition=None):
        if not self.requires_condition:
            return X
        if condition is None:
            raise ValueError("This model requires `condition` input, but none was provided.")
        return [X, condition]

    def fit(self, train_X, train_Y, batch_size=32, epochs=40, verbose=1, train_condition=None, checkpoint_path=None):
        my_callbacks = []
        if checkpoint_path is not None:
            my_callbacks.append(
                ModelCheckpoint(
                    filepath=checkpoint_path,
                    monitor="val_loss",
                    save_best_only=True,
                    save_weights_only=True,
                    verbose=0,
                )
            )
        if self.use_early_stopping:
            my_callbacks.append(
                EarlyStopping(
                    monitor="val_loss",
                    patience=2,
                    min_delta=1e-4,
                    restore_best_weights=True,
                )
            )

        keras_verbose = 0
        if verbose > 0:
            print("> Starting the Training...")
            keras_verbose = 2

        start = time.time()
        history = self.model.fit(
            self._prepare_inputs(train_X, condition=train_condition),
            train_Y,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=self.validation_split,
            shuffle=True,
            callbacks=my_callbacks or None,
            verbose=keras_verbose,
        )

        if checkpoint_path is not None:
            self.model.load_weights(checkpoint_path)

        if verbose > 0:
            print("> Training Time :", round(time.time() - start), "seconds.")

        return history

    def reconstruct(self, test_X, condition=None, verbose=0):
        reconstructed = self.model.predict(self._prepare_inputs(test_X, condition=condition), verbose=verbose)
        if reconstructed.shape[1] < test_X.shape[1]:
            reconstructed = numpy.pad(
                reconstructed,
                ((0, 0), (0, test_X.shape[1] - reconstructed.shape[1]), (0, 0)),
                mode="constant",
            )
        return reconstructed

    def predict(self, test_X, condition=None):
        X_rec = self.reconstruct(test_X, condition=condition, verbose=0)
        return compute_mahalanobis_reconstruction_score(
            reconstructed=X_rec,
            reference=test_X,
            error_window_length=self.error_window_length,
            smoothing_window=self.score_smoothing_window,
            covariance_reg=self.covariance_reg,
        )


class LSTMAE:
    model = None
    requires_condition = False

    def __init__(
        self,
        ts_dimension=1,
        latent_units=32,
        decoder_units=32,
        lr=0.001,
        loss="logcosh",
        validation_split=0.05,
        use_early_stopping=False,
        verbose=1,
    ):
        self.ts_dimension = ts_dimension
        self.latent_units = latent_units
        self.decoder_units = decoder_units
        self.lr = lr
        self.loss = self._resolve_loss(loss)
        self.validation_split = validation_split
        self.use_early_stopping = use_early_stopping

        self.build_model(verbose=verbose)

    def _resolve_loss(self, loss):
        if loss == "logcosh":
            return tensorflow.keras.losses.LogCosh()
        return loss

    def build_model(self, verbose=1):
        tensorflow.keras.backend.clear_session()

        signal_input = Input(batch_shape=(None, None, self.ts_dimension), name="signal_input")
        encoded = LSTM(self.latent_units, return_sequences=False, name="lstm-enc")(signal_input)
        latent = Dense(self.latent_units, activation="tanh", name="latent")(encoded)
        repeated = Lambda(
            lambda tensors: _repeat_condition(tensors[0], tensors[1]),
            name="repeat_latent",
        )([latent, signal_input])
        decoded = LSTM(self.decoder_units, return_sequences=True, name="lstm-dec")(repeated)
        output = TimeDistributed(Dense(self.ts_dimension, activation="linear"), name="reconstruction")(decoded)

        model = Model(inputs=[signal_input], outputs=[output])
        adam = optimizers.Adam(learning_rate=self.lr, amsgrad=True)
        model.compile(loss=self.loss, optimizer=adam, metrics=[self.loss])

        if verbose > 1:
            model.summary()

        self.model = model

    def fit(self, train_X, train_Y, batch_size=32, epochs=40, verbose=1, train_condition=None, checkpoint_path=None):
        del train_condition
        my_callbacks = []
        if checkpoint_path is not None:
            my_callbacks.append(
                ModelCheckpoint(
                    filepath=checkpoint_path,
                    monitor="val_loss",
                    save_best_only=True,
                    save_weights_only=True,
                    verbose=0,
                )
            )
        if self.use_early_stopping:
            my_callbacks.append(
                EarlyStopping(
                    monitor="val_loss",
                    patience=2,
                    min_delta=1e-4,
                    restore_best_weights=True,
                )
            )

        keras_verbose = 0
        if verbose > 0:
            print("> Starting the Training...")
            keras_verbose = 2

        start = time.time()
        history = self.model.fit(
            train_X,
            train_Y,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=self.validation_split,
            shuffle=True,
            callbacks=my_callbacks or None,
            verbose=keras_verbose,
        )

        if checkpoint_path is not None:
            self.model.load_weights(checkpoint_path)

        if verbose > 0:
            print("> Training Time :", round(time.time() - start), "seconds.")

        return history

    def reconstruct(self, test_X, condition=None, verbose=0):
        del condition
        return self.model.predict(test_X, verbose=verbose)
