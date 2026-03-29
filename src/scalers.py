import numpy

try:
    from sklearn.preprocessing import MinMaxScaler as SklearnMinMaxScaler
    from sklearn.preprocessing import StandardScaler as SklearnStandardScaler
except ImportError:
    SklearnMinMaxScaler = None
    SklearnStandardScaler = None


class _BaseScaler:
    def fit_transform(self, values):
        return self.fit(values).transform(values)


class FallbackStandardScaler(_BaseScaler):
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, values):
        arr = numpy.asarray(values, dtype=float)
        self.mean_ = arr.mean(axis=0)
        self.scale_ = arr.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, values):
        arr = numpy.asarray(values, dtype=float)
        return (arr - self.mean_) / self.scale_


class FallbackMinMaxScaler(_BaseScaler):
    def __init__(self):
        self.min_ = None
        self.range_ = None

    def fit(self, values):
        arr = numpy.asarray(values, dtype=float)
        data_min = arr.min(axis=0)
        data_max = arr.max(axis=0)
        data_range = data_max - data_min
        data_range[data_range == 0] = 1.0
        self.min_ = data_min
        self.range_ = data_range
        return self

    def transform(self, values):
        arr = numpy.asarray(values, dtype=float)
        return (arr - self.min_) / self.range_


def StandardScaler():
    if SklearnStandardScaler is not None:
        return SklearnStandardScaler()
    return FallbackStandardScaler()


def MinMaxScaler():
    if SklearnMinMaxScaler is not None:
        return SklearnMinMaxScaler()
    return FallbackMinMaxScaler()
