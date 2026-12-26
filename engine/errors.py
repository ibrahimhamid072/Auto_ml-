"""Exceptions raised on purpose by the engine.

The UI catches `EngineError` and shows its message to the user, so every
message must be written for a non-technical reader.
"""


class EngineError(Exception):
    """Base class for every error the engine raises deliberately."""


class DataReadError(EngineError):
    """The uploaded file could not be read (corrupt, unsupported format, bad encoding)."""


class SchemaError(EngineError):
    """The data's structure is unusable (e.g. no columns, duplicate column names)."""


class InsufficientDataError(EngineError):
    """There is not enough data to train a trustworthy model."""


class InvalidTargetError(EngineError):
    """The chosen target column cannot be used (missing, empty, or constant)."""


class DataTooLargeError(EngineError):
    """The dataset exceeds the maximum size the engine accepts."""


class ModelTrainingError(EngineError):
    """All candidate models failed to train or produce valid validation scores."""


class ArtifactError(EngineError):
    """A saved model artifact could not be written, loaded, or validated."""
