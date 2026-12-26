"""Read an uploaded CSV or Excel file into a DataFrame, entirely in memory.

Nothing here touches the disk: the caller hands over a file-like object and
receives a DataFrame, or a user-friendly `EngineError`.
"""

import csv
import io
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from engine.errors import DataReadError, DataTooLargeError, InsufficientDataError
from settings.defaults import AutoMLConfig

_DELIMITER_CANDIDATES = ",;\t|"
_DEFAULT_DELIMITER = ","
_SNIFF_SAMPLE_CHARS = 8192
# Raised by openpyxl/pandas for non-zip data, zips that are not workbooks, and bad sheets.
_EXCEL_READ_ERRORS = (zipfile.BadZipFile, KeyError, ValueError)


def read_table(file_obj: BinaryIO, filename: str, config: AutoMLConfig) -> pd.DataFrame:
    """Read a `.csv` or `.xlsx` upload and enforce the configured row limits."""
    read_bytes = _select_reader(filename)

    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    data = file_obj.read()
    if not data:
        raise DataReadError("The uploaded file is empty.")

    # One extra row is enough to know the limit was exceeded, without loading it all.
    table = read_bytes(data, config.max_rows + 1)
    _validate_row_count(table, config)
    return table


def _select_reader(filename: str) -> Callable[[bytes, int], pd.DataFrame]:
    suffix = Path(filename).suffix.lower()
    try:
        return _READERS[suffix]
    except KeyError:
        supported = ", ".join(sorted(_READERS))
        raise DataReadError(
            f"Unsupported file type '{suffix or filename}'. Please upload one of: {supported}."
        ) from None


def _read_csv(data: bytes, nrows: int) -> pd.DataFrame:
    text = _decode_text(data)
    delimiter = _detect_delimiter(text)
    try:
        return pd.read_csv(io.StringIO(text), sep=delimiter, nrows=nrows)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise DataReadError("The CSV file is empty or malformed.") from error


def _read_excel(data: bytes, nrows: int) -> pd.DataFrame:
    try:
        return pd.read_excel(
            io.BytesIO(data), sheet_name=0, nrows=nrows, engine="openpyxl"
        )
    except _EXCEL_READ_ERRORS as error:
        raise DataReadError(
            "The Excel file is corrupt or not a valid .xlsx workbook."
        ) from error


def _decode_text(data: bytes) -> str:
    """Decode as UTF-8 (dropping any BOM), falling back to Latin-1, which never fails."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _detect_delimiter(text: str) -> str:
    sample = text[:_SNIFF_SAMPLE_CHARS]
    try:
        return csv.Sniffer().sniff(sample, delimiters=_DELIMITER_CANDIDATES).delimiter
    except csv.Error:
        return _DEFAULT_DELIMITER


def _validate_row_count(table: pd.DataFrame, config: AutoMLConfig) -> None:
    if len(table) > config.max_rows:
        raise DataTooLargeError(
            f"The file has more than {config.max_rows:,} rows, which is the maximum supported."
        )
    if len(table) < config.min_rows:
        raise InsufficientDataError(
            f"The file has only {len(table)} rows; at least {config.min_rows} are needed "
            "to train a reliable model."
        )


_READERS: dict[str, Callable[[bytes, int], pd.DataFrame]] = {
    ".csv": _read_csv,
    ".xlsx": _read_excel,
}
