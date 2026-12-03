"""Read the XML text of an .ork file (zip, gzip or plain XML) with a decompressed-size guard."""

from __future__ import annotations

import gzip
import lzma
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import BinaryIO

MAX_XML_BYTES = 200 * 1024 * 1024     # zip-bomb guard: largest accepted uncompressed document
_ZIP_MAGIC = b"PK"
_GZIP_MAGIC = b"\x1f\x8b"
# Errors raised by the zip / gzip / deflate / lzma decoders for corrupt compressed data
_DECOMPRESSION_ERRORS = (zipfile.BadZipFile, gzip.BadGzipFile, zlib.error, lzma.LZMAError, EOFError)


class OrkFormatError(ValueError):
    """The file is not a readable OpenRocket document; the message is meant for the user."""


def read_ork_xml(path: str | Path) -> str:
    """Return the XML text of an .ork file, detecting zip / gzip / plain XML by the magic bytes."""
    path = Path(path)
    try:
        with path.open("rb") as handle:
            magic = handle.read(2)
            handle.seek(0)
            if magic == _ZIP_MAGIC:
                data = _read_zip_entry(handle, path)
            elif magic == _GZIP_MAGIC:
                data = _read_limited(gzip.GzipFile(fileobj=handle), path)
            else:
                data = _read_limited(handle, path)
    except OSError as error:
        raise OrkFormatError(f"cannot read {path.name}: {error}") from error
    return _decode(data, path)


def parse_ork_root(xml_text: str, path: str | Path) -> ET.Element:
    """Parse XML text and return the <openrocket> root element."""
    name = Path(path).name
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as error:
        raise OrkFormatError(f"{name} is not valid OpenRocket XML ({error})") from error
    if root.tag != "openrocket":
        raise OrkFormatError(f"{name} is not an OpenRocket document (root element <{root.tag}>)")
    return root


def _read_zip_entry(handle: BinaryIO, path: Path) -> bytes:
    """Bytes of the 'rocket.ork' entry (or the single *.ork entry) of a zipped .ork."""
    try:
        with zipfile.ZipFile(handle) as archive:
            entry = _choose_zip_entry(archive, path)
            if entry.file_size > MAX_XML_BYTES:
                raise _too_large(path)
            with archive.open(entry) as member:
                return _read_limited(member, path)
    except _DECOMPRESSION_ERRORS as error:
        raise OrkFormatError(f"{path.name} is a corrupt .ork archive ({error})") from error
    except (RuntimeError, NotImplementedError) as error:     # encrypted entry / unsupported compression method
        raise OrkFormatError(f"{path.name} uses an unsupported zip feature ({error})") from error


def _choose_zip_entry(archive: zipfile.ZipFile, path: Path) -> zipfile.ZipInfo:
    names = archive.namelist()
    if "rocket.ork" in names:
        return archive.getinfo("rocket.ork")
    ork_entries = [name for name in names if name.lower().endswith(".ork")]
    if len(ork_entries) == 1:
        return archive.getinfo(ork_entries[0])
    raise OrkFormatError(f"{path.name} is a zip archive without a rocket.ork entry")


def _read_limited(stream: BinaryIO, path: Path) -> bytes:
    """Read at most MAX_XML_BYTES (raising beyond that), turning decompression errors into OrkFormatError."""
    try:
        data = stream.read(MAX_XML_BYTES + 1)
    except _DECOMPRESSION_ERRORS as error:
        raise OrkFormatError(f"{path.name} is a corrupt compressed .ork file ({error})") from error
    if len(data) > MAX_XML_BYTES:
        raise _too_large(path)
    return data


def _too_large(path: Path) -> OrkFormatError:
    return OrkFormatError(f"{path.name} expands to more than {MAX_XML_BYTES // (1024 * 1024)} MB; refusing to load it")


def _decode(data: bytes, path: Path) -> str:
    if not data.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"<"):
        raise OrkFormatError(f"{path.name} is not an OpenRocket .ork file")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise OrkFormatError(f"{path.name} is not UTF-8 encoded XML ({error})") from error
