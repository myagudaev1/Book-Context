"""DRM detection on synthetic EPUB containers."""

import zipfile

import pytest

from backend.ingest import DRMError, UnsupportedFileError
from backend.ingest.epub import check_drm

ADOBE_ENCRYPTION = """<?xml version="1.0"?>
<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"
            xmlns:enc="http://www.w3.org/2001/04/xmlenc#">
  <enc:EncryptedData>
    <enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/>
    <enc:CipherData><enc:CipherReference URI="OEBPS/chapter1.xhtml"/></enc:CipherData>
  </enc:EncryptedData>
</encryption>"""

FONT_ONLY_ENCRYPTION = """<?xml version="1.0"?>
<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"
            xmlns:enc="http://www.w3.org/2001/04/xmlenc#">
  <enc:EncryptedData>
    <enc:EncryptionMethod Algorithm="http://www.idpf.org/2008/embedding"/>
    <enc:CipherData><enc:CipherReference URI="OEBPS/fonts/Main.ttf"/></enc:CipherData>
  </enc:EncryptedData>
</encryption>"""


def make_epub_zip(path, extra_files: dict[str, str]):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", "<container/>")
        for name, content in extra_files.items():
            archive.writestr(name, content)


def test_encrypted_content_raises_drm_error(tmp_path):
    path = tmp_path / "locked.epub"
    make_epub_zip(path, {"META-INF/encryption.xml": ADOBE_ENCRYPTION})
    with pytest.raises(DRMError):
        check_drm(path)


def test_rights_file_raises_drm_error(tmp_path):
    path = tmp_path / "locked.epub"
    make_epub_zip(path, {"META-INF/rights.xml": "<rights/>"})
    with pytest.raises(DRMError):
        check_drm(path)


def test_font_obfuscation_alone_is_not_drm(tmp_path):
    path = tmp_path / "fonts.epub"
    make_epub_zip(path, {"META-INF/encryption.xml": FONT_ONLY_ENCRYPTION})
    check_drm(path)  # must not raise


def test_plain_epub_passes(tmp_path):
    path = tmp_path / "plain.epub"
    make_epub_zip(path, {})
    check_drm(path)  # must not raise


def test_not_a_zip_is_unsupported(tmp_path):
    path = tmp_path / "broken.epub"
    path.write_bytes(b"this is not a zip archive")
    with pytest.raises(UnsupportedFileError):
        check_drm(path)
