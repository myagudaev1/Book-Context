"""EPUB reader: DRM check, spine order, HTML to paragraphs, TOC positions."""

import posixpath
import re
import warnings
import zipfile
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

import ebooklib
from bs4 import BeautifulSoup, CData, NavigableString, Tag
from ebooklib import epub

from backend.ingest import DRMError, UnsupportedFileError
from backend.ingest.cleanup import clean_title, strip_gutenberg
from backend.schemas import RawBook, RawParagraph, TocEntry

SCENE_BREAK = "* * *"  # what an <hr> becomes

DRM_MESSAGE = "This EPUB is DRM-protected and cannot be read. Please upload a DRM-free EPUB or a TXT file."
BROKEN_MESSAGE = "This file could not be read as an EPUB. It may be damaged or DRM-protected."

# Embedded fonts are routinely "encrypted" (obfuscated) in DRM-free books, so an
# encryption.xml alone proves nothing. DRM means encrypted content, or a rights file.
_DRM_FILES = {"META-INF/rights.xml", "META-INF/sinf.xml"}
_FONT_EXTENSIONS = (".ttf", ".otf", ".ttc", ".woff", ".woff2", ".eot", ".dfont")
_FONT_OBFUSCATION = {"http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"}

_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCKS = _HEADINGS | {
    "p", "div", "li", "blockquote", "pre", "td", "th", "tr", "table", "ul", "ol", "dl", "dt", "dd",
    "section", "article", "aside", "header", "footer", "figure", "figcaption", "center", "address",
    "main", "nav", "body",
}  # fmt: skip
_SKIPPED = {"script", "style", "head", "title", "svg", "math", "img", "audio", "video", "iframe", "object", "rt", "rp"}
_NOTE_REF = re.compile(r"^[\s\d*\[\]()†‡]+$")  # footnote markers inside <sup>


def check_drm(path: Path) -> None:
    """Raise DRMError for a protected EPUB, UnsupportedFileError if it is not a zip at all."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            encryption = archive.read("META-INF/encryption.xml") if "META-INF/encryption.xml" in names else None
    except (zipfile.BadZipFile, OSError) as err:
        raise UnsupportedFileError(BROKEN_MESSAGE) from err
    if names & _DRM_FILES or (encryption is not None and _encrypts_content(encryption)):
        raise DRMError(DRM_MESSAGE)


def _encrypts_content(encryption_xml: bytes) -> bool:
    """True if encryption.xml lists anything besides obfuscated fonts."""
    try:
        root = ElementTree.fromstring(encryption_xml)
    except ElementTree.ParseError:
        return True  # unreadable encryption data: treat as protected
    for item in root.iter():
        if not item.tag.endswith("}EncryptedData") and item.tag != "EncryptedData":
            continue
        algorithm, uri = "", ""
        for child in item.iter():
            if child.tag.endswith("EncryptionMethod"):
                algorithm = child.get("Algorithm", "")
            elif child.tag.endswith("CipherReference"):
                uri = unquote(child.get("URI", ""))
        if algorithm not in _FONT_OBFUSCATION and not uri.lower().endswith(_FONT_EXTENSIONS):
            return True
    return False


def read_epub(path: Path) -> RawBook:
    check_drm(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ebooklib and bs4 warn about harmless things
        try:
            book = epub.read_epub(str(path), options={"ignore_ncx": False})
        except Exception as err:  # ebooklib raises many types on a broken container
            raise UnsupportedFileError(BROKEN_MESSAGE) from err
        paragraphs, doc_starts, anchors = _read_spine(book)

    return strip_gutenberg(
        RawBook(
            title=clean_title(_metadata(book, "title") or path.stem),
            author=_metadata(book, "creator"),
            language_hint=(_metadata(book, "language") or "").lower().split("-")[0] or None,
            source_format="epub",
            paragraphs=paragraphs,
            toc=_toc_entries(book.toc, doc_starts, anchors),
            doc_starts=sorted(set(doc_starts.values())),
        )
    )


def _metadata(book: epub.EpubBook, name: str) -> str | None:
    values = book.get_metadata("DC", name)
    text = " ".join(str(values[0][0]).split()) if values and values[0][0] else ""
    return text or None


def _read_spine(book: epub.EpubBook) -> tuple[list[RawParagraph], dict[str, int], dict[tuple[str, str], int]]:
    """Paragraphs of all spine documents in reading order, plus where each document and anchor starts."""
    paragraphs: list[RawParagraph] = []
    doc_starts: dict[str, int] = {}
    anchors: dict[tuple[str, str], int] = {}
    for entry in book.spine:
        idref, linear = (entry[0], entry[1]) if isinstance(entry, (tuple, list)) else (entry, "yes")
        item = book.get_item_with_id(idref)
        if item is None or linear == "no" or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        name = _norm_path(item.file_name)
        doc_starts[name] = len(paragraphs)
        soup = BeautifulSoup(item.content, "lxml")
        _Collector(name, paragraphs, anchors).run(soup.body or soup)
    return paragraphs, doc_starts, anchors


class _Collector:
    """Walks one HTML document and appends its paragraphs, keeping block boundaries."""

    def __init__(self, doc: str, paragraphs: list[RawParagraph], anchors: dict[tuple[str, str], int]) -> None:
        self.doc = doc
        self.paragraphs = paragraphs
        self.anchors = anchors
        self.buffer: list[str] = []

    def run(self, root: Tag) -> None:
        self._walk(root, heading=False)
        self._flush(heading=False)

    def _walk(self, node: Tag, heading: bool) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                if type(child) in (NavigableString, CData):  # not comments, doctypes, etc.
                    self.buffer.append(re.sub(r"\s+", " ", str(child)))
                continue
            if not isinstance(child, Tag) or child.name in _SKIPPED:
                continue
            if child.name == "sup" and _NOTE_REF.match(child.get_text()):
                continue
            is_block = child.name in _BLOCKS or child.name == "hr"
            if is_block:
                self._flush(heading)
            for key in (child.get("id"), child.get("name") if child.name == "a" else None):
                if key:
                    self.anchors.setdefault((self.doc, str(key)), len(self.paragraphs))
            if child.name == "br":
                self.buffer.append("\n")
            elif child.name == "hr":
                self.paragraphs.append(RawParagraph(text=SCENE_BREAK))
            elif is_block:
                inner = heading or child.name in _HEADINGS
                self._walk(child, inner)
                self._flush(inner)
            else:
                self._walk(child, heading)

    def _flush(self, heading: bool) -> None:
        text = "".join(self.buffer)
        self.buffer.clear()
        for part in re.split(r"\n\s*\n", text):  # <br><br> separates paragraphs
            clean = " ".join(part.split())
            if clean:
                self.paragraphs.append(RawParagraph(text=clean, heading=heading))


def _toc_entries(
    toc: object, doc_starts: dict[str, int], anchors: dict[tuple[str, str], int]
) -> list[TocEntry]:
    by_basename: dict[str, list[str]] = {}
    for name in doc_starts:
        by_basename.setdefault(posixpath.basename(name), []).append(name)

    entries: list[TocEntry] = []
    for title, href in _flatten(toc):
        title = " ".join((title or "").split())
        path, _, fragment = (href or "").partition("#")
        doc = _norm_path(path)
        if doc not in doc_starts:  # the TOC file may live in another folder than the OPF
            same_name = by_basename.get(posixpath.basename(doc), [])
            doc = same_name[0] if len(same_name) == 1 else ""
        if not title or not doc:
            continue
        index = anchors.get((doc, unquote(fragment)), doc_starts[doc]) if fragment else doc_starts[doc]
        entries.append(TocEntry(title=title, para_index=index))
    return entries


def _flatten(toc: object):
    """ebooklib TOC: a list of Link objects and (Section, [children]) tuples."""
    for entry in toc if isinstance(toc, (list, tuple)) else []:
        if isinstance(entry, (list, tuple)):
            if entry:
                yield getattr(entry[0], "title", None), getattr(entry[0], "href", None)
            if len(entry) > 1:
                yield from _flatten(entry[1])
        else:
            yield getattr(entry, "title", None), getattr(entry, "href", None)


def _norm_path(path: str) -> str:
    return posixpath.normpath(unquote(path)) if path else ""
