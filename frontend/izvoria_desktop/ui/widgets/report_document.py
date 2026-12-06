# Canvas: desktop_report_document_v1
# Path: frontend/izvoria_desktop/ui/widgets/report_document.py

"""
The rendered report, with citations you can actually click.

Worth being precise about what is new here: the chat view's `[Doc N]` chips only look clickable --
`MessageBubble._body()` renders them as a coloured `<span>`, and you verify a chat claim by clicking
the evidence *card* underneath. A report is pages long and has no cards, so the citation itself has
to be the control.

`QTextBrowser` is the app's first rich-text widget. It is the right one because `anchorClicked` plus
`setOpenLinks(False)` pairs directly with the `izvoria://doc/N` scheme the engine's markdown renderer
already emits in link mode -- that mode exists for exactly this.
"""

import logging
import re
from typing import Optional

from PySide6.QtCore import QByteArray, QRectF, QSize, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPalette, QTextDocument
from PySide6.QtWidgets import QTextBrowser, QWidget

from izvoria_desktop.domain.entities import Evidence, ReportDocument

logger = logging.getLogger(__name__)

_DOC_URL = re.compile(r"^izvoria://doc/(\d+)$")
_MATH_URL = re.compile(r"^izvoria-math://(\d+)$")


def typeset_image(svg: bytes, color: QColor, scale: float = 1.0) -> Optional[QImage]:
    """
    A formula's SVG (drawn in black) painted into an image in `color`, so one rendering serves the light and the
    dark theme. Rendered at twice the size and shown at half for a crisp HiDPI result.
    """
    from PySide6.QtSvg import QSvgRenderer
    renderer = QSvgRenderer(QByteArray(svg))
    if not renderer.isValid():
        return None
    size = renderer.defaultSize()
    ratio = 2.0
    width, height = max(1, int(size.width() * scale * ratio)), max(1, int(size.height() * scale * ratio))
    image = QImage(QSize(width, height), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    renderer.render(painter, QRectF(0, 0, width, height))
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    painter.fillRect(image.rect(), color)
    painter.end()
    image.setDevicePixelRatio(ratio)
    return image


class ReportDocumentView(QTextBrowser):
    """Renders a report's Markdown and turns a citation click into an Evidence signal."""

    citationClicked = Signal(object)   # Evidence
    citationMissing = Signal(int)      # doc number whose evidence is gone

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._report: Optional[ReportDocument] = None

        # Never let Qt hand a URL to a system browser: izvoria:// means nothing outside this app, and a
        # report's links are internal navigation, not the web.
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.anchorClicked.connect(self._on_anchor)

        # Styled by the app stylesheet; citation links take the application palette's link colour
        self.setObjectName("ReportDocument")

    # ---------- public API ----------

    def apply_theme(self) -> None:
        """Markdown bakes the link colour into the document when it is parsed, so a shown report is re-parsed."""
        if self._report is None:
            return
        position = self.verticalScrollBar().value()
        self._render()
        self.verticalScrollBar().setValue(position)

    def show_report(self, report: ReportDocument) -> None:
        self._report = report
        self._render()
        self.verticalScrollBar().setValue(0)

    def _render(self) -> None:
        """
        The report with its formulas typeset (gateway: `display_markdown` + `formulas`), or its plain Markdown when
        it has none. Images are registered as document resources, tinted to the theme's text colour.
        """
        report = self._report
        if report is None:
            return
        if not (report.display_markdown and report.formulas):
            self.setMarkdown(report.markdown)
            return
        document = self.document()
        color = self.palette().color(QPalette.ColorRole.Text)
        for formula in report.formulas:
            image = typeset_image(formula.svg, color)
            if image is not None:
                document.addResource(QTextDocument.ResourceType.ImageResource,
                                     QUrl(f"izvoria-math://{formula.index}"), image)
        self.setMarkdown(report.display_markdown)

    def clear_report(self) -> None:
        self._report = None
        self.setMarkdown("")

    # ---------- events ----------

    def loadResource(self, kind: int, url: QUrl):
        """A formula re-typeset if Qt asks for one that was not registered (e.g. after a document reset)."""
        match = _MATH_URL.match(url.toString())
        if match is not None and self._report is not None:
            index = int(match.group(1))
            formula = next((f for f in self._report.formulas if f.index == index), None)
            if formula is not None:
                image = typeset_image(formula.svg, self.palette().color(QPalette.ColorRole.Text))
                if image is not None:
                    return image
        return super().loadResource(kind, url)

    def _on_anchor(self, url: QUrl) -> None:
        """
        Resolves `izvoria://doc/N` against the report's evidence bank.

        A number with no evidence is reported rather than ignored: it means the excerpt behind a
        citation is gone (a re-ingest deleted its chunk), and a citation that cannot be checked has to
        say so -- the same rule `system_open` follows for a missing media file.
        """
        match = _DOC_URL.match(url.toString())
        if match is None or self._report is None:
            return

        doc_number = int(match.group(1))
        evidence: Optional[Evidence] = self._report.evidence_for(doc_number)
        if evidence is None:
            logger.info(f"Citation [Doc {doc_number}] has no evidence in this report's bank.")
            self.citationMissing.emit(doc_number)
            return

        self.citationClicked.emit(evidence)
