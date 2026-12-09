"""Shared print-size styling for figures embedded at full text width."""

from matplotlib.figure import Figure
from matplotlib.text import Text


DOCUMENT_TEXT_WIDTH_INCHES = 16 / 2.54
MIN_SOURCE_FONT_SIZE_PT = 8.0
PRINT_FONT_SCALE = 0.75


def scale_text_for_full_width(figure: Figure) -> None:
    scale = (
        figure.get_figwidth()
        / DOCUMENT_TEXT_WIDTH_INCHES
        * PRINT_FONT_SCALE
    )
    for text in figure.findobj(match=Text):
        text.set_fontsize(max(text.get_fontsize(), MIN_SOURCE_FONT_SIZE_PT) * scale)
