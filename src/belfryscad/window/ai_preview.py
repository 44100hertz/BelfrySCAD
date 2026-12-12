"""AI preview tab state and bottom review bar (Keep / Discard / revision stepper).

An AI preview tab is a normal FileTab tagged with an `AIPreviewState` and a
bottom `AIPreviewBar`. Its editor diffs inline against the linked vanilla tab
(using `CodeEditor.set_diff_baseline(..., tint_lines=True)`), while the vanilla
tab itself remains untouched.

Each in-place AI push appends an `AIRevision` so the user can step backward
(revert) or forward (un-revert) through the AI's iterations before deciding to
Keep or Discard.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from belfryscad.window.ui_colors import find_bar_bg, on_appearance_change


@dataclass
class AIRevision:
    """One snapshot pushed by an AI tool to a preview tab."""
    text: str
    summary: str = ""


@dataclass
class AIPreviewState:
    """Revision history and target linkage for an AI preview tab."""
    target_tab_id: int | None = None
    target_path: str | None = None
    target_name: str = ""
    revisions: list[AIRevision] = field(default_factory=list)
    index: int = -1

    def push(self, text: str, summary: str = "") -> int:
        """Append a new revision and make it current.

        If the user had stepped back to an earlier revision, any superseded
        later revisions are dropped before appending (standard undo/redo
        semantics). Returns the new 0-based revision index.
        """
        if self.revisions and 0 <= self.index < len(self.revisions) - 1:
            self.revisions = self.revisions[: self.index + 1]
        self.revisions.append(AIRevision(text=text, summary=summary.strip()))
        self.index = len(self.revisions) - 1
        return self.index

    def current(self) -> AIRevision | None:
        if 0 <= self.index < len(self.revisions):
            return self.revisions[self.index]
        return None

    def can_prev(self) -> bool:
        return self.index > 0

    def can_next(self) -> bool:
        return 0 <= self.index < len(self.revisions) - 1

    def step_prev(self) -> AIRevision | None:
        if not self.can_prev():
            return None
        self.index -= 1
        return self.revisions[self.index]

    def step_next(self) -> AIRevision | None:
        if not self.can_next():
            return None
        self.index += 1
        return self.revisions[self.index]


class AIPreviewBar(QWidget):
    """Bottom review bar attached to an AI preview FileTab."""

    keep_requested = Signal()
    discard_requested = Signal()
    prev_revision_requested = Signal()
    next_revision_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAutoFillBackground(True)

        row = QHBoxLayout(self)
        row.setContentsMargins(8, 4, 8, 4)
        row.setSpacing(6)

        self._label = QLabel("AI Preview")
        row.addWidget(self._label, 1)

        self._btn_prev = QPushButton("◀")
        self._btn_prev.setFixedSize(24, 24)
        self._btn_prev.setToolTip("Revert to previous AI revision")
        self._btn_prev.clicked.connect(self.prev_revision_requested)

        self._rev_label = QLabel("")
        self._rev_label.setToolTip("Current AI revision")

        self._btn_next = QPushButton("▶")
        self._btn_next.setFixedSize(24, 24)
        self._btn_next.setToolTip("Un-revert to next AI revision")
        self._btn_next.clicked.connect(self.next_revision_requested)

        self._btn_keep = QPushButton("Keep")
        self._btn_keep.setToolTip("Merge this AI preview into the original tab (undoable)")
        self._btn_keep.clicked.connect(self.keep_requested)

        self._btn_discard = QPushButton("Discard")
        self._btn_discard.setToolTip("Discard this AI preview tab without changing the original")
        self._btn_discard.clicked.connect(self.discard_requested)

        for w in (self._btn_prev, self._rev_label, self._btn_next,
                  self._btn_keep, self._btn_discard):
            row.addWidget(w)

        self._apply_theme()
        on_appearance_change(self, self._apply_theme)

    def _apply_theme(self):
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor(find_bar_bg()))
        self.setPalette(pal)

    def sync(self, state: AIPreviewState, *, has_code_changes: bool = True):
        """Refresh label, revision stepper, and Keep/Discard buttons."""
        target = state.target_name or "new script"
        cur = state.current()
        summary = cur.summary if cur else ""
        if not has_code_changes and (state.target_tab_id is not None or state.target_path):
            title = f"AI Preview — {target} (viewing updated dependencies)"
        elif state.target_tab_id is not None or state.target_path:
            title = f"AI Preview — {target}"
        else:
            title = f"AI Preview — {target} (new)"
        if summary:
            short = summary if len(summary) <= 72 else summary[:69] + "…"
            title = f"{title}  •  {short}"
        self._label.setText(title)
        self._label.setToolTip(summary or title)

        n = len(state.revisions)
        multi = n > 1
        self._btn_prev.setVisible(multi)
        self._rev_label.setVisible(multi)
        self._btn_next.setVisible(multi)
        if multi:
            self._rev_label.setText(f"Rev {state.index + 1}/{n}")
            self._btn_prev.setEnabled(state.can_prev())
            self._btn_next.setEnabled(state.can_next())

        if not has_code_changes and (state.target_tab_id is not None or state.target_path):
            self._btn_keep.setVisible(False)
            self._btn_discard.setText("Close")
            self._btn_discard.setToolTip("Close this preview tab")
        else:
            self._btn_keep.setVisible(True)
            self._btn_keep.setText("Keep")
            self._btn_discard.setText("Discard")
            self._btn_discard.setToolTip("Discard this AI preview tab without changing the original")
