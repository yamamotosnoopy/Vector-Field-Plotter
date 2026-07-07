from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QFrame,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

# ── styles ────────────────────────────────────────────────────────────────────

_SLIDER = """
QSlider::groove:horizontal { height:3px; background:#2a2a2a; border-radius:1px; }
QSlider::sub-page:horizontal { background:#3a5a8a; border-radius:1px; }
QSlider::handle:horizontal {
    background:#5b8dd9; width:10px; height:10px; margin:-4px 0; border-radius:5px;
}
"""

_TOGGLE = """
QPushButton {
    background:#1e1e1e; color:#555; border:1px solid #2a2a2a;
    border-radius:3px; padding:3px 12px; font-size:10px; letter-spacing:1px;
}
QPushButton:hover   { color:#888; background:#252525; }
QPushButton:checked { background:#2a2040; color:#c0a8f0; border-color:#5a4a8a; }
QPushButton:checked:hover { background:#352850; }
"""

_ADD = """
QPushButton {
    background:transparent; color:#3a6aaa; border:1px dashed #2a4a7a;
    border-radius:3px; padding:5px; font-size:11px;
}
QPushButton:hover { background:#182030; }
"""

_RM = """
QPushButton {
    background:transparent; color:#3a3a3a; border:none;
    font-size:14px; padding:0 4px;
}
QPushButton:hover { color:#c04040; }
"""

_SPIN_SM = """
QDoubleSpinBox {
    background:#1e1e1e; color:#666; border:1px solid #2a2a2a;
    border-radius:2px; padding:1px 3px; font-size:10px;
    min-width:44px; max-width:52px;
}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    background:#252525; width:10px; border:none;
}
"""

_HDR = "color: #3a3a3a; font-size: 10px; letter-spacing: 2px;"
_LBL = "color: #606060; font-size: 12px;"
_VAL = "color: #7090c0; font-size: 11px; font-family: monospace;"


# ── helpers ───────────────────────────────────────────────────────────────────

def _sep() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setStyleSheet("color: #232323;")
    return f


def _small_spinbox(value: float, lo: float = -1e4, hi: float = 1e4) -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setDecimals(2)
    sb.setSingleStep(0.5)
    sb.setValue(value)
    sb.setFrame(False)
    sb.setStyleSheet(_SPIN_SM)
    return sb


# ── parameter row ─────────────────────────────────────────────────────────────

class _ParamRow(QWidget):
    def __init__(
        self,
        name: str,
        lo: float,
        hi: float,
        default: float,
        on_change: Callable[[str, float], None],
        on_remove: Callable[[str], None],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._name = name
        self._on_change = on_change
        self._on_remove = on_remove

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 6, 0, 2)
        outer.setSpacing(3)

        # Row 1: name  value  ×
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        name_lbl = QLabel(name)
        name_lbl.setStyleSheet(_LBL)
        self._val_lbl = QLabel()
        self._val_lbl.setStyleSheet(_VAL)
        rm = QPushButton("×")
        rm.setStyleSheet(_RM)
        rm.setFixedSize(20, 20)
        rm.setCursor(Qt.CursorShape.PointingHandCursor)
        rm.clicked.connect(lambda: on_remove(name))
        top.addWidget(name_lbl)
        top.addStretch()
        top.addWidget(self._val_lbl)
        top.addWidget(rm)
        outer.addLayout(top)

        # Row 2: min  slider  max
        mid = QHBoxLayout()
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(4)
        self._lo_sb = _small_spinbox(lo)
        self._hi_sb = _small_spinbox(hi)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 1000)
        self._slider.setStyleSheet(_SLIDER)
        mid.addWidget(self._lo_sb)
        mid.addWidget(self._slider, 1)
        mid.addWidget(self._hi_sb)
        outer.addLayout(mid)

        # Wire range changes → re-clamp slider position
        self._lo_sb.valueChanged.connect(self._range_changed)
        self._hi_sb.valueChanged.connect(self._range_changed)
        self._slider.valueChanged.connect(self._slider_moved)

        # Set initial position
        self._lo = lo
        self._hi = hi
        self._slider.setValue(self._to_slider(default))

    # ── internals ────────────────────────────────────────────────────────

    def _span(self) -> float:
        return max(self._hi_sb.value() - self._lo_sb.value(), 1e-9)

    def _to_slider(self, v: float) -> int:
        lo = self._lo_sb.value()
        return int(max(0, min(1000, (v - lo) / self._span() * 1000)))

    def _to_value(self, s: int) -> float:
        return self._lo_sb.value() + s / 1000 * self._span()

    def _range_changed(self) -> None:
        v = self._to_value(self._slider.value())
        self._val_lbl.setText(f"{v:.4g}")
        self._on_change(self._name, v)

    def _slider_moved(self, s: int) -> None:
        v = self._to_value(s)
        self._val_lbl.setText(f"{v:.4g}")
        self._on_change(self._name, v)

    @property
    def value(self) -> float:
        return self._to_value(self._slider.value())


# ── add-parameter dialog ──────────────────────────────────────────────────────

class _AddParamDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add Parameter")
        self.setStyleSheet("background:#1a1a1a; color:#909090;")
        self.setFixedWidth(280)

        form = QFormLayout(self)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        self._name = QLineEdit("a")
        self._name.setStyleSheet(
            "background:#222; color:#ccc; border:1px solid #333; "
            "border-radius:3px; padding:3px 8px; font-family:monospace;"
        )
        self._lo      = _small_spinbox(-10.0)
        self._hi      = _small_spinbox(10.0)
        self._default = _small_spinbox(1.0)

        form.addRow("Name",    self._name)
        form.addRow("Min",     self._lo)
        form.addRow("Max",     self._hi)
        form.addRow("Default", self._default)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def result_values(self) -> tuple[str, float, float, float]:
        return (
            self._name.text().strip(),
            self._lo.value(),
            self._hi.value(),
            self._default.value(),
        )


# ── analysis panel ────────────────────────────────────────────────────────────

class AnalysisPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedWidth(240)
        self.setStyleSheet("background:#111111;")

        self._on_nullclines_toggled: Optional[Callable[[bool], None]] = None
        self._on_eq_toggled: Optional[Callable[[bool], None]] = None
        self._on_params_changed: Optional[Callable[[dict[str, float]], None]] = None
        self._rows: dict[str, _ParamRow] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 14, 12, 14)
        root.setSpacing(0)

        # ── nullclines section ────────────────────────────────────────────
        root.addWidget(self._section_header("NULLCLINES"))
        root.addSpacing(6)

        null_row = QHBoxLayout()
        null_lbl = QLabel("Show nullclines")
        null_lbl.setStyleSheet(_LBL)
        self._null_btn = QPushButton("OFF")
        self._null_btn.setStyleSheet(_TOGGLE)
        self._null_btn.setCheckable(True)
        self._null_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._null_btn.setFixedWidth(44)
        self._null_btn.toggled.connect(self._null_toggled)
        null_row.addWidget(null_lbl)
        null_row.addStretch()
        null_row.addWidget(self._null_btn)
        root.addLayout(null_row)

        root.addSpacing(14)
        root.addWidget(_sep())
        root.addSpacing(14)

        # ── equilibria section ────────────────────────────────────────────
        root.addWidget(self._section_header("EQUILIBRIA"))
        root.addSpacing(6)

        eq_row = QHBoxLayout()
        eq_lbl = QLabel("Detect equilibria")
        eq_lbl.setStyleSheet(_LBL)
        self._eq_btn = QPushButton("OFF")
        self._eq_btn.setStyleSheet(_TOGGLE)
        self._eq_btn.setCheckable(True)
        self._eq_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._eq_btn.setFixedWidth(44)
        self._eq_btn.toggled.connect(self._eq_toggled)
        eq_row.addWidget(eq_lbl)
        eq_row.addStretch()
        eq_row.addWidget(self._eq_btn)
        root.addLayout(eq_row)

        # Mini legend — shown when equilibria are ON
        self._eq_legend = QWidget()
        self._eq_legend.setVisible(False)
        leg = QVBoxLayout(self._eq_legend)
        leg.setContentsMargins(0, 6, 0, 0)
        leg.setSpacing(2)
        for color, text in [
            ("#5ad98a", "●  stable node"),
            ("#5ad98a", "◉  stable spiral"),
            ("#e06868", "●  unstable node"),
            ("#e06868", "◉  unstable spiral"),
            ("#d4a84b", "×  saddle"),
            ("#a080d8", "◆  center"),
        ]:
            lbl = QLabel(text)
            lbl.setStyleSheet(
                f"color:{color}; font-size:10px; font-family:monospace;"
            )
            leg.addWidget(lbl)
        root.addWidget(self._eq_legend)

        root.addSpacing(14)
        root.addWidget(_sep())
        root.addSpacing(14)

        # ── parameters section ────────────────────────────────────────────
        root.addWidget(self._section_header("PARAMETERS"))
        root.addSpacing(8)

        add_btn = QPushButton("+ ADD PARAMETER")
        add_btn.setStyleSheet(_ADD)
        add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        add_btn.clicked.connect(self._show_add_dialog)
        root.addWidget(add_btn)
        root.addSpacing(4)

        # Scrollable container for parameter rows
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("background:transparent;")
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._params_widget = QWidget()
        self._params_widget.setStyleSheet("background:transparent;")
        self._params_layout = QVBoxLayout(self._params_widget)
        self._params_layout.setContentsMargins(0, 0, 0, 0)
        self._params_layout.setSpacing(0)
        self._params_layout.addStretch()
        scroll.setWidget(self._params_widget)
        root.addWidget(scroll, 1)

    # ── public API ────────────────────────────────────────────────────────

    def set_on_nullclines_toggled(self, cb: Callable[[bool], None]) -> None:
        self._on_nullclines_toggled = cb

    def set_on_eq_toggled(self, cb: Callable[[bool], None]) -> None:
        self._on_eq_toggled = cb

    def set_on_params_changed(self, cb: Callable[[dict[str, float]], None]) -> None:
        self._on_params_changed = cb

    def get_params(self) -> dict[str, float]:
        return {name: row.value for name, row in self._rows.items()}

    # ── internals ─────────────────────────────────────────────────────────

    def _null_toggled(self, checked: bool) -> None:
        self._null_btn.setText("ON" if checked else "OFF")
        if self._on_nullclines_toggled:
            self._on_nullclines_toggled(checked)

    def _eq_toggled(self, checked: bool) -> None:
        self._eq_btn.setText("ON" if checked else "OFF")
        self._eq_legend.setVisible(checked)
        if self._on_eq_toggled:
            self._on_eq_toggled(checked)

    def _show_add_dialog(self) -> None:
        dlg = _AddParamDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, lo, hi, default = dlg.result_values()
        if not name or name in self._rows:
            return
        row = _ParamRow(name, lo, hi, default, self._param_moved, self._remove_param)
        self._rows[name] = row
        # Insert before the stretch at the end
        self._params_layout.insertWidget(self._params_layout.count() - 1, row)
        self._params_layout.insertWidget(
            self._params_layout.count() - 1, _sep()
        )
        self._emit_params()

    def _remove_param(self, name: str) -> None:
        if name not in self._rows:
            return
        row = self._rows.pop(name)
        # Remove the row and the separator that follows it
        idx = self._params_layout.indexOf(row)
        if idx >= 0:
            self._params_layout.takeAt(idx).widget().deleteLater()
            if idx < self._params_layout.count():
                item = self._params_layout.takeAt(idx)
                if item and item.widget():
                    item.widget().deleteLater()
        self._emit_params()

    def _param_moved(self, name: str, value: float) -> None:
        self._emit_params()

    def _emit_params(self) -> None:
        if self._on_params_changed:
            self._on_params_changed(self.get_params())

    @staticmethod
    def _section_header(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(_HDR)
        return lbl
