"""This is the ViewModel in the MVVM pattern.

All user interaction with the ui is handled in here and communicated to the modle (cam.py)
"""

import contextlib
import faulthandler
import os

import sys
from pathlib import Path
from typing import Callable
from PyQt6 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg
import numpy as np
import datetime
import time
import uuid

os.environ["OPENCV_LOG_LEVEL"] = "OFF"

import cv2
import cam
import camera_profiles
import importexport
import logging
from MainWindow import Ui_MainWindow
from settings import Ui_SettingsWindow
from VideoThread import VideoThread, WorkerStuck, has_stuck_workers
import argparse
from genicam.genapi import (
    IInteger,
    IEnumeration,
    IBoolean,
    IFloat,
    IString,
    AccessException,
    ICommand,
)

# GenICam commands the app drives itself. Executed from the settings panel
# they change the acquisition state behind harvesters' back (after a manual
# AcquisitionStart, ImageAcquirer.is_acquiring() stays False, so a disconnect
# skips AcquisitionStop and closes the device while it streams), or reset the
# device under handles that are still open.
_APP_MANAGED_COMMANDS = frozenset(
    {"AcquisitionStart", "AcquisitionStop", "AcquisitionAbort", "DeviceReset"}
)

# CoaXPress link-configuration nodes. Writing either makes the frame grabber
# retrain the physical link (speed / connection count). On the FireBird rig
# that caused a fatal PCIe fault on the grabber's root port - a whole-machine
# hard lockup that needs a watchdog reboot: harvesters_pg.log on 2026-09-21
# ends at 15:13:48 with "Setting ConnectionConfig to CONNECTION4SPEED12500",
# three seconds after the settings panel was opened. The panel never reads
# them, so it cannot write them either.
_UNSAFE_NODES = frozenset({"ConnectionConfig", "CxpLinkConfiguration"})


def recording_nbytes(n_frames: int, shape: tuple[int, int], dtype) -> int:
    """RAM of a recording of n_frames frames of this (height, width) and dtype."""
    return n_frames * shape[0] * shape[1] * np.dtype(dtype).itemsize


def format_seconds_left(frames_left: int, fps: float) -> str:
    """Progress bar text during a recording: the time the remaining frames take."""
    return f"{max(frames_left, 0) / fps:.1f} s left" if fps > 0 else "? s left"

# After an AOI change has finished, further AOI changes are ignored for this
# long. Each one closes and re-opens the camera on the frame grabber; several
# within seconds preceded the fatal PCIe machine checks on the CoaXPress rig.
AOI_COOLDOWN_S = 1.0

# A live view restarted for an AOI change warns once if no frame of the new
# size has arrived after this long.
AOI_FIRST_FRAME_S = 2.0


class _InputBlocker(QtCore.QObject):
    """Event filter that discards mouse and key input aimed at one window.

    Dialogs are separate windows and keep working, so an error box shown
    while the filter is installed can still be answered.
    """

    _INPUT_EVENTS = frozenset(
        {
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.QEvent.Type.MouseButtonDblClick,
            QtCore.QEvent.Type.KeyPress,
            QtCore.QEvent.Type.KeyRelease,
            QtCore.QEvent.Type.Wheel,
        }
    )

    def __init__(self, window: QtWidgets.QWidget) -> None:
        super().__init__(window)
        self._window = window

    def eventFilter(self, obj, event) -> bool:
        return (
            event.type() in self._INPUT_EVENTS
            and isinstance(obj, QtWidgets.QWidget)
            and obj.window() is self._window
        )


class RoiDragOverlay(pg.GraphicsObject):
    """Transparent item over the live view that turns a left drag into a box.

    Added to the image's ViewBox above the ImageItem and only visible in ROI
    mode. It takes every left drag, so the ViewBox never sees one to pan
    with. The finished box is reported in ImageItem coordinates, i.e. in
    pixels of the displayed array (pyqtgraph's default column-major order:
    x along axis 0, y along axis 1).

    Attributes:
        describe (Callable | None): Turns the box (x0, y0, x1, y1) into the
            label shown next to it while dragging; None shows its size.
    """

    sigBoxFinished = QtCore.pyqtSignal(float, float, float, float)

    def __init__(self, image_item: pg.ImageItem) -> None:
        super().__init__()
        self._image_item = image_item
        self._dragging: bool = False
        self.describe: Callable[[tuple[float, float, float, float]], str] | None = None
        self.setZValue(1e6)  # above the image
        pen = QtGui.QPen(QtGui.QColor("yellow"))
        pen.setCosmetic(True)  # 2 screen pixels at any zoom
        pen.setWidth(2)
        pen.setStyle(QtCore.Qt.PenStyle.DashLine)
        self._rect = QtWidgets.QGraphicsRectItem(self)
        self._rect.setPen(pen)
        self._label = pg.TextItem(color="yellow", anchor=(0, 1), fill=pg.mkBrush(0, 0, 0, 160))
        self._label.setParentItem(self)
        self.cancel()

    def boundingRect(self) -> QtCore.QRectF:
        # Catch drags anywhere in the view, not only over the image: one that
        # started next to it would otherwise reach the ViewBox.
        return QtCore.QRectF(-1e7, -1e7, 2e7, 2e7)

    def paint(self, painter, *args) -> None:
        pass  # invisible itself; the box and its label are child items

    def cancel(self) -> None:
        """Drop the box being drawn, if any; the rest of the drag is ignored."""
        self._dragging = False
        self._rect.setVisible(False)
        self._label.setVisible(False)

    def hoverEvent(self, ev) -> None:
        if not ev.isExit():
            ev.acceptDrags(QtCore.Qt.MouseButton.LeftButton)

    def mouseDragEvent(self, ev) -> None:
        if ev.button() != QtCore.Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        if ev.isStart():
            self._dragging = True
        if not self._dragging:
            return  # cancelled (Esc) in the middle of this drag
        start = self._image_item.mapFromScene(ev.buttonDownScenePos())
        end = self._image_item.mapFromScene(ev.scenePos())
        box = (start.x(), start.y(), end.x(), end.y())
        if ev.isFinish():
            self.cancel()
            self.sigBoxFinished.emit(*box)
            return
        rect = QtCore.QRectF(
            self.mapFromScene(ev.buttonDownScenePos()), self.mapFromScene(ev.scenePos())
        ).normalized()
        self._rect.setRect(rect)
        self._rect.setVisible(True)
        if self.describe is not None:
            text = self.describe(box)
        else:
            text = f"{abs(box[2] - box[0]):.0f} × {abs(box[3] - box[1]):.0f} px"
        self._label.setText(text)
        self._label.setPos(rect.topLeft())
        self._label.setVisible(True)


class ImageSizeDialog(QtWidgets.QDialog):
    """Settings > Image size / ROI > Image size...: Width x Height of the AOI.

    The ranges come from the camera when the dialog opens: the minimum is the
    Width/Height node's, the maximum the sensor extent (not the node's max,
    which is the room the current offset leaves).
    """

    def __init__(
        self,
        limits: cam.AoiLimits,
        size: tuple[int, int],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Image size")
        self.sb_width = QtWidgets.QSpinBox()
        self.sb_height = QtWidgets.QSpinBox()
        for sb, axis, value in (
            (self.sb_width, limits.x, size[0]),
            (self.sb_height, limits.y, size[1]),
        ):
            sb.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
            sb.setRange(axis.size_min, max(axis.sensor, value))
            sb.setValue(value)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sb_width)
        row.addWidget(QtWidgets.QLabel(text="×"))
        row.addWidget(self.sb_height)
        row.addWidget(QtWidgets.QLabel(text="px"))
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(buttons)


# Status-bar hint while ROI mode is active.
ROI_HINT = "Drag a box on the live view to set the camera ROI, Esc to cancel"


class SettingsWindow(QtWidgets.QMainWindow):
    """Settings window to change camera settings.

    The settings window is created in Qt Designer and converted using pyuic6.
    The settings window is populated with the camera settings
    so the user can change the settings.

    Attributes:
        ui (Ui_SettingsWindow): The UI object created using Qt Designer
        mainwindow (MainWindow): The main window object
        settings (dict): A dictionary containing the camera settings
    """

    def __init__(self, mainwindow) -> None:
        """Initialize the settings window.

        Args:
            mainwindow (MainWindow): The main window object
        """
        super(SettingsWindow, self).__init__()
        self.ui = Ui_SettingsWindow()
        self.ui.setupUi(self)
        self.mainwindow = mainwindow
        self.settings = {}
        self.timer = QtCore.QTimer(self)
        self._timer_connected: bool = False
        # Set on connect; the rows are built the first time the panel is shown.
        self._needs_fill: bool = False

    def request_fill(self) -> None:
        """Build the rows for the newly connected camera when the panel is shown.

        Building them on every connect enumerated the whole node map on the GUI
        thread (hundreds of nodes, type/min/max/symbolic reads) for a panel
        that usually is never opened.
        """
        self.teardown()
        self._needs_fill = True
        if self.isVisible():
            self._fill_now()

    def _fill_now(self) -> None:
        try:
            self.fill_settings()
        except Exception as e:
            logging.exception("Could not populate the camera settings")
            self.teardown()
            QtWidgets.QMessageBox.warning(
                self,
                "Settings unavailable",
                f"The camera settings could not be read:\n\n{e}",
            )

    def fill_settings(self):
        """Fill the settings window' with the camera settings."""
        # Drop whatever the previous camera left behind first. This used to be
        # purely additive: each connect appended another full set of rows, kept
        # the dead camera's widgets in self.settings, and connected
        # update_fields to the same long-lived timer again. After N
        # connect/disconnect cycles a single 500 ms tick ran N complete
        # node-map polls, and the GUI never got idle time back.
        self.teardown()
        nodemap = cam.get_harvester_nodemap(self.mainwindow.videothread.cap)
        # Live view may be running: never enumerate the node map concurrently
        # with the worker's access to the device.
        with cam.IA_LOCK:
            self._build_rows(nodemap)
        for field in self.settings:
            self.ui.formLayout.addRow(
                self.settings[field]["label"],
                self.settings[field]["widget"],
            )
        # The poll starts from showEvent, not here. Starting it on connect
        # meant the app read the whole node map over GenCP twice a second from
        # the moment a camera was connected - forever, whether or not anyone
        # had this panel open. Continuous register traffic for zero user value.
        if self.isVisible():
            self.start_polling()

    def _build_rows(self, nodemap) -> None:
        # A wheel notch over a writable combo or spin box changed the camera
        # (e.g. TriggerMode=On, after which no frame ever arrives). Pass wheel
        # events on to the scroll area instead.
        def ignore_wheel(widget):
            widget.wheelEvent = lambda event: event.ignore()

        for node in dir(nodemap):
            if node in _UNSAFE_NODES:
                logging.debug(f"Not exposing unsafe node {node} in the settings panel")
                continue
            self.settings[node] = {
                "label": QtWidgets.QLabel(text=node),
                "widget": None,
                "button": QtWidgets.QPushButton(text="Apply"),
            }
            try:
                if type(getattr(nodemap, node)) is IInteger:
                    widget = QtWidgets.QSpinBox(readOnly=True)
                    # One write when editing is done, not one per keystroke.
                    widget.setKeyboardTracking(False)
                    try:
                        widget.setMinimum(getattr(nodemap, node).min)
                        widget.setMaximum(getattr(nodemap, node).max)
                        self.settings[node]["widget"] = widget
                        widget.valueChanged.connect(
                            lambda v, node=node: self.update_node(node, v)
                        )
                    except OverflowError:
                        widget = QtWidgets.QLineEdit(readOnly=True)
                        widget.setText(str(getattr(nodemap, node).value))
                    except AttributeError:
                        logging.debug(f"AttributeError for {node}")
                    ignore_wheel(widget)
                    self.settings[node]["widget"] = widget
                elif type(getattr(nodemap, node)) is IFloat:
                    widget = QtWidgets.QDoubleSpinBox(readOnly=True)
                    # Qt's default range is 0..99.99: larger values were shown
                    # clamped, and the next edit wrote the clamped value back.
                    try:
                        float_node = getattr(nodemap, node)
                        widget.setRange(float(float_node.min), float(float_node.max))
                    except Exception:
                        widget.setRange(-1e15, 1e15)
                    widget.setDecimals(4)
                    # One write when editing is done, not one per keystroke.
                    widget.setKeyboardTracking(False)
                    ignore_wheel(widget)
                    widget.valueChanged.connect(
                        lambda v, node=node: self.update_node(node, v)
                    )
                    self.settings[node]["widget"] = widget
                elif type(getattr(nodemap, node)) is IEnumeration:
                    widget = QtWidgets.QComboBox(enabled=False)
                    ignore_wheel(widget)
                    widget.addItems(getattr(nodemap, node)._get_symbolics())
                    widget.currentTextChanged.connect(
                        lambda value, node=node: self.update_node(node, value)
                    )
                    self.settings[node]["widget"] = widget
                elif type(getattr(nodemap, node)) is IBoolean:
                    widget = QtWidgets.QCheckBox(enabled=False)
                    widget.stateChanged.connect(
                        lambda value, node=node: self.update_node(node, bool(value))
                    )
                    self.settings[node]["widget"] = widget
                elif type(getattr(nodemap, node)) is IString:
                    widget = QtWidgets.QLineEdit()
                    # Bind node and widget now: a bare lambda read the loop
                    # variables when the edit finished, i.e. the LAST node and
                    # widget of the loop, so every string edit went to the
                    # wrong node with the wrong text.
                    widget.editingFinished.connect(
                        lambda node=node, widget=widget: self.update_node(
                            node, widget.text()
                        )
                    )
                    self.settings[node]["widget"] = widget
                elif type(getattr(nodemap, node)) is ICommand:
                    if node in _APP_MANAGED_COMMANDS:
                        self.settings.pop(node)
                        continue
                    widget = QtWidgets.QPushButton(text="Execute")
                    widget.pressed.connect(lambda node=node: self.execute_command(node))
                    self.settings[node]["widget"] = widget
                else:
                    logging.debug(
                        f"Type {type(getattr(nodemap, node))} not supported for {node}"
                    )
                    self.settings.pop(node)
                    continue
            except AccessException:
                self.settings.pop(node)
                continue
            except Exception as e:
                logging.debug(f"Exception {e} for {node}")
                self.settings.pop(node)
                continue
        self._needs_fill = False

    def start_polling(self) -> None:
        """Poll the node map every 500 ms, and refresh once immediately."""
        if not self.settings:
            return  # nothing built yet: no camera connected
        if self.mainwindow.is_recording:
            # The recording loop pumps events while it owns the device; a poll
            # from inside it would read the node map between two fetches.
            return
        if not self._timer_connected:
            self.timer.timeout.connect(self.update_fields)
            self._timer_connected = True
        self.update_fields()  # show current values now, not in 500 ms
        self.timer.setInterval(500)
        self.timer.start()

    def showEvent(self, event) -> None:
        """Build the rows if needed and start polling when the panel appears."""
        super().showEvent(event)
        if self._needs_fill and self.mainwindow.videothread is not None:
            self._fill_now()  # starts polling itself
        else:
            self.start_polling()

    def hideEvent(self, event) -> None:
        """Stop polling as soon as the panel is off screen."""
        super().hideEvent(event)
        self.timer.stop()

    def teardown(self) -> None:
        """Stop polling and drop every widget built for the current camera.

        Called on disconnect and before repopulating, so no poll outlives the
        node map it reads and the panel cannot accumulate duplicate rows.
        """
        self.timer.stop()
        if self._timer_connected:
            self.timer.timeout.disconnect(self.update_fields)
            self._timer_connected = False
        while self.ui.formLayout.rowCount():
            self.ui.formLayout.removeRow(0)
        self.settings = {}
        self._needs_fill = False

    def execute_command(self, node):
        """Execute a command on the camera.

        Args:
            node (str): The command to execute
        """
        logging.debug(f"Executing command {node}")
        nodemap = cam.get_harvester_nodemap(self.mainwindow.videothread.cap)
        with cam.IA_LOCK:
            getattr(nodemap, node).execute()
        self.update_fields()

    def update_fields(self):
        """Update the fields with the current values from the camera.

        This function is called when the settings window is opened
        or when the settings are changed in the main window.
        """
        try:
            nodemap = cam.get_harvester_nodemap(self.mainwindow.videothread.cap)
        except AttributeError:
            logging.debug("AttributeError: nodemap not found, camera not connected")
            return
        # Serialize node_map reads against the worker's fetch() so the poll never
        # accesses the producer concurrently with a live fetch (not thread-safe).
        # Never *wait* for the lock, though: a poll that queues behind the
        # device only stalls the GUI thread. A skipped poll only means the
        # fields refresh 500 ms later, which is invisible.
        if not cam.IA_LOCK.acquire(blocking=False):
            logging.debug("Camera busy; skipping this settings poll")
            return
        try:
            for node in self.settings:
                # Access_modes possible: NA (1), ?, RO (3), RW (4)
                widget = self.settings[node]["widget"]
                widget.blockSignals(True)
                try:
                    access_mode = getattr(nodemap, node).get_access_mode()
                    if type(widget) is QtWidgets.QSpinBox:
                        widget.setValue(getattr(nodemap, node).value)
                        widget.setReadOnly(
                            False
                        ) if access_mode == 4 else widget.setReadOnly(True)
                    elif type(widget) is QtWidgets.QDoubleSpinBox:
                        value = float(getattr(nodemap, node).value)
                        # A node's range can move (e.g. ExposureTime max with
                        # the frame rate); widen instead of showing it clamped.
                        if not widget.minimum() <= value <= widget.maximum():
                            widget.setRange(
                                min(value, widget.minimum()), max(value, widget.maximum())
                            )
                        widget.setValue(value)
                        widget.setReadOnly(
                            False
                        ) if access_mode == 4 else widget.setReadOnly(True)
                    elif type(widget) is QtWidgets.QComboBox:
                        widget.setCurrentText(str(getattr(nodemap, node).value))
                        widget.setEnabled(True) if access_mode == 4 else widget.setEnabled(
                            False
                        )
                    elif type(widget) is QtWidgets.QCheckBox:
                        widget.setChecked(getattr(nodemap, node).value)
                        widget.setEnabled(True) if access_mode == 4 else widget.setEnabled(
                            False
                        )
                    elif type(widget) is QtWidgets.QLineEdit:
                        widget.setText(str(getattr(nodemap, node).value))
                        widget.setReadOnly(
                            False
                        ) if access_mode == 4 else widget.setReadOnly(True)
                except AccessException:
                    continue
                finally:
                    # In a finally, not a trailing statement: the
                    # AccessException path above used to `continue` straight
                    # past it, leaving that widget with its signals blocked for
                    # the rest of the session.
                    widget.blockSignals(False)
        finally:
            cam.IA_LOCK.release()

    def update_node(self, node, value):
        """Update the camera settings based on the settings window."""
        logging.debug(f"Setting {node} to {value}")
        profile = self.mainwindow.profile
        # The main-window mirrors are integer widgets, and PyQt6 rejects a
        # float in QSpinBox/QSlider.setValue with a TypeError - which ended
        # this slot before the value ever reached the camera.
        if node == profile.frame_rate_node:
            self.mainwindow.ui.sb_fps.setValue(int(round(value)))
            self.mainwindow.on_fps_changed()
        elif node == profile.exposure_node:
            self.mainwindow.ui.sb_exposure.setValue(int(round(value)))
            self.mainwindow.on_exposure_changed()
        elif node == profile.gain_node:
            self.mainwindow.ui.sb_analog_gain.setValue(int(round(value)))
            self.mainwindow.on_analog_gain_changed()
        elif node == "BlackLevel":
            self.mainwindow.ui.hsli_black_level.setValue(int(round(value)))
            self.mainwindow.on_blacklevel_changed()
        cam.set_attribute(self.mainwindow.videothread.cap, node, value)
        self.update_fields()


class MainWindow(QtWidgets.QMainWindow):
    """Main window for the application.

    The UI is created using Qt Designer and converted to python using pyuic6.
    The VideoThread class is used to capture video frames and emit them to the main thread.
    The video feed is displayed using pyqtgraph's ImageItem.
    The user can select the video source from a combobox and connect to the source using the "Connect" button.
    The "Start"/"Stop" button starts and pauses the video feed.
    The "Record" button can be used to record a given number of frames into a hdf5 file.

    Attributes:
        ui (Ui_MainWindow): The UI object created using Qt Designer
        videothread (VideoThread | None): The worker thread to capture video frames
        is_running (bool): Flag to control the video feed
        source (str): The video source
        cam_indices (list[int]): List of available camera indices for opencv
    """

    def __init__(self, *args, **kwargs) -> None:
        super(MainWindow, self).__init__(*args, **kwargs)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        # True while on_btn_acquire_clicked records. The recording loop pumps
        # the event loop for its preview, so everything that could re-enter the
        # camera (or close the window) has to check this.
        self.is_recording: bool = False
        # Recording size label: a recent frame (shape, dtype, gzip ratio), its
        # gzip ratio, and whether the label shows the held recording or the
        # planned one.
        self._size_frame: np.ndarray | None = None
        self._gzip_ratio: float | None = None
        self._size_shows_recording: bool = False
        # Quirks of the connected camera family (node names); replaced with
        # the detected profile in setup_settings() once a Harvester camera
        # connects. The settings window reads it from here as well.
        self.profile = camera_profiles.SFNC_DEFAULT

        self.ui.settings_window = SettingsWindow(self)

        # Setup and add the ImageItem for displaying the video feed
        self.Image = self.ui.ImageView
        self.Image.ui.menuBtn.setHidden(True)
        self.Image.ui.roiBtn.setHidden(True)
        self.Image.getView().setAspectLocked(True)
        # Disable menu
        self.Image.getView().setMenuEnabled(False)
        self.Image.discreteTimeLine = True

        # Initialize variables
        self.videothread: None | VideoThread = None
        self.is_running: bool = False
        # (height, width) of the AOI just applied: the first live frame of
        # that size re-fits the view once (see update_image).
        self._autorange_shape: tuple[int, int] | None = None
        # An AOI change is running or has just finished (see _apply_aoi):
        # further changes are ignored and the AOI controls disabled.
        self._aoi_busy: bool = False
        self._aoi_cooldown = QtCore.QTimer(self)
        self._aoi_cooldown.setSingleShot(True)
        self._aoi_cooldown.setInterval(int(AOI_COOLDOWN_S * 1000))
        self._aoi_cooldown.timeout.connect(self._end_aoi_cooldown)
        # Identifies the latest first-frame check of an AOI change, and when
        # the camera was restarted for it.
        self._aoi_watch: int = 0
        self._aoi_started_at: float | None = None
        self.source: str = "random"
        self.recording: np.ndarray = np.array([])
        # Identity of self.recording: every file it is saved to carries both.
        self.recording_id: str | None = None
        self.recording_timestamp: str | None = None  # start, %Y%m%d%H%M%S
        # Everything else saved with self.recording (camera attributes, fps,
        # timestamps, frame counters), captured when it was recorded or loaded
        # from its file. save() used to read these from whatever camera was
        # connected at save time - or fail when none was.
        self.recording_metadata: dict = {}
        self.ctis: list[str] = []
        self.filename = "."

        self.setup_ui_components()

    def setup_ui_components(self) -> None:
        """Set up UI components and connect signals."""
        # Connect the buttons to their respective functions
        self.ui.pb_connect.clicked.connect(self.connect_video)
        self.ui.pb_live.clicked.connect(self.toggle_video)
        self.ui.actionExit.triggered.connect(self.close)
        self.ui.pb_acquire.clicked.connect(self.on_btn_acquire_clicked)
        self.ui.pb_acquire.setDisabled(True)
        self.ui.pb_save.clicked.connect(self.save)
        self.ui.sb_frames.editingFinished.connect(self.on_frames_changed)
        # The disk estimate compresses a frame: every few seconds, never per frame.
        self._size_timer = QtCore.QTimer(self)
        self._size_timer.setInterval(5000)
        self._size_timer.timeout.connect(self._refresh_disk_estimate)
        self._size_timer.start()
        self.on_frames_changed()  # run once to setup the seconds display:
        self.ui.sb_seconds.editingFinished.connect(self.on_seconds_changed)
        self.ui.actionOpen.triggered.connect(self.open_file)
        self.ui.actionSelect_GenTLProducer.triggered.connect(self.find_cti_dialog)
        self.ui.pb_settings.clicked.connect(self.on_settings_pressed)
        self.ui.pb_save_frame.clicked.connect(self.save_current_frame)

        # Disable certain elements initially
        self.ui.pb_live.setDisabled(True)
        self.ui.lbl_status.setStyleSheet("color: red;")
        self.ui.recording.setHidden(True)

        self.ui.settings.setHidden(True)
        self.ui.sb_fps.editingFinished.connect(self.on_fps_changed)
        self.ui.sb_exposure.editingFinished.connect(self.on_exposure_changed)
        self.ui.sb_analog_gain.valueChanged.connect(self.on_analog_gain_changed)
        self.ui.hsli_black_level.valueChanged.connect(self.on_blacklevel_changed)
        # One camera write per edit, not one per keystroke or per pixel of a
        # slider drag: each write is a GenCP transaction through the grabber.
        self.ui.sb_analog_gain.setKeyboardTracking(False)
        self.ui.hsli_black_level.setTracking(False)
        self.ui.hsli_black_level.sliderMoved.connect(
            lambda value: self.ui.lbl_black_level_current.setText(str(value))
        )

        # Auto exposure / auto gain toggles, appended on the right of their
        # rows. Hidden until a camera that has the respective auto feature is
        # connected (see setup_auto_boxes).
        self.ui.cb_auto_exposure = QtWidgets.QCheckBox(text="Auto")
        self.ui.cb_auto_exposure.setVisible(False)
        self.ui.hLay_exposure.addWidget(self.ui.cb_auto_exposure)
        self.ui.cb_auto_exposure.toggled.connect(self.on_auto_exposure_toggled)
        self.ui.cb_auto_gain = QtWidgets.QCheckBox(text="Auto")
        self.ui.cb_auto_gain.setVisible(False)
        self.ui.hLay_analog_gain.addWidget(self.ui.cb_auto_gain)
        self.ui.cb_auto_gain.toggled.connect(self.on_auto_gain_toggled)
        self.ui.cb_histogram.checkStateChanged.connect(self.on_histogram_checked)
        self.ui.ImageView.timeLine.setPen(
            width=10
        )  # Make the cursor in timeline bigger
        self.ui.pb_play.clicked.connect(self.on_play_clicked)
        self.ui.sb_goto_frame.editingFinished.connect(
            lambda: self.Image.setCurrentIndex(self.ui.sb_goto_frame.value())
        )
        self.ui.ImageView.getImageItem().sigImageChanged.connect(
            lambda: self.ui.lbl_current_frame.setText(
                f"Current frame: {self.ui.ImageView.currentIndex}"
            )
        )

        # Set tooltips for the labels
        self.ui.lbl_fps_minmax.setToolTip(self.ui.sb_fps.toolTip())
        self.ui.lbl_fps.setToolTip(self.ui.sb_fps.toolTip())

        self.ui.lbl_exposure.setToolTip(self.ui.sb_exposure.toolTip())
        self.ui.lbl_exposure_minmax.setToolTip(self.ui.sb_exposure.toolTip())

        self.ui.lbl_analog_gain_minmax_2.setToolTip(self.ui.sb_analog_gain.toolTip())
        self.ui.lbl_analog_gain.setToolTip(self.ui.sb_analog_gain.toolTip())

        self.ui.lbl_black_level.setToolTip(self.ui.hsli_black_level.toolTip())
        self.ui.lbl_black_level_current.setToolTip(self.ui.hsli_black_level.toolTip())
        self.ui.lbl_black_level_min.setToolTip(self.ui.hsli_black_level.toolTip())
        self.ui.lbl_black_level_max.setToolTip(self.ui.hsli_black_level.toolTip())

        # Image size / ROI, under the Settings menu. Select ROI, Full sensor
        # and Image size... all go through _apply_aoi, which re-opens the
        # camera to write the AOI before a first start, and persists the chosen
        # size for the next connect. All three stay disabled until a Harvester
        # camera connects (see _update_aoi_controls).
        self.ui.menuImageSize = self.ui.menuSettings.addMenu("Image size / ROI")
        # ROI tool: drag a box over the live view, and the camera reads out
        # only that region.
        self.ui.actionSelect_ROI = QtGui.QAction("Select ROI on live view", self)
        self.ui.actionSelect_ROI.setCheckable(True)
        self.ui.actionSelect_ROI.setShortcut(QtGui.QKeySequence("Ctrl+R"))
        self.ui.actionSelect_ROI.setToolTip(
            "Drag a box over the live view; the camera then reads out only that "
            "region (snapped to its AOI grid). Esc cancels."
        )
        self.ui.actionFull_sensor = QtGui.QAction("Full sensor", self)
        self.ui.actionFull_sensor.setToolTip("Read out the whole sensor again (offsets 0).")
        self.ui.actionImage_size = QtGui.QAction("Image size…", self)
        for action in (
            self.ui.actionSelect_ROI,
            self.ui.actionFull_sensor,
            self.ui.actionImage_size,
        ):
            action.setEnabled(False)
            self.ui.menuImageSize.addAction(action)
        # Ctrl+R works with the menu closed too.
        self.addAction(self.ui.actionSelect_ROI)
        self.ui.menuImageSize.setToolTipsVisible(True)
        self.ui.actionSelect_ROI.toggled.connect(self.on_roi_toggled)
        self.ui.actionFull_sensor.triggered.connect(self.on_full_sensor)
        self.ui.actionImage_size.triggered.connect(self.on_image_size)
        # The camera's current AOI, kept in the status bar.
        self.ui.lbl_aoi = QtWidgets.QLabel()
        self.ui.lbl_aoi.setToolTip("Camera image size (AOI) @ (OffsetX, OffsetY)")
        self.statusBar().addPermanentWidget(self.ui.lbl_aoi)
        self._roi_overlay = RoiDragOverlay(self.Image.getImageItem())
        self._roi_overlay.setVisible(False)
        self._roi_overlay.describe = self._describe_roi_box
        self._roi_overlay.sigBoxFinished.connect(self.on_roi_box)
        # Not part of the bounds: auto-range keeps fitting the image only.
        self.Image.getView().addItem(self._roi_overlay, ignoreBounds=True)
        self._roi_escape = QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_Escape), self)
        self._roi_escape.setEnabled(False)
        self._roi_escape.activated.connect(lambda: self.ui.actionSelect_ROI.setChecked(False))
        # Camera AOI constraints and AOI, read when ROI mode starts; used for
        # the live preview of the AOI the box will become.
        self._roi_aoi: tuple[cam.AoiLimits, tuple[int, int, int, int]] | None = None

        self.populate_video_sources()

    def populate_video_sources(self) -> None:
        """Populate combobox with available video sources.

        Refuses to run while a camera is connected. Enumerating builds a second
        Harvester over the same GenTL producer and resets it when done, which
        unloads the producer library - with a device open through it, that
        destroys handles still in use. Probing the OpenCV indices reopens a
        webcam that may currently be streaming, for the same reason.
        """
        if self.videothread is not None:
            logging.warning(
                "Not rescanning video sources while a camera is connected: "
                "re-enumerating would reset the GenTL producer in use."
            )
            QtWidgets.QMessageBox.information(
                self,
                "Camera connected",
                "Disconnect the current camera before rescanning for sources.",
            )
            return
        if has_stuck_workers():
            # Re-enumerating destroys every ImageAcquirer of the producer and
            # reloads it - under the call the old worker is still stuck in.
            QtWidgets.QMessageBox.information(
                self,
                "Camera busy",
                "The previous camera has not been released yet. Try again once "
                "it has (see the status bar).",
            )
            return

        previous = self.ui.cb_source.currentText()
        # Rebuild from scratch. This runs again whenever a .cti is added, and
        # appending duplicated every entry that was already there.
        self.ui.cb_source.clear()

        # Add OpenCV camera indices
        cam_indices: list[int] = cam.get_camera_indices()
        [self.ui.cb_source.addItem(f"Webcam {i}") for i in cam_indices]

        # Add Harvester cameras. Deduplicated: add_file() rejects a producer
        # that is already loaded, so a repeated scan used to break enumeration
        # outright.
        for cti in cam.load_cti_envvar():
            if cti not in self.ctis:
                self.ctis.append(cti)
        harvester_cams: list[dict] = cam.return_harvester_cameras(self.ctis)
        [
            self.ui.cb_source.addItem(f"{cam['display_name']}")
            for cam in harvester_cams
            if cam["model"] != "Unknown Model"
        ]
        if self.ui.cb_source.findText("random") == -1:
            self.ui.cb_source.addItem("random")
        if previous:
            index = self.ui.cb_source.findText(previous)
            if index != -1:
                self.ui.cb_source.setCurrentIndex(index)

    def event(self, event: QtCore.QEvent) -> bool:
        """Keep the ROI hint in the status bar while ROI mode is active.

        Hovering a menu entry (Settings > Image size / ROI, say) clears the
        status bar when the pointer leaves it.
        """
        if (
            event.type() == QtCore.QEvent.Type.StatusTip
            and not event.tip()
            and self.ui.actionSelect_ROI.isChecked()
        ):
            self.statusBar().showMessage(ROI_HINT)
            return True
        return super().event(event)

    def closeEvent(self, event) -> None:
        """Orderly stop the camera before the window closes.

        Stops acquisition and joins the worker before Python teardown, so the
        GenTL producer is never destroyed while still streaming (a whole-system
        freeze cause).
        """
        if self.is_recording:
            # The recording loop is still on the stack - it pumps events for
            # its preview, which is how this close got here. Tearing the camera
            # down now destroyed it under the loop and discarded the recording.
            event.ignore()
            self.statusBar().showMessage(
                "Recording in progress - close the window once it has finished.", 10000
            )
            return
        if self.videothread:
            self.disconnect_video()
        else:
            # No worker, but the settings panel may still hold a running poll.
            self.ui.settings_window.teardown()
        self.ui.settings_window.close()
        # Only here: this unloads the GenTL producers, which disconnect_video
        # deliberately leaves alone. Not while a worker is stuck inside one:
        # unloading it under that call is the crash teardown exists to avoid.
        if has_stuck_workers():
            cam.abandon_harvester()
        else:
            cam.release_harvester()
        event.accept()

    @contextlib.contextmanager
    def _dropping_queued_input(self):
        """Run a blocking operation, then drop the input queued meanwhile.

        Connect and disconnect block the GUI thread. Clicks made in that time
        are queued and delivered afterwards, to whatever the buttons mean by
        then: a second click on Connect arrived as Disconnect and tore the
        camera down again right away (open/start/stop/destroy churn on the
        frame grabber). Those clicks now go to a filter that discards them.
        """
        app = QtWidgets.QApplication.instance()
        blocker = _InputBlocker(self)
        app.installEventFilter(blocker)
        try:
            yield
        finally:
            try:
                app.processEvents()  # delivers the queued clicks to the filter
            finally:
                app.removeEventFilter(blocker)

    def connect_video(self) -> None:
        """Read the video source and start the video thread."""
        if self.videothread:
            return
        if has_stuck_workers():
            QtWidgets.QMessageBox.information(
                self,
                "Camera busy",
                "The previous camera has not been released yet. Try again once "
                "it has (see the status bar).",
            )
            return
        with self._dropping_queued_input():
            self._connect_video()

    def _connect_video(self) -> bool:
        """Open the selected source and put the UI into the paused state.

        A Harvester camera comes back with its saved AOI written and, if that
        changed its image size, re-opened once so the frame grabber follows
        (cam.setup_cam); a failure there is reported here like any other.

        Returns:
            bool: Whether the source was opened; a failure has been reported.
        """
        self.source = self.ui.cb_source.currentText()
        logging.info(f"Connecting to {self.source!r}")
        try:
            videothread = VideoThread(self.source, self.ctis)
        except Exception as e:
            # Report it and stay disconnected; setup_cam has already released
            # whatever it managed to open. (pyqtgraph replaces sys.excepthook,
            # so an escaping exception only reached stderr and left the user
            # with a button that silently did nothing.)
            logging.exception(f"Could not connect to {self.source}")
            QtWidgets.QMessageBox.critical(
                self,
                "Could not connect",
                f"Connecting to {self.source!r} failed:\n\n{e}",
            )
            return False
        self.videothread = videothread
        self.videothread.change_pixmap_signal.connect(self.update_image)
        self.ui.pb_live.setDisabled(False)
        self.ui.pb_acquire.setDisabled(False)
        self.ui.pb_connect.setText("Disconnect")
        self.ui.pb_connect.clicked.disconnect()
        self.ui.pb_connect.clicked.connect(self.disconnect_video)
        self.ui.cb_source.setDisabled(True)
        # Puts the UI into the paused state (status orange). The camera is
        # connected without acquiring; live view or a recording starts it.
        self.pause_video()
        try:
            self.on_source_connected()
        except Exception as e:
            # The camera is already open: keep the connection, drop the
            # settings panel, and tell the user.
            logging.exception("Could not populate the camera settings")
            self.ui.settings_window.teardown()
            self.ui.settings.setHidden(True)
            self.ui.pb_settings.setDisabled(True)
            QtWidgets.QMessageBox.warning(
                self,
                "Settings unavailable",
                f"The camera connected, but its settings could not be "
                f"read:\n\n{e}",
            )
        logging.info(f"Connected to {self.source!r}")
        return True

    def disconnect_video(self) -> None:
        """Stop the video thread, release the camera, and reset the UI."""
        if not self.videothread:
            return
        with self._dropping_queued_input():
            # Stop polling the node map before the device goes away, then
            # release it explicitly. Dropping the reference and leaving the
            # teardown to __del__ kept the camera opened for an unpredictable
            # stretch, so a quick reconnect hit a device the producer still
            # held. close() stops the camera quiesced (cam.quiesce_and_stop)
            # and keeps the producer loaded for the next connect.
            logging.info(f"Disconnecting from {self.source!r}")
            self.ui.settings_window.teardown()
            worker = self.videothread
            worker.close()
            self.videothread = None
            logging.info(f"Disconnected from {self.source!r}")
            self._show_disconnected()
            if worker.isRunning():
                self._hold_until_released(worker)
        cam.sync_log()

    def _show_disconnected(self) -> None:
        """Put the controls into the disconnected state."""
        self.is_running = False
        self._update_aoi_controls()
        self.ui.pb_live.setDisabled(True)
        self.ui.pb_connect.setText("Connect")
        self.ui.pb_connect.clicked.disconnect()
        self.ui.pb_connect.clicked.connect(self.connect_video)
        self.ui.cb_source.setDisabled(False)
        self.ui.pb_acquire.setDisabled(True)
        self.ui.pb_live.setText("Start")
        self.ui.lbl_status.setStyleSheet("color: red;")
        self.ui.settings.setHidden(True)
        # Reset the per-camera row extensions until the next connect.
        for checkbox, spinbox in (
            (self.ui.cb_auto_exposure, self.ui.sb_exposure),
            (self.ui.cb_auto_gain, self.ui.sb_analog_gain),
        ):
            checkbox.blockSignals(True)
            checkbox.setChecked(False)
            checkbox.setVisible(False)
            checkbox.blockSignals(False)
            spinbox.setEnabled(True)
        self.profile = camera_profiles.SFNC_DEFAULT
        self.ui.pb_settings.setDisabled(True)
        self._show_aoi(None)

    def _hold_until_released(self, worker: VideoThread) -> None:
        """Keep camera access closed until a stuck worker has really exited.

        close() keeps such a worker's camera handles (freeing them under the
        stuck call is a use-after-free) and releases them when it finishes. A
        connect or rescan before that would re-enumerate or reset the producer
        under the stuck call, or block on the device it still holds.
        """
        logging.warning("The capture worker is stuck; camera access is blocked until it exits")
        for widget in (self.ui.pb_connect, self.ui.cb_source):
            widget.setEnabled(False)
        self.ui.actionSelect_GenTLProducer.setEnabled(False)
        self.statusBar().showMessage(
            "The camera driver has not returned yet; waiting for it to release the camera..."
        )
        worker.finished.connect(self._on_stuck_worker_released)

    def _on_stuck_worker_released(self) -> None:
        if has_stuck_workers():
            return
        for widget in (self.ui.pb_connect, self.ui.cb_source):
            widget.setEnabled(True)
        self.ui.actionSelect_GenTLProducer.setEnabled(True)
        self.statusBar().showMessage("The previous camera has been released.", 10000)

    def start_video(self) -> None:
        if not self.videothread:
            raise ValueError("Video thread not started")
        # starts camera acquisition and the worker thread once
        try:
            started = self.videothread._start()
        except Exception as e:
            logging.exception("Could not start the live view")
            QtWidgets.QMessageBox.critical(
                self, "Could not start", f"Starting the live view failed:\n\n{e}"
            )
            return
        if not started:
            # The previous worker never exited (a pause that timed out). Do not
            # pretend the live view restarted: a second start() on the same
            # device while the old fetch() is still in flight is exactly the
            # race this guards against.
            QtWidgets.QMessageBox.warning(
                self,
                "Camera busy",
                "The previous live view has not stopped yet, so it was not "
                "restarted. Try again; if it keeps happening, disconnect and "
                "reconnect the camera.",
            )
            return
        # No saving while live: save() runs on the GUI thread, and every frame
        # emitted meanwhile would queue up in memory until it returned.
        self.ui.pb_save.setDisabled(True)
        self.is_running = True
        self.ui.pb_live.setText("Pause")
        self.ui.lbl_status.setStyleSheet("color: green;")
        self._update_aoi_controls()

    def pause_video(self) -> None:
        if not self.videothread:
            raise ValueError("Video thread not started")
        self.videothread.stop()
        self._show_paused()

    def _show_paused(self) -> None:
        """Put the controls into the paused (connected, not acquiring) state."""
        self.is_running = False
        self.ui.pb_live.setText("Start")
        self.ui.lbl_status.setStyleSheet("color: orange;")
        # Start disabled Save; an unsaved recording must be saveable again.
        self.ui.pb_save.setEnabled(self.recording.size > 0)
        self._update_aoi_controls()

    def toggle_video(self) -> None:
        if not self.is_running:
            self.start_video()
        else:
            self.pause_video()

    def update_image(self, frame: np.ndarray) -> None:
        # Frames are stored/exported in the camera's natural (h, w) orientation
        # (that is what makes the fast recording path linear), but the app has
        # always shown them transposed on screen. Transpose at display time only,
        # so the on-screen picture is unchanged while the hot path stays fast.
        disp = frame.T if frame.ndim == 2 else frame.swapaxes(1, 2)
        # For the size label. A recording's frame is copied: a view would keep
        # the whole recording resident after it is released. Not while
        # recording: those frames are views into the recording being filled.
        if frame.ndim == 3:
            self._size_frame = frame[-1].copy()
        elif not self.is_recording:
            self._size_frame = frame
        if self.ui.cb_autolevel.isChecked():
            levels = (disp.T[1::4, ::4].min(), disp.T[1::4, ::4].max())
        else:
            levels = (0, 255)
        self.Image.setImage(
            disp, autoRange=False, autoHistogramRange=False, levels=levels
        )
        if self._autorange_shape is not None and frame.shape[-2:] == self._autorange_shape:
            # First frame at a newly applied AOI: fit it once, as the old zoom
            # and pan refer to the previous size.
            self._autorange_shape = None
            self.Image.getView().autoRange()
            if self._aoi_started_at is not None:
                logging.info(
                    f"First {frame.shape[-1]}x{frame.shape[-2]} frame "
                    f"{time.monotonic() - self._aoi_started_at:.2f} s after the restart"
                )
                self._aoi_started_at = None
        self.ui.lbl_img_minmax.setText(
            f"Pixelvalue Min: {disp.T[1::4,::4].min()} - Max: {disp.T[1::4,::4].max()}"
        )
        # Not during a recording: its dialog would stall the recording loop.
        if not self.is_recording and not self.ui.pb_save_frame.isEnabled():
            self.ui.pb_save_frame.setDisabled(False)
        if frame.ndim == 3:
            self.ui.recording.setHidden(False)
            self.ui.sb_goto_frame.setMaximum(frame.shape[0] - 1)
            self.ui.lbl_goto_frame_max.setText(f"/ {frame.shape[0] - 1}")
        else:
            self.ui.recording.setHidden(True)

    def on_btn_acquire_clicked(self) -> None:
        self.pause_video()
        if self.videothread is not None and self.videothread.isRunning():
            # pause_video() -> VideoThread.stop() only gives up on the worker
            # when a call inside the driver does not return. Recording now
            # would start a second, concurrent start()/fetch()/stop() sequence
            # on the same ImageAcquirer the stuck worker is still using, so
            # refuse instead of silently racing it.
            logging.warning(
                "Video thread did not stop in time; aborting recording to "
                "avoid a concurrent-access race on the camera."
            )
            QtWidgets.QMessageBox.warning(
                self,
                "Camera busy",
                "Live view did not stop in time, so recording was cancelled "
                "to avoid accessing the camera from two threads at once. "
                "Try again; if it keeps happening, disconnect and reconnect "
                "the camera.",
            )
            return
        # Let go of the previous recording before allocating the next one;
        # otherwise both are resident at once.
        self._release_display()
        self.recording = np.array([])
        self.recording_metadata = {}
        n_frames = int(self.ui.sb_frames.text())
        with self._recording_mode():
            try:
                self.acquire(n_frames, self.ui.progressBar)
            except cam.RecordingInterrupted as e:
                # acquire() kept the frames recorded before the camera stopped.
                logging.warning(f"Recording stopped early: {e}")
                QtWidgets.QMessageBox.warning(
                    self,
                    "Recording incomplete",
                    f"{e}\n\nThe frames recorded until then were kept.",
                )
            except Exception as e:
                logging.exception("Recording failed")
                QtWidgets.QMessageBox.critical(
                    self, "Recording failed", f"The recording was aborted:\n\n{e}"
                )
        self.ui.pb_save.setEnabled(self.recording.size > 0)
        if self.recording.size > 0:
            self.update_image(self.recording)
        self._size_shows_recording = self.recording.size > 0
        self._refresh_disk_estimate()

    @contextlib.contextmanager
    def _recording_mode(self):
        """Hold everything that could touch the camera while recording.

        The recording loop pumps the event loop after every frame (so the
        preview repaints) while it owns the device. Any control left enabled
        re-enters it from inside the loop: closing the window tore the camera
        down under the loop, File > Open stopped acquisition mid-recording,
        Settings restarted the node-map poll between two fetches, and the
        fps/exposure/gain controls wrote the camera mid-recording (the saved
        fps then no longer matched). A dialog opened from inside the loop would
        stall it while the camera keeps streaming.
        """
        with self._camera_controls_held():
            self.is_recording = True
            try:
                yield
            finally:
                self.is_recording = False

    @contextlib.contextmanager
    def _camera_controls_held(self):
        """Disable every control that touches the camera; restore them afterwards.

        For a recording and for an AOI change. The node-map poll of the
        settings panel pauses as well.
        """
        widgets = (
            self.ui.pb_acquire,
            self.ui.pb_connect,
            self.ui.pb_live,
            self.ui.actionSelect_ROI,
            self.ui.actionFull_sensor,
            self.ui.actionImage_size,
            self.ui.pb_settings,
            self.ui.pb_save,
            self.ui.pb_save_frame,
            self.ui.cb_source,
            self.ui.settings,
            self.ui.actionOpen,
            self.ui.actionSelect_GenTLProducer,
            self.ui.actionExit,
        )
        was_enabled = {widget: widget.isEnabled() for widget in widgets}
        settings_window = self.ui.settings_window
        settings_window.timer.stop()
        settings_window.setEnabled(False)
        for widget in widgets:
            widget.setEnabled(False)
        try:
            yield
        finally:
            for widget, enabled in was_enabled.items():
                widget.setEnabled(enabled)
            settings_window.setEnabled(True)
            if settings_window.isVisible():
                settings_window.start_polling()
            # The AOI controls follow the state afterwards, not the one
            # before (an AOI cooldown may have ended meanwhile).
            self._update_aoi_controls()

    def _release_display(self) -> None:
        """Clear the view and let go of the array it shows."""
        self.Image.clear()
        # pyqtgraph's ImageView.clear() keeps imageDisp - a view of the
        # previous recording - so that whole array stayed resident.
        self.Image.imageDisp = None

    def toggle_settings(self) -> None:
        if self.ui.settings.isHidden():
            self.ui.settings.setHidden(False)
        else:
            self.ui.settings.setHidden(True)

    def acquire(
        self, n_frames: int, progressbar: None | QtWidgets.QProgressBar
    ) -> None:
        if not self.videothread:
            raise ValueError("Video thread not started")

        # Mutable holder for the throttle timestamp, so the first frame is
        # always shown immediately (nonlocal: closure writes through it).
        preview_state = [0.0]
        # Countdown: [first frame time, last text update, frames seen]. Until a
        # rate is measured the configured fps stands in.
        countdown = [0.0, 0.0, 0]
        if progressbar is not None:
            progressbar.setFormat(format_seconds_left(n_frames, self.ui.sb_fps.value()))

        def preview(frame: np.ndarray) -> None:
            """Show the frame being recorded and let the UI repaint.

            Recording runs on the GUI thread, so repainting needs an explicit
            event-loop pump after each frame, otherwise nothing renders until
            the loop finishes. setImage on a full-res frame takes ~1.5 ms, which
            alone would cap recording at ~600 fps, so image updates are throttled
            to ~30 fps while the event pump still runs every frame.
            """
            now = time.monotonic()
            if preview_state[0] == 0.0 or now - preview_state[0] >= 0.033:
                preview_state[0] = now
                self.update_image(frame)
            countdown[2] += 1
            if countdown[2] == 1:
                countdown[0] = countdown[1] = now
            elif progressbar is not None and now - countdown[1] >= 0.25:
                countdown[1] = now
                rate = (countdown[2] - 1) / (now - countdown[0])
                progressbar.setFormat(format_seconds_left(n_frames - countdown[2], rate))
            QtWidgets.QApplication.processEvents()

        started = datetime.datetime.now()
        try:
            if self.source == "random":
                imgs = cam.record_random_frames(n_frames, progressbar, preview=preview)
            elif "Webcam" in self.source:
                imgs = cam.record_webcam_frames(
                    self.videothread.cap, n_frames, progressbar, preview=preview
                )
            else:
                imgs = cam.record_harvester_frames(
                    self.videothread.cap, n_frames, progressbar, preview=preview
                )
        except cam.RecordingInterrupted as e:
            if len(e.frames) == 0:
                raise
            self._store_recording(e.frames, started)
            raise
        finally:
            if progressbar is not None:
                progressbar.setFormat("%p%")  # as importexport does after Saving/Loading
        self._store_recording(imgs, started)

    def _store_recording(self, frames: np.ndarray, started: datetime.datetime) -> None:
        """Keep a fresh recording together with the metadata that belongs to it.

        The camera attributes are read now, right after recording, so the file
        saved later describes this recording - not the camera's state (or a
        different camera) at save time.
        """
        self.recording = frames
        self.recording_id = str(uuid.uuid4())
        self.recording_timestamp = started.strftime("%Y%m%d%H%M%S")
        metadata: dict = {}
        cap = self.videothread.cap if self.videothread else None
        if self.source == "random":
            metadata["fps"] = 30
        elif isinstance(cap, cv2.VideoCapture):
            metadata["fps"] = cam.get_webcam_fps(cap)
        elif isinstance(cap, cam.ImageAcquirer):
            metadata.update(cam.get_all_attributes_harvesters(cap))
            metadata["fps"] = self.ui.sb_fps.value()
            # Only the Mikrotron info fields carry a counter and a timestamp in
            # the first pixels; on any other camera those are image content.
            if cam.info_fields_enabled(cap):
                metadata["timestamps"] = [
                    cam.extract_timestamp(frame) / 25_000_000 for frame in frames
                ]
                metadata["frame_counters"] = [
                    cam.extract_frame_counter(frame) for frame in frames
                ]
        self.recording_metadata = metadata
        self.filename = "."

    def _metadata_for_saving(self) -> dict:
        """The recording's own metadata plus its identity.

        Every attribute of a loaded file is kept as it was.
        """
        if self.recording_id is None:  # loaded from a file saved without an id
            self.recording_id = str(uuid.uuid4())
        metadata = dict(self.recording_metadata)
        metadata["recording_id"] = self.recording_id
        metadata["timestamp"] = (
            self.recording_timestamp or datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        )
        return metadata

    def save(self) -> None:
        """Save the current recording (recorded or loaded) to a file."""
        if self.recording.size == 0:
            QtWidgets.QMessageBox.information(
                self, "Nothing to save", "Record or open a recording first."
            )
            return
        filename, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save File",
            "",
            "HDF5 Files (*.h5);;Images (*.png);;Images (*.jpg)",
        )
        if not filename:
            return  # cancelled
        suffix = {"Images (*.png)": ".png", "Images (*.jpg)": ".jpg"}.get(
            selected_filter, ".h5"
        )
        if not filename.lower().endswith(suffix):
            filename += suffix
            # The dialog's overwrite prompt covered the name as typed, not this.
            if os.path.exists(filename) and (
                QtWidgets.QMessageBox.question(
                    self, "Overwrite?", f"{filename} already exists. Overwrite it?"
                )
                != QtWidgets.QMessageBox.StandardButton.Yes
            ):
                return
        try:
            if suffix == ".h5":
                importexport.save_frames_to_h5(
                    self.recording,
                    filename,
                    metadata=self._metadata_for_saving(),
                    progressbar=self.ui.progressBar,
                )
            elif suffix == ".png":
                importexport.save_frames_to_png(
                    self.recording, filename, progressbar=self.ui.progressBar
                )
            else:
                importexport.save_frames_to_jpg(
                    self.recording, filename, progressbar=self.ui.progressBar
                )
        except Exception as e:
            logging.exception(f"Saving the recording to {filename} failed")
            QtWidgets.QMessageBox.critical(
                self,
                "Saving failed",
                f"The recording could not be saved to {filename}:\n\n{e}",
            )
            return
        logging.info(f"Saved recording to {filename}")
        self.filename = filename

    def on_frames_changed(self) -> None:
        """Update the progress bar maximum value."""
        n_frames = self.ui.sb_frames.value()
        fps = self.ui.sb_fps.value()
        self.ui.sb_seconds.setValue(n_frames / fps)
        self._show_planned_size()

    def on_seconds_changed(self) -> None:
        """Update the number of frames based on the seconds."""
        seconds = self.ui.sb_seconds.value()
        fps = self.ui.sb_fps.value()
        self.ui.sb_frames.setValue(int(seconds * fps))
        self._show_planned_size()

    def _show_planned_size(self) -> None:
        self._size_shows_recording = False
        self._update_size_label()

    def _refresh_disk_estimate(self) -> None:
        """Re-measure the gzip ratio on a recent frame and refresh the size label."""
        if self.is_recording:
            return
        if self._size_frame is not None:
            self._gzip_ratio = importexport.gzip_ratio(self._size_frame)
        self._update_size_label()

    def _update_size_label(self) -> None:
        """RAM of the held recording, or of the planned one, plus its h5 size estimate."""
        if self._size_shows_recording and self.recording.size > 0:
            prefix, nbytes = "Recorded: ", self.recording.nbytes
        else:
            frame = self._size_frame
            # Before any frame: the default Mono8 1920x1080 (also the random source).
            shape, dtype = (frame.shape, frame.dtype) if frame is not None else ((1080, 1920), np.uint8)
            prefix = ""
            nbytes = recording_nbytes(self.ui.sb_frames.value(), shape, dtype)
        disk = (
            "?" if self._gzip_ratio is None
            else f"≈ {importexport.format_bytes(nbytes * self._gzip_ratio)} (est.)"
        )
        self.ui.lbl_rec_size.setText(
            f"{prefix}RAM {importexport.format_bytes(nbytes)} · disk {disk}"
        )

    def on_source_connected(self) -> None:
        """Update the source based on the combobox."""
        self.source = self.ui.cb_source.currentText()
        if "random" in self.source or "Webcam" in self.source:
            self.ui.settings.setHidden(True)
        else: # Harvester camera
            # The saved AOI is already on the camera (cam.setup_cam); the
            # frame rate maximum read next depends on it.
            self.setup_resolution_settings()
            self.setup_settings()  # get minmax values for settings
            self.ui.pb_settings.setDisabled(False)
            self.ui.settings.setHidden(False)
            # Built when the panel is first shown, not on every connect.
            self.ui.settings_window.request_fill()

    def on_fps_changed(self) -> None:
        """Update the fps based on the settings."""
        cam.set_attribute(
            self.videothread.cap,
            self.profile.frame_rate_node,
            self.ui.sb_fps.value(),
        )
        self._show_exposure_range()
        self.on_exposure_changed()
        self.on_frames_changed()

    def _show_exposure_range(self) -> None:
        """The exposure label and spinbox maximum that the frame rate allows."""
        max_exposure = cam.get_max_exposure(self.ui.sb_fps.value())
        self.ui.lbl_exposure_minmax.setText(f"(2 - {max_exposure})")
        self.ui.sb_exposure.setMaximum(max_exposure)

    def on_exposure_changed(self) -> None:
        """Update the exposure based on the settings."""
        if self.ui.cb_auto_exposure.isChecked():
            return  # camera is in auto mode; manual value not pushed
        logging.debug(f"Setting exposure to {self.ui.sb_exposure.value()}")
        exposure = cam.cap_at_max_exposure(
            self.ui.sb_exposure.value(), self.ui.sb_fps.value()
        )
        self.ui.sb_exposure.setValue(exposure)
        cam.set_attribute(self.videothread.cap, self.profile.exposure_node, exposure)

    def on_analog_gain_changed(self) -> None:
        """Update the gain based on the settings."""
        logging.debug(f"Setting analog gain to {self.ui.sb_analog_gain.value()}")
        cam.set_attribute(
            self.videothread.cap, self.profile.gain_node, self.ui.sb_analog_gain.value()
        )

    def on_blacklevel_changed(self) -> None:
        """Update the blacklevel based on the settings."""
        logging.debug(f"Setting black level to {self.ui.hsli_black_level.value()}")
        self.ui.lbl_black_level_current.setText(str(self.ui.hsli_black_level.value()))
        cam.set_attribute(
            self.videothread.cap, "BlackLevel", self.ui.hsli_black_level.value()
        )

    def setup_settings(self, push: bool = True) -> None:
        """Read the camera's ranges into the settings panel.

        Args:
            push (bool): Write the panel's frame rate and exposure to the
                camera (a fresh connect). False when the camera is re-opened
                for an AOI change: it keeps the settings it has.
        """
        ia = self.videothread.cap
        node_map = ia.remote_device.node_map
        self.profile = camera_profiles.detect_profile(node_map)
        logging.info(f"Connected camera uses profile: {self.profile.key}")
        # Some cameras (e.g. TLSimu) report no frame-rate maximum anywhere;
        # keep the UI's default cap in that case instead of crashing.
        max_fps = camera_profiles.max_frame_rate(node_map, self.profile)
        if max_fps is None:
            logging.warning("Camera reports no frame rate maximum, keeping UI default")
            max_fps = self.ui.sb_fps.maximum()
        else:
            max_fps = int(max_fps)
        self.ui.sb_fps.setMaximum(max_fps)
        self.ui.lbl_fps_minmax.setText(f"(1 - {max_fps})")
        if push:
            self.on_fps_changed()
        else:
            self._show_exposure_range()
            self.on_frames_changed()
        self.setup_auto_boxes()

    def setup_auto_boxes(self) -> None:
        """Show the Auto checkboxes for the features this camera can automate.

        Runs after connecting a Harvester camera: a checkbox appears on the
        right of its row only when the connected camera exposes the respective
        auto node; its initial state mirrors the camera's current mode.
        """
        node_map = self.videothread.cap.remote_device.node_map
        for checkbox, spinbox, node_name in (
            (
                self.ui.cb_auto_exposure,
                self.ui.sb_exposure,
                self.profile.auto_exposure_node,
            ),
            (
                self.ui.cb_auto_gain,
                self.ui.sb_analog_gain,
                self.profile.auto_gain_node,
            ),
        ):
            value = None
            if node_name is not None:
                with cam.IA_LOCK:
                    try:
                        value = str(getattr(node_map, node_name).value)
                    except Exception as e:
                        logging.debug(f"{node_name} not available: {e}")
            checkbox.blockSignals(True)
            checkbox.setVisible(value is not None)
            checkbox.setChecked(value == camera_profiles.AUTO_ON)
            checkbox.blockSignals(False)
            spinbox.setEnabled(not checkbox.isChecked())
        self.setup_gain_range(node_map)

    def setup_gain_range(self, node_map) -> None:
        """Clamp the gain spinbox (and its label) to what the camera allows."""
        try:
            with cam.IA_LOCK:
                gain = getattr(node_map, self.profile.gain_node)
                lo, hi = float(gain.min), float(gain.max)
        except Exception as e:
            logging.debug(f"Gain range not available, keeping defaults: {e}")
            return
        self.ui.sb_analog_gain.setMinimum(int(lo))
        self.ui.sb_analog_gain.setMaximum(int(hi))
        self.ui.lbl_analog_gain_minmax_2.setText(f"({lo:g}-{hi:g})")

    def on_auto_exposure_toggled(self, checked: bool) -> None:
        """Switch the camera between auto and manual exposure."""
        if not self.videothread or type(self.videothread.cap) is not cam.ImageAcquirer:
            return
        if self.profile.auto_exposure_node is None:
            return
        cam.set_attribute(
            self.videothread.cap,
            self.profile.auto_exposure_node,
            camera_profiles.AUTO_ON if checked else camera_profiles.AUTO_OFF,
        )
        self.ui.sb_exposure.setEnabled(not checked)
        if not checked:
            self.on_exposure_changed()  # push the manual value again

    def on_auto_gain_toggled(self, checked: bool) -> None:
        """Switch the camera between auto and manual gain."""
        if not self.videothread or type(self.videothread.cap) is not cam.ImageAcquirer:
            return
        if self.profile.auto_gain_node is None:
            return
        cam.set_attribute(
            self.videothread.cap,
            self.profile.auto_gain_node,
            camera_profiles.AUTO_ON if checked else camera_profiles.AUTO_OFF,
        )
        self.ui.sb_analog_gain.setEnabled(not checked)
        if not checked:
            self.on_analog_gain_changed()  # push the manual value again

    def setup_resolution_settings(self) -> None:
        """Show the AOI of a freshly connected camera; enable the AOI actions.

        Read-only: the AOI saved by an earlier session has already been
        written (and the frame grabber re-opened for it) by cam.setup_cam.
        """
        try:
            _, aoi = cam.read_aoi(self.videothread.cap)
        except Exception as e:
            logging.warning(f"Could not read resolution: {e}")
            aoi = None
        self._show_aoi(aoi)
        self._update_aoi_controls()

    def _show_aoi(self, aoi: tuple[int, int, int, int] | None) -> None:
        """Show the camera's (width, height, offset_x, offset_y) in the status bar."""
        if aoi is None:
            self.ui.lbl_aoi.clear()
            return
        w, h, ox, oy = aoi
        self.ui.lbl_aoi.setText(f"{w} × {h} @ ({ox}, {oy})")

    def on_image_size(self) -> None:
        """Settings > Image size...: apply the Width x Height entered in a dialog."""
        ia = self._harvester_cap()
        if ia is None:
            logging.debug("Image size requires a Harvester camera")
            return
        try:
            limits, (width, height, _, _) = cam.read_aoi(ia)
        except Exception as e:
            logging.warning(f"Cannot read the camera AOI: {e}")
            QtWidgets.QMessageBox.warning(
                self, "Image size", f"The camera AOI could not be read:\n\n{e}"
            )
            return
        dialog = ImageSizeDialog(limits, (width, height), self)
        if not dialog.exec():
            return  # cancelled
        self._apply_aoi(dialog.sb_width.value(), dialog.sb_height.value())

    def _apply_aoi(
        self,
        width: int,
        height: int,
        offset_x: int | None = None,
        offset_y: int | None = None,
    ) -> None:
        """Apply an AOI to the connected Harvester camera and persist it.

        The one path for Image size..., the ROI tool and Full sensor, and one action
        for the user: the connection stays shown as connected, the camera
        controls are disabled while it runs, and live view resumes by itself
        if it was live (paused stays paused). Underneath, VideoThread.change_aoi
        joins the worker (no fetch in flight) and cam.change_aoi does: quiesced
        stop -> write the AOI to the stopped camera -> destroy -> create, so
        the frame grabber latches the new size at open -> check camera ==
        grabber. The old order (re-open, then write) left the grabber at the
        previous size: frames of the wrong geometry, which made the change
        look as if it had not happened until Apply was pressed a second time,
        and camera frames larger than the grabber's buffers - followed by
        fatal PCIe machine checks. Camera settings stay as they are.

        On any failure the camera is left stopped and released and the UI
        disconnected, with an error; nothing is started unverified.

        One change at a time: the AOI controls stay disabled (and further
        requests are ignored) until AOI_COOLDOWN_S after it finished.

        Args:
            width (int): New Width.
            height (int): New Height.
            offset_x (int | None): New OffsetX, or None to leave it unchanged.
            offset_y (int | None): New OffsetY, or None to leave it unchanged.
        """
        if self._aoi_busy:
            logging.info("AOI change ignored: the previous one has not finished yet")
            return
        if self._harvester_cap() is None or self.is_recording:
            return
        requested = (width, height, offset_x, offset_y)
        was_live = self.is_running
        self._aoi_busy = True
        self._update_aoi_controls()
        try:
            error = None
            with self._dropping_queued_input(), self._camera_controls_held():
                try:
                    self.videothread.change_aoi(requested)
                except Exception as e:
                    error = e
            if error is not None:
                self._abort_aoi_change(error)
                return
            # The worker is stopped and the new camera not started yet.
            self._show_paused()
            ia = self._harvester_cap()
            # Before the restart: the first frames are delivered as soon as
            # the event loop runs, and must find _autorange_shape set.
            shape = self._finish_aoi_change(ia)
            try:
                self.setup_settings(push=False)  # the frame rate range follows the AOI
            except Exception as e:
                logging.warning(f"Could not refresh the frame rate range: {e}")
            if was_live:
                self.start_video()
                if self.is_running:
                    logging.info(f"AOI after restart: {cam.describe_aoi_state(ia)}")
                    if shape is not None:
                        self._watch_first_aoi_frame(shape)
        finally:
            cam.sync_log()
            self._aoi_cooldown.start()  # -> _end_aoi_cooldown

    def _abort_aoi_change(self, error: Exception) -> None:
        """Report a failed AOI change and show the camera as disconnected.

        VideoThread.change_aoi has left the camera stopped and released (or,
        for a stuck worker, untouched); disconnect_video drops the worker.
        """
        logging.error(f"AOI change failed: {error}", exc_info=error)
        if isinstance(error, WorkerStuck):
            message = (
                "The camera driver did not return, so the image size was not "
                "changed. The camera is disconnected; connect again once it has "
                "been released (see the status bar)."
            )
        else:
            message = (
                f"Changing the image size failed:\n\n{error}\n\nThe camera has "
                f"been stopped and disconnected; connect again to continue."
            )
        self.disconnect_video()
        QtWidgets.QMessageBox.critical(self, "Image size not applied", message)
        self.statusBar().showMessage(
            "Image size not applied: the camera has been stopped and disconnected.", 10000
        )

    def _finish_aoi_change(self, ia: cam.ImageAcquirer) -> tuple[int, int] | None:
        """Sync the UI to the AOI the re-opened camera reports and persist it.

        Returns:
            tuple[int, int] | None: The new (height, width), None if the AOI
            could not be read back.
        """
        try:
            limits, (w, h, ox, oy) = cam.read_aoi(ia)
        except Exception as e:
            logging.warning(f"Cannot read the camera AOI back: {e}")
            self.statusBar().showMessage(f"Cannot read the camera AOI back: {e}", 10000)
            return None
        ox = ox if limits.x.has_offset else None
        oy = oy if limits.y.has_offset else None
        self._show_aoi((w, h, ox or 0, oy or 0))
        self._autorange_shape = (h, w)
        resolution = {"width": w, "height": h, "offset_x": ox, "offset_y": oy}
        try:
            cam.save_resolution_config(cam.camera_config_key(ia), resolution)
        except OSError as e:
            logging.warning(f"Could not save the resolution: {e}")
            QtWidgets.QMessageBox.warning(
                self,
                "Resolution not saved",
                f"The image size was applied but could not be saved for the next "
                f"connect:\n\n{e}",
            )
        where = "" if ox is None and oy is None else f" at offset ({ox}, {oy})"
        logging.info(f"Resolution set to {w}x{h}{where}")
        self.statusBar().showMessage(f"Image size {w} × {h} px{where}", 10000)
        return h, w

    def _watch_first_aoi_frame(self, shape: tuple[int, int]) -> None:
        """Warn once if no frame of *shape* arrives within AOI_FIRST_FRAME_S."""
        self._aoi_watch += 1
        token = self._aoi_watch
        self._aoi_started_at = time.monotonic()
        QtCore.QTimer.singleShot(
            int(AOI_FIRST_FRAME_S * 1000), lambda: self._check_first_aoi_frame(token, shape)
        )

    def _check_first_aoi_frame(self, token: int, shape: tuple[int, int]) -> None:
        if token != self._aoi_watch or not self.is_running or self._autorange_shape != shape:
            return  # superseded, paused, or the frame has arrived
        message = (
            f"No {shape[1]} × {shape[0]} frame within {AOI_FIRST_FRAME_S:g} s of the "
            f"image size change. Pause/Start, or Disconnect + Connect, to retry."
        )
        ia = self._harvester_cap()
        state = cam.describe_aoi_state(ia) if ia is not None else "no camera"
        logging.warning(f"{message} Camera state: {state}")
        self.statusBar().showMessage(message)

    def _end_aoi_cooldown(self) -> None:
        self._aoi_busy = False
        self._update_aoi_controls()

    def _harvester_cap(self) -> cam.ImageAcquirer | None:
        """The connected Harvester camera, or None (OpenCV/random/disconnected)."""
        cap = self.videothread.cap if self.videothread else None
        return cap if isinstance(cap, cam.ImageAcquirer) else None

    def _roi_allowed(self) -> bool:
        """Whether the ROI tool may be used: a Harvester camera is live."""
        return self._aoi_allowed() and self.is_running

    def _aoi_allowed(self) -> bool:
        """Whether an AOI change may start: a Harvester camera, idle, not recording."""
        return self._harvester_cap() is not None and not self.is_recording and not self._aoi_busy

    def _update_aoi_controls(self) -> None:
        """Enable the AOI controls only while allowed; leave ROI mode otherwise."""
        allowed = self._roi_allowed()
        if not allowed and self.ui.actionSelect_ROI.isChecked():
            self.ui.actionSelect_ROI.setChecked(False)  # -> on_roi_toggled(False)
        self.ui.actionSelect_ROI.setEnabled(allowed)
        for action in (self.ui.actionImage_size, self.ui.actionFull_sensor):
            action.setEnabled(self._aoi_allowed())

    def on_roi_toggled(self, checked: bool) -> None:
        """Enter or leave ROI mode, in which a left drag selects the camera AOI."""
        view = self.Image.getView()
        if checked:
            try:
                if not self._roi_allowed():
                    raise RuntimeError("the ROI tool needs a live Harvester camera")
                self._roi_aoi = cam.read_aoi(self._harvester_cap())
            except Exception as e:
                logging.warning(f"Cannot select an ROI: {e}")
                self.statusBar().showMessage(f"Cannot select an ROI: {e}", 10000)
                self.ui.actionSelect_ROI.setChecked(False)
                return
            view.setMouseEnabled(False, False)  # no pan/zoom while selecting
            self._roi_overlay.setVisible(True)
            self._roi_escape.setEnabled(True)
            self.statusBar().showMessage(ROI_HINT)
        else:
            self._roi_overlay.cancel()
            self._roi_overlay.setVisible(False)
            self._roi_escape.setEnabled(False)
            view.setMouseEnabled(True, True)
            self._roi_aoi = None
            self.statusBar().clearMessage()

    def _live_frame_shape(self) -> tuple[int, int] | None:
        """(height, width) of the live frame shown, None for a recording or nothing.

        update_image shows frame.T: in pyqtgraph's column-major order axis 0
        of the displayed array is x, so x is the frame's column and y its row.
        """
        image = self.Image.image
        if image is None or image.ndim != 2:
            return None
        width, height = image.shape
        return height, width

    def _describe_roi_box(self, box: tuple[float, float, float, float]) -> str:
        """Label shown while dragging: the box size and the AOI it becomes."""
        text = f"{abs(box[2] - box[0]):.0f} × {abs(box[3] - box[1]):.0f} px"
        shape = self._live_frame_shape()
        if self._roi_aoi is None or shape is None:
            return text
        limits, (width, height, offset_x, offset_y) = self._roi_aoi
        if shape != (height, width):
            return text
        w, h, _, _ = cam.roi_to_sensor_aoi(box, shape, (offset_x, offset_y), limits)
        return f"{text} → AOI {w} × {h}"

    def on_roi_box(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Apply the box dragged in ROI mode as the camera AOI.

        Args:
            x0, y0, x1, y1 (float): The box corners in pixels of the displayed
                frame (x = column, y = row), in drag order.
        """
        if not self.ui.actionSelect_ROI.isChecked():
            return
        shape = self._live_frame_shape()
        if not self._roi_allowed() or shape is None:
            self.ui.actionSelect_ROI.setChecked(False)
            return
        if abs(x1 - x0) < 2 or abs(y1 - y0) < 2:
            # A click, not a box: keep the AOI and stay in ROI mode.
            self.statusBar().showMessage("Drag a larger box; Esc cancels.", 10000)
            return
        try:
            limits, (width, height, offset_x, offset_y) = cam.read_aoi(self._harvester_cap())
        except Exception as e:
            logging.warning(f"Cannot read the camera AOI: {e}")
            self.statusBar().showMessage(f"Cannot read the camera AOI: {e}", 10000)
            self.ui.actionSelect_ROI.setChecked(False)
            return
        if shape != (height, width):
            # The offsets describe the camera's AOI, not the frame on screen.
            self.statusBar().showMessage(
                "The live view has not caught up with the camera's image size yet; "
                "drag again.",
                10000,
            )
            return
        aoi = cam.roi_to_sensor_aoi((x0, y0, x1, y1), shape, (offset_x, offset_y), limits)
        logging.info(
            f"ROI ({x0:.1f}, {y0:.1f})-({x1:.1f}, {y1:.1f}) on {width}x{height} "
            f"at ({offset_x}, {offset_y}) -> AOI {aoi}"
        )
        self.ui.actionSelect_ROI.setChecked(False)
        self._apply_aoi(*aoi)

    def on_full_sensor(self) -> None:
        """Read out the whole sensor again: WidthMax x HeightMax at offset 0."""
        ia = self._harvester_cap()
        if ia is None:
            logging.debug("Full sensor requires a Harvester camera")
            return
        try:
            limits, _ = cam.read_aoi(ia)
        except Exception as e:
            logging.warning(f"Cannot read the camera AOI: {e}")
            QtWidgets.QMessageBox.warning(
                self, "Full sensor", f"The camera AOI could not be read:\n\n{e}"
            )
            return
        self._apply_aoi(*cam.full_sensor_aoi(limits))

    def on_settings_pressed(self) -> None:
        logging.debug("Settings pressed")
        self.ui.settings_window.show()

    def open_file(self) -> None:
        """Open a file dialog to load a recording from an h5 file."""
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open File", "", "HDF5 Files (*.h5 *.hdf5);;All Files (*)"
        )
        if not filename:
            return  # cancelled: leave the live view and the current recording alone
        if self.videothread:
            self.pause_video()
        try:
            # Whatever the filter said: an .h5 picked under "All Files" was
            # silently not loaded before. A file that is not a recording fails
            # here, with a message instead of a traceback on stderr.
            recording, metadata = importexport.load_frames_from_h5(
                filename, progressbar=self.ui.progressBar
            )
        except Exception as e:
            logging.exception(f"Could not open {filename}")
            QtWidgets.QMessageBox.critical(
                self, "Could not open", f"{filename} could not be opened:\n\n{e}"
            )
            return
        self._release_display()
        self.recording = recording
        self.metadata = metadata
        self.recording_id = metadata.get("recording_id")
        self.recording_timestamp = metadata.get("timestamp")
        # The file's own metadata goes with it, unchanged, when it is saved
        # again, instead of the connected camera's attributes and the last
        # recording's timestamps.
        self.recording_metadata = {
            k: v for k, v in metadata.items() if k not in ("recording_id", "timestamp")
        }
        self.update_image(self.recording)
        self.filename = filename
        self.ui.pb_save.setDisabled(False)
        self._size_shows_recording = True
        self._refresh_disk_estimate()

    def find_cti_dialog(self) -> None:
        """Open a dialog to find the GenTL Producer file."""
        if self.videothread is not None:
            # populate_video_sources() below would reset the producer the
            # connected camera runs through; say so before opening the dialog.
            QtWidgets.QMessageBox.information(
                self,
                "Camera connected",
                "Disconnect the current camera before adding a GenTL producer.",
            )
            return
        if has_stuck_workers():
            QtWidgets.QMessageBox.information(
                self,
                "Camera busy",
                "The previous camera has not been released yet. Try again once "
                "it has (see the status bar).",
            )
            return
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select GenTL Producer", "", "GenTL Producer (*.cti)"
        )
        if not filename or filename in self.ctis:
            # Nothing new to load. A rescan reloads every producer and
            # re-enumerates every interface, so do not run one for nothing.
            return
        self.ctis.append(filename)
        self.populate_video_sources()

    def on_histogram_checked(self) -> None:
        state = self.ui.cb_histogram.isChecked()
        self.ui.ImageView.getHistogramWidget().setHidden(not state)

    def save_current_frame(self) -> None:
        item = self.Image.getImageItem()
        if item.image is None:
            return
        # Capture the frame shown when the button was pressed; live view keeps
        # replacing it while the dialog is open.
        item.render()
        if item.qimage is None:
            return
        snapshot = item.qimage.copy()
        filename, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Image", "", "Image (*.png);;Image (*.jpg)"
        )
        if not filename:
            return
        # The old suffix logic appended both extensions, so 'x.png' was written
        # as a JPEG named 'x.png.jpg'.
        if Path(filename).suffix.lower() not in (".png", ".jpg", ".jpeg"):
            filename += ".jpg" if "jpg" in selected_filter else ".png"
        if not snapshot.save(filename):
            QtWidgets.QMessageBox.critical(
                self, "Saving failed", f"The frame could not be saved to {filename}."
            )

    def on_play_clicked(self) -> None:
        self.Image.togglePause()
        pb = self.ui.pb_play
        if pb.text() == "Play":
            pb.setText("Pause")
        else:
            pb.setText("Play")


def configure_logging(verbose: int = 0, log_file: str = "harvesters_pg.log") -> None:
    """Send logs to the console and to *log_file*.

    This used to live in the ``if __name__ == "__main__"`` block, so the
    installed ``harvesters_pg`` console script - which calls main() directly -
    ran with no logging configured at all and wrote an empty log file. Every
    warning about a stuck worker, a leaked camera handle or a fetch timeout
    was silently discarded, which is exactly the evidence needed to diagnose a
    freeze. It is set up in main() now, so both entry points get it.

    The thread name is in the format on purpose: when the app hangs, the last
    line tells you whether the GUI thread or the capture worker got there last.
    FileHandler flushes on every record, which survives an app freeze but not
    a machine check: that resets the PC with the page cache unwritten (the
    whole log of a crashed session was lost). cam.sync_log() therefore
    fsyncs this file after every camera stop/teardown step, AOI change and
    start check.
    A crash inside a GenTL producer (SIGSEGV) leaves no Python traceback at
    all, so faulthandler dumps every thread's stack into the same log first.
    """
    level = {0: logging.WARNING, 1: logging.INFO}.get(verbose, logging.DEBUG)
    fmt = "%(asctime)s - %(levelname)s - [%(threadName)s] %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)
    try:
        handler = logging.FileHandler(log_file)
    except OSError as e:
        # e.g. started from a read-only working directory: run without a file
        # instead of not starting at all.
        logging.warning(f"Cannot write the log file {log_file!r} ({e}); logging to the console only")
        faulthandler.enable(all_threads=True)
        return
    handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    logging.getLogger().addHandler(handler)
    faulthandler.enable(file=handler.stream, all_threads=True)
    logging.info(f"Logging to {Path(log_file).resolve()} at level {logging.getLevelName(level)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    # Add argument to set the log level by using -v or -vv or -vvv
    parser.add_argument(
        "-v",
        "--verbose",
        help="increase output verbosity",
        action="count",
        default=0,
    )
    parser.add_argument(
        "--log-file",
        default="harvesters_pg.log",
        help="where to write the log (default: harvesters_pg.log in the working directory)",
    )
    args = parser.parse_args()
    configure_logging(args.verbose, args.log_file)

    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
