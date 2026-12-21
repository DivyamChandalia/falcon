"""Keyboard-first nvitop/htop-inspired Textual interface for Falcon Jobs."""

from __future__ import annotations

import copy
import json
import shlex
import shutil
import subprocess
import textwrap
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from statistics import mean
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Set, Tuple

from rich import box
from rich.align import Align
from rich.cells import cell_len
from rich.console import Group
from rich.control import Control
from rich.panel import Panel
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual import events
from textual._compositor import ChopsUpdate
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.geometry import NULL_OFFSET, Offset, Region, Size
from textual.layout import ArrangeResult, Layout, WidgetPlacement
from textual.layouts.vertical import VerticalLayout
from textual.message import Message
from textual.screen import ModalScreen
from textual.selection import Selection
from textual.strip import Strip
from textual.widgets import Button, Input, RichLog, Static

from .agent_presence import connected_jobs
from .dashboard import (
    KUBERNETES_USAGE_SECONDS,
    JobEvent,
    JobUsage,
    PodAttempt,
    _metric_color,
    _percent,
    _short_cpu,
    _short_memory,
    _timestamp,
)
from .dashboard_logs import DashboardLogManager, LogSnapshot
from .dashboard_terminal import (
    TERMINAL_SCROLLBACK_LINES,
    DashboardTerminal,
    TerminalSession,
    exec_command,
)
from .output_search import highlight_strip
from .output_search import matches as output_matches
from .planning import GPU_MODEL_DISPLAY_ORDER, canonical_gpu
from .theme import (
    BACKGROUND,
    BORDER,
    CYAN,
    CYAN_2,
    GRAY,
    GREEN,
    MINIMUM_HEIGHT,
    MINIMUM_WIDTH,
    MUTED,
    PALETTE,
    RED,
    WHITE,
    YELLOW,
    configure_color,
)


class InventoryChanged(Message):
    """Coalesced wakeup from the namespace watch thread."""


AGENT_PRESENCE_REFRESH_SECONDS = 1.0
SPINNER_FRAMES = "◴◷◶◵"
SPINNER_STYLE = Style(meta={"falcon_animation": "spinner"})
CLOCK_STYLE = Style(meta={"falcon_animation": "clock"})


class AgentPresenceChanged(Message):
    """Local wait leases changed independently of Kubernetes inventory."""

    def __init__(self, uids: Set[str]) -> None:
        super().__init__()
        self.uids = uids


def _restart_job_manifest(job: Dict, new_name: str, namespace: str) -> Dict:
    """Create a portable manifest for rerunning an existing Kubernetes Job."""
    metadata = job.get("metadata", {})
    labels = copy.deepcopy(metadata.get("labels") or {})
    annotations = copy.deepcopy(metadata.get("annotations") or {})
    controller_labels = {
        "controller-uid", "batch.kubernetes.io/controller-uid",
        "job-name", "batch.kubernetes.io/job-name",
    }
    for key in controller_labels:
        labels.pop(key, None)
    annotations.pop("kubectl.kubernetes.io/last-applied-configuration", None)

    spec = copy.deepcopy(job.get("spec") or {})
    spec.pop("selector", None)
    spec.pop("manualSelector", None)
    template_metadata = spec.setdefault("template", {}).setdefault("metadata", {})
    template_labels = copy.deepcopy(template_metadata.get("labels") or {})
    template_annotations = copy.deepcopy(template_metadata.get("annotations") or {})
    for key in controller_labels:
        template_labels.pop(key, None)
    template_metadata.clear()
    if template_labels:
        template_metadata["labels"] = template_labels
    if template_annotations:
        template_metadata["annotations"] = template_annotations

    new_metadata = {"name": new_name, "namespace": namespace}
    if labels:
        new_metadata["labels"] = labels
    if annotations:
        new_metadata["annotations"] = annotations
    return {
        "apiVersion": job.get("apiVersion", "batch/v1"),
        "kind": "Job",
        "metadata": new_metadata,
        "spec": spec,
    }


@dataclass
class ViewState:
    cursor_job_uid: str = ""
    marked_job_uids: Set[str] = field(default_factory=set)
    focused_pane: str = "jobs"
    expanded_pane: Optional[str] = None
    jobs_scroll_offset: int = 0
    resource_scroll_offset: int = 0
    events_scroll_offset: int = 0
    events_auto_follow: bool = True
    search_query: str = ""
    filters: Dict[str, str] = field(default_factory=lambda: {
        "status": "All", "pod": "All", "node": "All", "gpu": "All", "marked": "All",
    })
    sort_field: str = "Age"
    sort_direction: str = "desc"
    resource_zoom: int = 1
    resource_range_samples: int = 60
    kill_dialog: Dict = field(default_factory=lambda: {
        "isOpen": False, "targets": [], "action": "job", "confirmationStage": 0,
    })
    last_successful_refresh: float = 0.0
    loading_states: Dict[str, bool] = field(default_factory=dict)
    gpu_availability: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    hidden_panes: Set[str] = field(default_factory=set)
    selected_section: str = "logs"
    selected_attempt_index: int = -1
    logs_collapsed: bool = False
    # Keep the live log viewport pinned to the newest output until the user
    # deliberately scrolls up.  This is separate from the selected section so
    # refreshing the selected Job preserves tail-follow behaviour.
    logs_auto_follow: bool = True


@dataclass
class MetricPoint:
    timestamp: float
    gpu: Optional[float]
    vram: Optional[float]
    cpu: Optional[float]
    ram: Optional[float]
    # Retain the denominator used for each percentage. Live Job fields drop
    # to zero when a Pod exits, but history must continue to show the absolute
    # value that belonged to the selected sample.
    gpu_capacity: float = 0.0
    vram_capacity: float = 0.0
    cpu_capacity: float = 0.0
    ram_capacity: float = 0.0


def _truncate(value: str, width: int) -> str:
    if width <= 0:
        return ""
    return value if len(value) <= width else value[: max(1, width - 1)] + "…"


MAX_DISPLAY_LOG_LINE_CHARS = 4096
SELECTION_EDGE_SCROLL_ZONE = 1
SELECTION_EDGE_SCROLL_INTERVAL = 0.05
# Textual's default is 0.5 seconds. A shorter chain window keeps two
# deliberate clicks from being interpreted as a double-click too easily.
CLICK_CHAIN_TIME_THRESHOLD = 0.35

WIDE_LAYOUT_MIN_WIDTH = 160
WIDE_LAYOUT_MIN_HEIGHT = 30
RESOURCE_PANE_HEIGHT = 6

# Dashboard Jobs columns are intentionally fixed. These widths cover the
# longest labels Falcon renders for each field while leaving the flexible NAME
# column to absorb the remaining pane width.
# Rich applies the shared one-cell horizontal padding outside the declared
# width. Reserve those cells so the four-character header and the ``>[ ]``
# selected/mark indicator are both rendered in full.
JOBS_MARK_WIDTH = 6
JOBS_STATUS_WIDTH = 15  # ``● Eviction risk``
JOBS_ACTIVE_POD_WIDTH = 13  # Keep the fixed column wide enough for pod states.
JOBS_NODE_WIDTH = 12
JOBS_GPU_WIDTH = 9  # ``pro6000x2``
JOBS_RESTARTS_WIDTH = 8
JOBS_COMPLETIONS_WIDTH = 11
JOBS_AGE_WIDTH = 4


def _display_log_line(value: str) -> str:
    """Keep pathological single-line output from dominating Rich layout."""

    return _truncate(value, MAX_DISPLAY_LOG_LINE_CHARS)


NO_ACTIVE_POD = "—"


def _active_pod_state_display(value: str) -> str:
    """Use a compact marker when a Job has no current Pod attempt."""

    state = str(value or "").strip()
    return NO_ACTIVE_POD if not state or state.casefold() == "no active pod" else state


class DashboardBodyLayout(Layout):
    """Arrange Dashboard panes as a stack or two independent columns."""

    name = "falcon-dashboard-body"

    def __init__(self) -> None:
        self._vertical = VerticalLayout()

    def arrange(
        self,
        parent,
        children,
        size: Size,
        greedy: bool = True,
    ) -> ArrangeResult:
        if not getattr(parent.app, "_wide_layout", False):
            return self._vertical.arrange(parent, children, size, greedy)

        parent.pre_layout(self)
        by_id = {child.id: child for child in children if child.id}
        if not by_id or size.width <= 0 or size.height <= 0:
            return []

        left_ids = [pane_id for pane_id in ("jobs-pane", "events-pane") if pane_id in by_id]
        right_ids = [pane_id for pane_id in ("selected-pane", "resources-pane") if pane_id in by_id]
        if left_ids and right_ids:
            left_width = size.width // 2
            right_x = left_width
            right_width = size.width - left_width
        else:
            left_width = size.width if left_ids else 0
            right_x = 0 if not left_ids else left_width
            right_width = size.width if right_ids else 0

        placements: list[WidgetPlacement] = []

        def place(pane_id: str, x: int, y: int, width: int, height: int) -> None:
            if width <= 0 or height <= 0:
                return
            widget = by_id[pane_id]
            styles = widget.styles
            placements.append(
                WidgetPlacement(
                    Region(x, y, width, height),
                    NULL_OFFSET,
                    styles.margin,
                    widget,
                    len(placements),
                    False,
                    styles.overlay == "screen",
                    styles.position == "absolute",
                )
            )

        if left_ids:
            if len(left_ids) == 2:
                jobs_height = (size.height + 1) // 2
                place("jobs-pane", 0, 0, left_width, jobs_height)
                place(
                    "events-pane",
                    0,
                    jobs_height,
                    left_width,
                    size.height - jobs_height,
                )
            else:
                place(left_ids[0], 0, 0, left_width, size.height)

        if right_ids:
            if len(right_ids) == 2:
                resource_height = min(RESOURCE_PANE_HEIGHT, size.height)
                selected_height = size.height - resource_height
                place("selected-pane", right_x, 0, right_width, selected_height)
                place(
                    "resources-pane",
                    right_x,
                    selected_height,
                    right_width,
                    resource_height,
                )
            else:
                place(right_ids[0], right_x, 0, right_width, size.height)

        return placements


class DashboardBody(Container):
    """Container whose layout switches between stack and split modes."""

    def __init__(self, *children, **kwargs) -> None:
        super().__init__(*children, **kwargs)
        self._default_layout = DashboardBodyLayout()

    @property
    def layout(self) -> Layout:
        # Container's default CSS requests a vertical layout. This body owns
        # the responsive layout, so always return the dedicated dispatcher.
        return self._default_layout


def _spark(values: List[Optional[float]], width: int = 12) -> str:
    blocks = "▁▂▃▄▅▆▇█"
    usable = [value for value in values[-width:] if value is not None]
    if not usable:
        return "—"
    rendered = []
    for value in values[-width:]:
        if value is None:
            rendered.append("·")
        else:
            rendered.append(blocks[min(7, max(0, round(value / 100 * 7)))])
    return "".join(rendered)


def _scaled_history(
    values: List[Optional[float]], width: int = 12, height: int = 3,
    samples_per_bar: int = 1, sample_period: int = 1,
    color: Optional[str] = None,
) -> Text:
    """Render bottom-aligned history with an exact metric-sample scale."""
    partials = "▁▂▃▄▅▆▇"
    if not values or not any(value is not None for value in values):
        return Text("No metrics", style=MUTED, no_wrap=True, overflow="crop")
    width = max(1, width)
    height = max(1, height)
    samples_per_bar = max(1, samples_per_bar)
    sample_period = max(1, sample_period)
    source = values[-width * samples_per_bar:]
    # CPU/RAM values are cached between kubectl-top refreshes. Collapse each
    # native polling interval to one value, then expand it across the seconds
    # for which that sample is valid. At 100%, a five-second CPU sample is
    # therefore a five-column plateau rather than five pretend samples.
    timeline: List[Optional[float]] = []
    for start in range(0, len(source), sample_period):
        chunk = source[start:start + sample_period]
        valid = [value for value in chunk if value is not None]
        native = mean(valid) if valid else None
        timeline.extend([native] * len(chunk))
    grouped: List[Optional[float]] = []
    for start in range(0, len(timeline), samples_per_bar):
        valid = [value for value in timeline[start:start + samples_per_bar] if value is not None]
        grouped.append(mean(valid) if valid else None)
    empty = object()
    sampled: List[object] = list(grouped[-width:])
    # Keep newest history anchored to the right edge during warm-up while
    # preserving exactly one bar per sample/group.
    sampled = [empty] * (width - len(sampled)) + sampled
    # Width calculations are based on the terminal, while Rich ultimately
    # owns the exact nested table-cell width. Never let a one-column rounding
    # difference turn the final GPU blocks into an extra visual row.
    text = Text(no_wrap=True, overflow="crop")
    for level in reversed(range(height)):
        for value in sampled:
            if value is empty:
                text.append(" ")
                continue
            if value is None:
                text.append("·" if level == 0 else " ", style=MUTED)
                continue
            numeric = float(value)
            scaled = max(0.125, min(100.0, numeric) / 100 * height)
            full, fraction = int(scaled), scaled - int(scaled)
            if level < full:
                text.append("█", style=color or _metric_color(numeric))
            elif level == full and fraction > 0:
                index = min(6, max(0, round(fraction * 7) - 1))
                text.append(partials[index], style=color or _metric_color(numeric))
            else:
                text.append(" ")
        if level:
            text.append("\n")
    return text


class _ResourceHistoryChart:
    """Mutable chart cell used by the expanded resource inspector.

    The surrounding metric panel is deliberately kept stable while the user
    browses history. Only this renderable's values change on each horizontal
    history movement.
    """

    def __init__(
        self,
        values: List[Optional[float]],
        width: int,
        height: int,
        zoom: int,
        sample_period: int,
        color: Optional[str],
    ) -> None:
        self.values = values
        self.width = width
        self.height = height
        self.zoom = zoom
        self.sample_period = sample_period
        self.color = color

    def update(
        self,
        values: List[Optional[float]],
        zoom: int,
        color: Optional[str],
    ) -> None:
        self.values = values
        self.zoom = zoom
        self.color = color

    def __rich_console__(self, console, options):
        yield _scaled_history(
            self.values,
            self.width,
            self.height,
            self.zoom,
            self.sample_period,
            self.color,
        )


def _status_style(status: str) -> Tuple[str, str]:
    lowered = status.lower()
    if lowered == "running":
        return ("●", PALETTE.accent_soft)
    if lowered == "succeeded":
        return ("✓", PALETTE.success)
    if lowered in {"failed", "unknown"}:
        return ("✕", PALETTE.danger)
    if lowered in {"queued", "pending"}:
        return ("●", PALETTE.text)
    return ("●", PALETTE.warning)


def _job_status_display(row: JobUsage, spinner: int = 0) -> Tuple[str, str, str]:
    """Return icon, label, and color for the Jobs-table status cell."""
    if row.agent_managed:
        state = row.agent_state.strip().lower()
        status = row.status.strip().lower()
        if status in {"failed", "unknown"}:
            return "✕", row.status, PALETTE.danger
        if state == "fixing" and status not in {"running", "succeeded"}:
            return "↻", "Fixing", PALETTE.warning
        if status in {"succeeded", "completed"}:
            return "✓", row.status, PALETTE.success
        if state == "connected":
            if row.at_risk:
                return SPINNER_FRAMES[spinner % 4], "Eviction risk", PALETTE.warning
            return SPINNER_FRAMES[spinner % 4], row.status, _status_style(row.status)[1]
    if row.at_risk:
        return "●", "Eviction risk", PALETTE.warning
    icon, color = _status_style(row.status)
    return icon, row.status, color


def _gpu_display(gpu_type: str, count: int) -> str:
    if count <= 0:
        return "-"
    normalized = gpu_type.strip().replace(" ", "").lower()
    return f"{normalized}x{count}"


def _event_style(event: JobEvent) -> str:
    failure = {"failed", "backoff", "unhealthy", "evicted", "oomkilled", "failedscheduling"}
    if event.reason.lower() in failure:
        return RED
    return YELLOW if event.event_type.lower() == "warning" else GREEN


def _status_text(value: str, color: str) -> Text:
    text = Text(value, style=color)
    if value and value[0] in SPINNER_FRAMES:
        text.stylize(SPINNER_STYLE, 0, 1)
    return text


class AnimatedContent(Static):
    """Patch marked cells without rebuilding the surrounding Rich content."""

    def __init__(self, *args, **kwargs):
        self._animation_lines: dict[int, tuple[Strip, list[tuple[int, Segment, str]]]] = {}
        self._animation_size = None
        self._animation_values: dict[str, str] = {}
        super().__init__(*args, **kwargs)

    def refresh(self, *regions, **kwargs):
        self._animation_lines.clear()
        return super().refresh(*regions, **kwargs)

    def update(self, content="", *, layout: bool = True) -> None:
        self._animation_values.clear()
        super().update(content, layout=layout)

    def animate_cells(self, **values: str) -> bool:
        if not self.display or self.size != self._animation_size:
            return False
        regions = []
        for y, (_, cells) in self._animation_lines.items():
            for x, segment, key in cells:
                value = values.get(key)
                if (
                    value is not None
                    and cell_len(value) == segment.cell_length
                    and value != self._animation_values.get(key, segment.text)
                ):
                    regions.append(Region(x, y, segment.cell_length, 1))
        self._animation_values.update(values)
        if regions:
            # Bypass our cache invalidation: the base strips are unchanged.
            super().refresh(*regions)
        return bool(regions)

    def render_line(self, y: int) -> Strip:
        if self.size != self._animation_size:
            self._animation_lines.clear()
            self._animation_size = self.size
        cached = self._animation_lines.get(y)
        if cached is None:
            line = super().render_line(y)
            cells = []
            x = 0
            for segment in line:
                key = segment.style.meta.get("falcon_animation") if segment.style else None
                if key:
                    cells.append((x, segment, key))
                x += segment.cell_length
            cached = (line, cells)
            self._animation_lines[y] = cached
        line, cells = cached
        if not cells or not self._animation_values:
            return line
        strips = []
        start = 0
        for x, segment, key in cells:
            value = self._animation_values.get(key, segment.text)
            length = segment.cell_length
            if cell_len(value) != length:
                continue
            strips.append(line.crop(start, x))
            strips.append(Strip([Segment(value, segment.style)], length))
            start = x + length
        strips.append(line.crop(start))
        return Strip.join(strips)


class _AnimationUpdate(ChopsUpdate):
    """Keep Textual's partial terminal writes within their dirty spans."""

    def render_segments(self, console) -> str:
        output = []
        for y, left, right in self.spans:
            for end, (x, strip) in zip(self.chop_ends[y], self.chops[y].items()):
                start = max(x, left)
                stop = min(end, right)
                if strip is not None and start < stop:
                    output.append(Control.move_to(start, y).segment.text)
                    output.append(strip.crop(start - x, stop - x).render(console))
        return "".join(output)


class DashboardPaneContent(AnimatedContent):
    def __init__(self, content="", *args, **kwargs):
        self._natural_content = content
        self._natural_height_cache: Optional[Tuple[int, int]] = None
        super().__init__(content, *args, **kwargs)

    def update(self, content="", *, layout: bool = True) -> None:
        self._natural_content = content
        if layout:
            self._natural_height_cache = None
        super().update(content, layout=layout)

    def get_content_height(self, container, viewport, width: int) -> int:
        cached = self._natural_height_cache
        if cached is not None and cached[0] == width:
            return cached[1]
        options = self.app.console.options.update(
            width=max(1, width), height=None
        )
        options.max_height = None
        height = len(
            self.app.console.render_lines(
                self._natural_content,
                options,
                pad=True,
            )
        )
        self._natural_height_cache = (width, height)
        return height


class SelectedJobScroll(RichLog):
    """A virtualized log viewport that owns its mouse wheel and focus."""

    can_focus = True
    ALLOW_SELECT = True
    # Let FalconDashboard's context-aware bindings (Home/End, page movement,
    # and the Pod arrows) handle keys instead of VerticalScroll's generic
    # bindings, which would bypass the selected-section state.
    BINDINGS = []
    search_query = ""
    search_match = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(
            *args,
            max_lines=None,
            min_width=1,
            wrap=True,
            highlight=False,
            markup=False,
            auto_scroll=False,
            **kwargs,
        )
        self._source_key = ""
        self._source_lines: Tuple[str, ...] = ()
        self._source_line_heights: List[int] = []
        self._render_width = 0
        self._rewrap_pending = False
        self._manual_selection: Optional[Selection] = None
        self._manual_drag_start: Optional[Offset] = None
        self._selection_pointer: Optional[Offset] = None
        self._selection_scroll_direction = 0
        self._selection_scroll_timer: Optional[Any] = None

    @staticmethod
    def _overlap(old: Tuple[str, ...], new: Tuple[str, ...]) -> int:
        """Return the longest retained suffix/prefix shared by two snapshots."""

        for count in range(min(len(old), len(new)), 0, -1):
            if old[-count:] == new[:count]:
                return count
        return 0

    @staticmethod
    def _common_prefix(old: Tuple[str, ...], new: Tuple[str, ...]) -> int:
        """Return the unchanged prefix shared by two snapshots."""

        count = 0
        for old_line, new_line in zip(old, new):
            if old_line != new_line:
                break
            count += 1
        return count

    def replace_content(
        self,
        source_key: str,
        lines: Tuple[str, ...],
        *,
        follow: bool,
    ) -> None:
        """Apply a bounded snapshot, appending only newly captured lines."""

        same_source = source_key == self._source_key
        previous = self._source_lines if same_source else ()
        if same_source and previous == lines:
            if follow:
                self.scroll_end(animate=False, force=True, immediate=False)
            return

        self._stop_selection_scroll()
        self._manual_selection = None
        self._manual_drag_start = None
        self._selection_pointer = None

        if not previous:
            super().clear()
            self._source_line_heights = []
            retained = 0
        else:
            overlap = self._overlap(previous, lines)
            prefix = self._common_prefix(previous, lines)
            if prefix >= overlap:
                retained = prefix
                self._replace_source_tail(
                    len(previous) - prefix,
                    lines[retained:],
                )
            else:
                self._discard_source_prefix(
                    len(previous) - overlap,
                    refresh=False,
                )
                retained = overlap
                for line in lines[retained:]:
                    self._write_source_line(line)
        if not previous:
            for line in lines:
                self._write_source_line(line)
        self._source_key = source_key
        self._source_lines = lines
        self._render_width = self.scrollable_content_region.width
        if follow:
            self.scroll_end(animate=False, force=True, immediate=False)
        self.refresh()

    def _write_source_line(self, line: str, *, record: bool = True) -> int:
        before = len(self.lines)
        self.write(
            _display_log_line(line),
            expand=True,
            shrink=True,
            scroll_end=False,
        )
        height = len(self.lines) - before
        if record:
            self._source_line_heights.append(height)
        return height

    def _replace_source_tail(
        self,
        removed_count: int,
        new_lines: Tuple[str, ...],
    ) -> None:
        """Replace the changed source tail without exposing an empty frame.

        A carriage-returning progress bar changes the final logical line on
        nearly every refresh.  Removing its old strips and then writing the
        new strips lets the renderer paint a blank tail between those steps.
        Render the new strips at the end first, then replace the old physical
        range in one list operation.  ``RichLog.write`` does not repaint while
        this synchronous method is running, so the next compositor pass sees
        only the completed replacement.
        """

        if (
            not self._size_known
            or len(self._source_line_heights) != len(self._source_lines)
            or any(height <= 0 for height in self._source_line_heights)
        ):
            self._discard_source_suffix(removed_count, refresh=False)
            for line in new_lines:
                self._write_source_line(line)
            return

        removed_height = sum(self._source_line_heights[-removed_count:]) if removed_count else 0
        old_start = len(self.lines) - removed_height
        rendered_start = len(self.lines)
        new_heights: List[int] = []
        for line in new_lines:
            new_heights.append(self._write_source_line(line, record=False))

        rendered = self.lines[rendered_start:]
        del self.lines[rendered_start:]
        self.lines[old_start:] = rendered
        if removed_count:
            del self._source_line_heights[-removed_count:]
        self._source_line_heights.extend(new_heights)
        self._line_cache.clear()
        self.virtual_size = Size(self._widest_line_width, len(self.lines))
        self.scroll_y = min(self.scroll_y, self.max_scroll_y)
        self.scroll_target_y = min(self.scroll_target_y, self.max_scroll_y)

    def _selection_text(self, selection: Selection) -> tuple[str, str]:
        """Return the text selected from the rendered log viewport.

        ``RichLog`` stores already-wrapped ``Strip`` objects, unlike Textual's
        ``Log`` widget which stores one unwrapped string per row.  Native
        selection coordinates therefore refer to the rendered rows in
        ``self.lines``.  Strip text also contains the padding added by
        ``expand=True``; remove that padding before handing it to Textual's
        normal selection extractor.
        """

        if not self.lines:
            return "", "\n"
        text = "\n".join(strip.text.rstrip(" ") for strip in self.lines)
        return selection.extract(text), "\n"

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        if self._manual_selection is not None:
            selection = self._manual_selection
        return self._selection_text(selection)

    def selection_for_copy(self) -> str | None:
        """Return the current native or fallback mouse selection."""

        selection = self._manual_selection
        if selection is None:
            selection = self.text_selection
        if selection is None:
            return None
        return self._selection_text(selection)[0]

    def selection_updated(self, selection: Selection | None) -> None:
        """Refresh selection highlighting without rebuilding the log."""

        if selection is None and self._manual_drag_start is None:
            self._manual_selection = None
        self._line_cache.clear()
        self.refresh()

    def _selection_offset(self, event: events.MouseEvent) -> Offset:
        """Translate a widget-relative mouse position to a log-cell offset."""

        return self._selection_offset_at(event.x, event.y)

    def _selection_offset_at(self, x: int, y: int) -> Offset:
        """Translate widget-relative coordinates to a log-cell offset."""

        scroll_x, scroll_y = self.scroll_offset
        content_offset = self.content_offset
        width = max(0, self.scrollable_content_region.width)
        height = max(0, len(self.lines) - 1)
        offset_x = max(0, min(width, x - content_offset.x + scroll_x))
        offset_y = max(0, min(height, y - content_offset.y + scroll_y))
        return Offset(offset_x, offset_y)

    def _set_manual_selection(self, selection_end: Offset) -> None:
        """Update the fallback selection endpoint during a drag."""

        if self._manual_drag_start is None:
            return
        if selection_end == self._manual_drag_start:
            self._manual_selection = None
        else:
            self._manual_selection = Selection.from_offsets(
                self._manual_drag_start,
                selection_end,
            )
        self._line_cache.clear()
        self.refresh()

    def _stop_selection_scroll(self) -> None:
        self._selection_scroll_direction = 0
        timer = self._selection_scroll_timer
        if timer is not None:
            timer.stop()
            self._selection_scroll_timer = None

    def _set_selection_scroll_direction(self, direction: int, pointer_y: int) -> None:
        """Start or stop edge scrolling for the active selection drag."""

        if self._manual_selection is None:
            self._stop_selection_scroll()
            return

        content_top = self.content_offset.y
        content_bottom = (
            content_top + self.scrollable_content_region.height - 1
        )
        if pointer_y <= content_top + SELECTION_EDGE_SCROLL_ZONE - 1:
            direction = -1
        elif pointer_y >= content_bottom - SELECTION_EDGE_SCROLL_ZONE + 1:
            direction = 1
        else:
            direction = 0

        if direction == 0:
            self._stop_selection_scroll()
            return
        if direction < 0 and self.scroll_y <= 0:
            self._stop_selection_scroll()
            return
        if direction > 0 and self.scroll_y >= self.max_scroll_y:
            self._stop_selection_scroll()
            return

        self._selection_scroll_direction = direction
        if self._selection_scroll_timer is None:
            self._selection_scroll_timer = self.set_interval(
                SELECTION_EDGE_SCROLL_INTERVAL,
                self._auto_scroll_selection,
                name="selected-logs-edge-scroll",
            )

    def _auto_scroll_selection(self) -> None:
        """Scroll and extend the selection while its pointer is at an edge."""

        pointer = self._selection_pointer
        direction = self._selection_scroll_direction
        if self._manual_drag_start is None or pointer is None or not direction:
            self._stop_selection_scroll()
            return

        previous_scroll_y = self.scroll_y
        self.scroll_relative(
            y=direction,
            animate=False,
            force=True,
            immediate=False,
        )
        if self.scroll_y == previous_scroll_y:
            self._stop_selection_scroll()
            return

        self._set_manual_selection(
            self._selection_offset_at(pointer.x, pointer.y)
        )
        self._set_selection_scroll_direction(direction, pointer.y)

    def _apply_selection_style(
        self,
        strip: Strip,
        selection: Selection,
        content_y: int,
        scroll_x: int,
    ) -> Strip:
        """Apply Textual's selection style to one visible rendered row."""

        span = selection.get_span(content_y)
        if span is None:
            return strip
        start, end = span
        start = max(0, start - scroll_x)
        if end == -1:
            end = strip.cell_length
        else:
            end = min(strip.cell_length, end - scroll_x)
        if end <= start:
            return strip

        selection_style = self.screen.get_component_rich_style(
            "screen--selection"
        )
        selected = strip.crop(start, end)
        selected = Strip(
            Segment.apply_style(selected._segments, post_style=selection_style),
            selected.cell_length,
        )
        return Strip.join(
            (
                strip.crop(0, start),
                selected,
                strip.crop(end),
            )
        )

    def _mouse_is_over_viewport(self) -> bool:
        """Return whether the current pointer can start a selection here."""

        position = getattr(self.app, "mouse_position", None)
        if position is None:
            return False
        return (
            self.region.x <= position.x < self.region.right
            and self.region.y <= position.y < self.region.bottom
        )

    def render_line(self, y: int) -> Strip:
        """Render a row with native selection metadata and highlighting."""

        scroll_x, scroll_y = self.scroll_offset
        content_y = scroll_y + y
        strip = self._render_line(
            content_y,
            scroll_x,
            self.scrollable_content_region.width,
        ).apply_style(self.rich_style)
        if self.search_query and 0 <= content_y < len(self.lines):
            strip = highlight_strip(strip, self.lines[content_y].text,
                                    self.search_query, content_y, scroll_x, self.search_match)
        selection = self._manual_selection
        if selection is None:
            selection = self.text_selection
        if selection is not None and 0 <= content_y < len(self.lines):
            strip = self._apply_selection_style(
                strip,
                selection,
                content_y,
                scroll_x,
            )
        # RichLog doesn't add the offset metadata that Screen uses to start
        # native selection.  Add it after styling so mouse drags map back to
        # the virtual (scrolled) row and column.  Restrict this to pointer
        # interaction (or an active selection) so idle RichLog rendering stays
        # byte-for-byte compatible with the existing dashboard snapshots.
        if self._mouse_is_over_viewport() or selection is not None:
            return strip.apply_offsets(scroll_x, content_y)
        return strip

    def _discard_source_prefix(self, count: int, *, refresh: bool = True) -> None:
        """Drop rendered strips belonging to logical lines leaving retention."""

        if count <= 0:
            return
        strip_count = sum(self._source_line_heights[:count])
        del self._source_line_heights[:count]
        if not strip_count:
            return
        del self.lines[:strip_count]
        self._start_line += strip_count
        self._line_cache.clear()
        self.virtual_size = Size(self._widest_line_width, len(self.lines))
        self.scroll_y = max(0, self.scroll_y - strip_count)
        self.scroll_target_y = max(0, self.scroll_target_y - strip_count)
        if refresh:
            self.refresh()

    def _discard_source_suffix(self, count: int, *, refresh: bool = True) -> None:
        """Drop rendered strips for logical lines replaced at the tail."""

        if count <= 0:
            return
        strip_count = sum(self._source_line_heights[-count:])
        del self._source_line_heights[-count:]
        if not strip_count:
            return
        del self.lines[-strip_count:]
        self._line_cache.clear()
        self.virtual_size = Size(self._widest_line_width, len(self.lines))
        self.scroll_y = min(self.scroll_y, self.max_scroll_y)
        self.scroll_target_y = min(self.scroll_target_y, self.max_scroll_y)
        if refresh:
            self.refresh()

    def on_resize(self, event: events.Resize) -> None:
        super().on_resize(event)
        if not self._source_lines or self._rewrap_pending:
            return
        self._rewrap_pending = True
        self.call_after_refresh(self._rewrap_content)

    def _rewrap_content(self) -> None:
        """Reflow retained logical lines after the viewport width changes."""

        self._rewrap_pending = False
        width = self.scrollable_content_region.width
        if width <= 0 or (
            width == self._render_width
            and len(self._source_line_heights) == len(self._source_lines)
            and all(self._source_line_heights)
        ):
            return
        maximum = float(self.max_scroll_y)
        position = 1.0 if maximum <= 0 else float(self.scroll_y) / maximum
        follow = getattr(
            getattr(self.app, "state", None), "logs_auto_follow", True
        )
        retained = self._source_lines
        self._stop_selection_scroll()
        self._manual_selection = None
        self._manual_drag_start = None
        self._selection_pointer = None
        super().clear()
        self._source_line_heights = []
        self._render_width = width
        for line in retained:
            self._write_source_line(line)
        if follow:
            self.scroll_end(animate=False, force=True, immediate=False)
        else:
            self.scroll_to(
                y=round(position * self.max_scroll_y),
                animate=False,
                force=True,
                immediate=False,
            )

    def _activate_section(self) -> None:
        app = self.app
        callback = getattr(app, "selected_section_focused", None)
        if callback:
            callback(self.id or "")

    def _notify_scroll_position(self) -> None:
        """Tell the dashboard whether this viewport is currently at its end."""

        callback = getattr(self.app, "selected_section_scrolled", None)
        if callback:
            callback(self.id or "", self.scroll_y, self.max_scroll_y)

    def on_focus(self, event: events.Focus) -> None:
        if self.screen.focused is self:
            self._activate_section()

    def on_key(self, event: events.Key) -> None:
        """Route navigation through the dashboard's selected-section logic."""

        if event.key == "escape":
            self._stop_selection_scroll()
            self._manual_selection = None
            self._manual_drag_start = None
            self._selection_pointer = None
            self._line_cache.clear()
            self.refresh()
            return
        actions = {
            "up": "action_up", "k": "action_kill",
            "down": "action_down", "j": "action_down",
            "left": "action_left", "right": "action_right",
            "pageup": "action_page_up", "pagedown": "action_page_down",
            "home": "action_home", "end": "action_end",
            "c": "action_toggle_selected_or_cleanup",
            "ctrl+c": "action_copy_or_quit",
            "command+c": "action_copy_or_quit",
            "cmd+c": "action_copy_or_quit",
            "super+c": "action_copy_or_quit",
        }
        action_name = actions.get(event.key)
        if action_name is None:
            return
        event.prevent_default()
        event.stop()
        callback = getattr(self.app, action_name, None)
        if callback:
            callback()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        self._stop_selection_scroll()
        self._manual_selection = None
        self._manual_drag_start = self._selection_offset(event)
        self._selection_pointer = Offset(event.x, event.y)
        self.capture_mouse()
        self._activate_section()
        self.app.set_focus(self, scroll_visible=False)

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._manual_drag_start is None:
            return
        self._selection_pointer = Offset(event.x, event.y)
        self._set_manual_selection(self._selection_offset(event))
        self._set_selection_scroll_direction(0, event.y)

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self._manual_drag_start is None:
            return
        self._selection_pointer = Offset(event.x, event.y)
        self._set_manual_selection(self._selection_offset(event))
        self._stop_selection_scroll()
        self._manual_drag_start = None
        self._selection_pointer = None
        self.release_mouse()
        self._line_cache.clear()
        self.refresh()

    def on_mouse_release(self, event: events.MouseRelease) -> None:
        """Discard an unfinished drag if Textual cancels mouse capture."""

        self._stop_selection_scroll()
        self._manual_drag_start = None
        self._selection_pointer = None
        self.release_mouse()

    def on_click(self, event: events.Click) -> None:
        # DashboardPane also listens for clicks to focus the outer pane. Stop
        # this event here so clicking Logs leaves the nested pane selected (and
        # its focused border visible).
        self._activate_section()
        self.app.set_focus(self, scroll_visible=False)
        event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.prevent_default()
        event.stop()
        if getattr(getattr(self.app, "state", None), "focused_pane", None) != "selected":
            self._activate_section()
        self.scroll_relative(
            y=1, animate=False, force=True, immediate=False
        )
        self._notify_scroll_position()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.prevent_default()
        event.stop()
        if getattr(getattr(self.app, "state", None), "focused_pane", None) != "selected":
            self._activate_section()
        self.scroll_relative(
            y=-1, animate=False, force=True, immediate=False
        )
        self._notify_scroll_position()


class RestartSummaryScroll(SelectedJobScroll):
    """Scrollable, selectable issue/fix excerpt below its archived logs."""

    def set_summary(self, summary: str) -> None:
        self.display = bool(summary)
        self.replace_content(summary, tuple(summary.splitlines()), follow=False)
        self._fit_summary()

    def _fit_summary(self) -> None:
        width = max(1, self.size.width - 5)
        lines = sum(max(1, len(Text(line).wrap(self.app.console, width))) for line in self._source_lines)
        self.styles.height = min(4, max(1, lines)) + 2

    def on_resize(self, event: events.Resize) -> None:
        super().on_resize(event)
        self._fit_summary()

    def on_key(self, event: events.Key) -> None:
        movement = {"up": -1, "down": 1, "pageup": -3, "pagedown": 3}
        if event.key in movement:
            self.scroll_relative(y=movement[event.key], animate=False)
            event.stop()
            event.prevent_default()
        elif event.key in {"home", "end"}:
            if event.key == "home":
                self.scroll_home(animate=False)
            else:
                self.scroll_end(animate=False)
            event.stop()
            event.prevent_default()


class SelectedCommandRow(Horizontal):
    """A non-selectable command label with a value-column copy button."""

    # The command itself is metadata, not a second scrollable inspector pane.
    # Keep only the copy button interactive so clicking the label cannot steal
    # focus from the Logs viewport.
    can_focus = False
    BINDINGS = []

    def compose(self) -> ComposeResult:
        yield Static("Command", id="selected-command-label", markup=False)
        copy_button = Button(
            "⧉",
            id="selected-command-copy",
            tooltip="Copy command",
            compact=True,
            flat=True,
        )
        # The icon is an action, not another selectable inspector pane. Keep
        # focus on Logs when it is clicked so the details layout cannot enter
        # a focus-within reflow while a dashboard refresh is rendering.
        copy_button.can_focus = False
        yield copy_button


class SelectedJobInspector(Container):
    """Compact metadata with a command affordance and a log-only lower half."""

    can_focus = True

    def compose(self) -> ComposeResult:
        with Horizontal(id="selected-details"):
            with Vertical(classes="selected-detail-column"):
                yield AnimatedContent(id="selected-details-left", markup=False)
                yield SelectedCommandRow(id="selected-command-row")
            with Vertical(classes="selected-detail-column"):
                yield Static(id="selected-details-right", markup=False)
        with Horizontal(classes="selected-section-actions"):
            yield Button(
                "⧉",
                id="selected-logs-copy",
                tooltip="Ctrl/Cmd+C",
                compact=True,
                flat=True,
            )
        with Horizontal(id="output-search-bar"):
            yield Input(placeholder="Find output · Enter next · Shift+Enter previous · Esc close", id="output-search-input")
            yield Static("0 matches", id="output-search-count")
        yield SelectedJobScroll(id="selected-logs-scroll")
        yield RestartSummaryScroll(id="selected-restart-summary")
        yield DashboardTerminal(id="selected-terminal")

    def clear(self, message: str = "No Job selected") -> None:
        self.query_one("#selected-restart-summary", RestartSummaryScroll).set_summary("")
        self.query_one("#selected-details-left", Static).update(
            Text(message, style=MUTED)
        )
        self.query_one("#selected-details-right", Static).update(
            ""
        )
        logs_scroll = self.query_one("#selected-logs-scroll", SelectedJobScroll)
        logs_scroll.replace_content("", ("No output yet",), follow=True)
        logs_scroll.remove_class("collapsed")
        logs_scroll.remove_class("selected")
        logs_scroll.border_title = " LOGS "

    def update_view(
        self,
        detail_columns,
        logs: LogSnapshot,
        *,
        logs_collapsed: bool,
        attempt_label: str,
        restart_summary: str = "",
    ) -> None:
        left_details, right_details = detail_columns
        summary = self.query_one("#selected-restart-summary", RestartSummaryScroll)
        summary.border_title = " ISSUE / FIX "
        summary.set_summary(restart_summary)
        self.query_one("#selected-details-left", Static).update(left_details)
        self.query_one("#selected-details-right", Static).update(right_details)
        self.update_logs(
            logs,
            logs_collapsed=logs_collapsed,
            attempt_label=attempt_label,
        )

    def update_details(self, detail_columns) -> None:
        """Refresh metadata without rebuilding the log viewport."""

        left_details, right_details = detail_columns
        self.query_one("#selected-details-left", Static).update(left_details)
        self.query_one("#selected-details-right", Static).update(right_details)

    def update_logs(
        self,
        logs: LogSnapshot,
        *,
        logs_collapsed: bool,
        attempt_label: str,
    ) -> None:
        """Update only the virtualized log body and its frame metadata."""

        logs_scroll = self.query_one("#selected-logs-scroll", SelectedJobScroll)
        log_lines = logs.lines or ("No output yet",)
        if logs.error:
            log_lines += ("", f"[{logs.error}]")
        app = self.app
        logs_scroll.replace_content(
            logs.pod_name,
            tuple(log_lines),
            follow=getattr(getattr(app, "state", None), "logs_auto_follow", True),
        )
        logs_scroll.border_title = f" LOGS · {attempt_label} "
        logs_scroll.set_class(logs_collapsed, "collapsed")
        self.app._sync_terminal_view()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        callback = getattr(self.app, "selected_button_pressed", None)
        if callback:
            callback(event.button.id or "")
        event.stop()


class DashboardPane(VerticalScroll):
    can_focus = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pane_content = ""

    def compose(self) -> ComposeResult:
        if self.id == "selected-pane":
            yield DashboardPaneContent(
                self._pane_content,
                id="selected-pane-content",
                classes="dashboard-pane-content",
                markup=False,
            )
            yield SelectedJobInspector(id="selected-inspector")
            return
        yield DashboardPaneContent(
            self._pane_content,
            id=f"{self.id}-content" if self.id else None,
            classes="dashboard-pane-content",
            markup=False,
        )

    def update(self, content="", *, layout: bool = True) -> None:
        self._pane_content = content
        if self.is_mounted:
            self.query_one(".dashboard-pane-content", DashboardPaneContent).update(
                content, layout=layout
            )

    def _activate(self) -> None:
        pane = self.id.replace("-pane", "") if self.id else "jobs"
        callback = getattr(self.app, "pane_focused", None)
        if callback:
            callback(pane)

    def on_focus(self, event: events.Focus) -> None:
        # Focus messages are queued per widget. When a terminal regains focus,
        # Textual may have already queued a Focus for the previously active
        # pane before the mouse-down focuses the pane under the pointer. Do not
        # let that now-stale message overwrite the pane chosen by the click.
        if self.screen.focused is not self:
            return
        self._activate()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        # Mouse-down is the first event terminals send when a click brings the
        # app back into focus. Record it before any queued focus-restoration
        # messages can run.
        self._activate()

    def on_click(self, event: events.Click) -> None:
        self._activate()
        self.app.set_focus(self, scroll_visible=False)
        callback = getattr(self.app, "pane_clicked", None)
        if callback:
            callback(self.id or "", event)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.prevent_default()
        event.stop()
        callback = getattr(self.app, "scroll_focused", None)
        if callback:
            callback(1, self.id, event)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.prevent_default()
        event.stop()
        callback = getattr(self.app, "scroll_focused", None)
        if callback:
            callback(-1, self.id, event)


class KillDialog(ModalScreen[Optional[Tuple[str, List[JobUsage]]]]):
    CSS = f"""
    KillDialog {{ align: center middle; background: #000000; }}
    #kill-box {{ width: 76; height: auto; max-height: 28; border: solid {RED}; background: #000000; padding: 1 2; }}
    #kill-text {{ height: auto; background: #000000; color: {WHITE}; }}
    #kill-count {{ display: none; height: 1; background: #000000; color: {WHITE}; border: none; }}
    """
    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("enter", "advance", "Confirm", priority=True),
        Binding("left", "toggle_action", "Action", priority=True),
        Binding("right", "toggle_action", "Action", priority=True),
        Binding("up", "previous_action", "Previous action", priority=True),
        Binding("down", "next_action", "Next action", priority=True),
        Binding("y", "advance", "Confirm", show=False, priority=True),
        Binding("shift+y", "advance", "Confirm", show=False, priority=True),
    ]

    def __init__(self, rows: List[JobUsage]):
        super().__init__()
        self.rows = rows
        self.actions = ["job", "restart"]
        self.action = "job"
        self.stage = 0

    def compose(self) -> ComposeResult:
        with Container(id="kill-box"):
            yield Static(id="kill-text")
            yield Input(
                placeholder=f"Type {len(self.rows)} to confirm action",
                id="kill-count", disabled=True,
            )

    def on_mount(self) -> None:
        self._render_dialog()

    def _render_dialog(self) -> None:
        coder_rows = [row for row in self.rows if row.job.startswith("coder-")]
        names = "\n".join(f"  {row.job}" for row in self.rows[:12])
        if len(self.rows) > 12:
            names += f"\n  … and {len(self.rows) - 12} more"
        verb = "Restart" if self.action == "restart" else "Delete"
        prompt = "Enter Confirm    Esc Cancel"
        if self.stage == 1:
            prompt = f"{verb} {len(self.rows)} Jobs? Press y or Enter to confirm."
        elif self.stage == 2:
            prompt = f"Type {len(self.rows)} to confirm {verb.lower()}:"
        text = Text()
        text.append(f"Job Actions\n\nChoose an action for {len(self.rows)} Job{'s' if len(self.rows) != 1 else ''}:\n\n", style=f"bold {RED}")
        text.append(names + "\n\n", style=WHITE)
        text.append("Action\n", style=GRAY)
        action_labels = {
            "job": "Delete Job and managed pods",
            "restart": "Restart Job with the same name",
        }
        for action in self.actions:
            marker = "●" if self.action == action else "○"
            text.append(
                f"  {marker} {action_labels[action]}\n",
                style=CYAN if self.action == action else WHITE,
            )
        if self.action == "restart":
            if coder_rows:
                text.append(
                    "\nCoder-owned Jobs use Coder's native workspace restart.\n",
                    style=YELLOW,
                )
            else:
                text.append("\nThe current Job will be deleted and recreated with the same name.\n", style=YELLOW)
        elif coder_rows:
            text.append(
                "\nCoder-owned Jobs are deleted as workspaces through Coder.\n",
                style=YELLOW,
            )
        text.append("\n" + prompt, style=GRAY)
        self.query_one("#kill-text", Static).update(text)

    def action_toggle_action(self) -> None:
        self.action_next_action()

    def action_next_action(self) -> None:
        index = (self.actions.index(self.action) + 1) % len(self.actions)
        self.action = self.actions[index]
        self._render_dialog()

    def action_previous_action(self) -> None:
        index = (self.actions.index(self.action) - 1) % len(self.actions)
        self.action = self.actions[index]
        self._render_dialog()

    def action_advance(self) -> None:
        count = len(self.rows)
        if self.stage == 1:
            self.dismiss((self.action, self.rows))
            return
        if count == 1:
            self.dismiss((self.action, self.rows))
        elif count >= 10:
            self.stage = 2
            control = self.query_one("#kill-count", Input)
            control.disabled = False
            control.display = True
            control.focus()
            self._render_dialog()
        else:
            self.stage = 1
            self._render_dialog()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if self.stage == 2 and event.value.strip() == str(len(self.rows)):
            self.dismiss((self.action, self.rows))
        elif self.stage == 2:
            self.notify("Confirmation count does not match", severity="error")

    def action_cancel(self) -> None:
        self.dismiss(None)


class CleanupDialog(ModalScreen[bool]):
    CSS = f"""
    CleanupDialog {{ align: center middle; background: #000000; }}
    #cleanup-box {{ width: 76; height: auto; max-height: 28; border: solid {YELLOW}; background: #000000; padding: 1 2; }}
    #cleanup-text {{ height: auto; background: #000000; color: {WHITE}; }}
    """
    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("enter", "confirm", "Clean", priority=True),
        Binding("y", "confirm", "Clean", show=False, priority=True),
        Binding("shift+y", "confirm", "Clean", show=False, priority=True),
    ]

    def __init__(
        self,
        rows: List[JobUsage],
        *,
        marked: bool = False,
        excluded_marked: int = 0,
    ):
        super().__init__()
        self.rows = rows
        self.marked = marked
        self.excluded_marked = excluded_marked

    def compose(self) -> ComposeResult:
        names = "\n".join(f"  {row.job}" for row in self.rows[:16])
        if len(self.rows) > 16:
            names += f"\n  … and {len(self.rows) - 16} more"
        title = "CLEAN MARKED SUCCEEDED JOBS" if self.marked else "CLEAN SUCCEEDED JOBS"
        scope = "marked succeeded" if self.marked else "succeeded"
        text = Text(f"{title}\n\n", style=f"bold {YELLOW}")
        text.append(
            f"Delete {len(self.rows)} {scope} Job{'s' if len(self.rows) != 1 else ''}?\n\n",
            style=WHITE,
        )
        text.append(names, style=GRAY)
        if self.marked and self.excluded_marked:
            text.append(
                f"\n\n{self.excluded_marked} marked running or failed "
                f"Job{'s' if self.excluded_marked != 1 else ''} will not be touched.\n",
                style=GREEN,
            )
        else:
            text.append("\n\nRunning and failed Jobs will not be touched.\n", style=GREEN)
        text.append("\nEnter/y Clean    Esc Cancel", style=GRAY)
        with Container(id="cleanup-box"):
            yield Static(text, id="cleanup-text")

    def action_confirm(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)


class FilterDialog(ModalScreen[Optional[Dict[str, str]]]):
    CSS = f"""
    FilterDialog {{ align: center middle; background: #000000; }}
    #filter-box {{ width: 76; height: 17; border: solid {CYAN}; background: #000000; padding: 1 2; }}
    #filter-text {{ background: #000000; color: {WHITE}; }}
    """
    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("enter", "apply", "Apply", priority=True),
        Binding("up", "up", "Previous", priority=True),
        Binding("down", "down", "Next", priority=True),
        Binding("left", "previous_value", "Previous value", priority=True),
        Binding("right", "next_value", "Next value", priority=True),
        Binding("space", "next_value", "Next value", show=False, priority=True),
    ]

    def __init__(self, current: Dict[str, str], rows: List[JobUsage]):
        super().__init__()
        self.values = dict(current)
        self.fields = ["status", "pod", "node", "gpu", "marked"]
        self.index = 0
        self.options = {
            "status": ["All"] + sorted({row.status for row in rows}),
            "pod": ["All"] + sorted({row.active_pod_state for row in rows}),
            "node": ["All"] + sorted({row.nodes for row in rows}),
            "gpu": ["All"] + sorted({row.gpu_type for row in rows}),
            "marked": ["All", "Marked"],
        }

    def compose(self) -> ComposeResult:
        with Container(id="filter-box"):
            yield Static(id="filter-text")

    def on_mount(self) -> None:
        self._render_dialog()

    def _render_dialog(self) -> None:
        text = Text("FILTER JOBS\n", style=f"bold {CYAN}")
        text.append("Choose a row, then change its value.\n\n", style=GRAY)
        for index, field_name in enumerate(self.fields):
            selected = index == self.index
            text.append("> " if selected else "  ", style=CYAN if selected else GRAY)
            text.append(
                f"{field_name.title():<10}  [ {self.values[field_name]} ]\n",
                style=CYAN if selected else WHITE,
            )
        text.append("\n↑/↓ Select filter   ←/→ or Space Change   Enter Apply   Esc Cancel", style=GRAY)
        self.query_one("#filter-text", Static).update(text)

    def action_up(self) -> None:
        self.index = (self.index - 1) % len(self.fields)
        self._render_dialog()

    def action_down(self) -> None:
        self.index = (self.index + 1) % len(self.fields)
        self._render_dialog()

    def _cycle(self, amount: int) -> None:
        field = self.fields[self.index]
        options = self.options[field]
        current = self.values.get(field, "All")
        index = options.index(current) if current in options else 0
        self.values[field] = options[(index + amount) % len(options)]
        self._render_dialog()

    def action_previous_value(self) -> None: self._cycle(-1)
    def action_next_value(self) -> None: self._cycle(1)
    def action_apply(self) -> None: self.dismiss(self.values)
    def action_cancel(self) -> None: self.dismiss(None)


class PaneVisibilityDialog(ModalScreen[Optional[Set[str]]]):
    CSS = f"""
    PaneVisibilityDialog {{ align: center middle; background: #000000; }}
    #panes-box {{ width: 62; height: 14; border: solid {CYAN}; background: #000000; padding: 1 2; }}
    #panes-text {{ background: #000000; color: {WHITE}; }}
    """
    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("enter", "apply", "Apply", priority=True),
        Binding("up", "up", "Previous", priority=True),
        Binding("down", "down", "Next", priority=True),
        Binding("space", "toggle", "Toggle", priority=True),
    ]

    def __init__(self, hidden: Set[str]):
        super().__init__()
        self.hidden = set(hidden)
        self.panes = ["selected", "resources", "events"]
        self.index = 0

    def compose(self) -> ComposeResult:
        with Container(id="panes-box"):
            yield Static(id="panes-text")

    def on_mount(self) -> None:
        self._render_dialog()

    def _render_dialog(self) -> None:
        labels = {"selected": "Selected Job", "resources": "Resource Usage", "events": "Events"}
        text = Text("VISIBLE PANES\n", style=f"bold {CYAN}")
        text.append("Jobs is always visible. Toggle optional panes below.\n\n", style=GRAY)
        for index, pane in enumerate(self.panes):
            selected = index == self.index
            marker = "[ ]" if pane in self.hidden else "[x]"
            text.append("> " if selected else "  ", style=CYAN if selected else GRAY)
            text.append(f"{marker} {labels[pane]}\n", style=CYAN if selected else WHITE)
        text.append("\n↑/↓ Select   Space Toggle   Enter Apply   Esc Cancel", style=GRAY)
        self.query_one("#panes-text", Static).update(text)

    def action_up(self) -> None:
        self.index = (self.index - 1) % len(self.panes)
        self._render_dialog()

    def action_down(self) -> None:
        self.index = (self.index + 1) % len(self.panes)
        self._render_dialog()

    def action_toggle(self) -> None:
        pane = self.panes[self.index]
        if pane in self.hidden:
            self.hidden.remove(pane)
        else:
            self.hidden.add(pane)
        self._render_dialog()

    def action_apply(self) -> None: self.dismiss(self.hidden)
    def action_cancel(self) -> None: self.dismiss(None)


CSS = f"""
Screen {{ background: {BACKGROUND}; color: {WHITE}; overflow: hidden; }}
Static, Input, Container {{ background: {BACKGROUND}; }}
#falcon-header {{ height: 1; color: {WHITE}; padding: 0 1; }}
#summary {{ height: 2; color: {WHITE}; border-bottom: solid {BORDER}; padding: 0 1; }}
#controls {{ height: 1; color: {GRAY}; padding: 0 1; }}
#search-input {{ height: 1; display: none; border: none; padding: 0 1; color: {WHITE}; }}
#output-search-bar {{ display: none; height: 1; }}
#output-search-input {{ width: 1fr; height: 1; border: none; padding: 0; }}
#output-search-count {{ width: 16; height: 1; color: {CYAN}; }}
#dashboard-body {{ width: 1fr; height: 1fr; }}
DashboardPane {{ border: solid {BORDER}; background: {BACKGROUND}; color: {WHITE}; padding: 0 1; scrollbar-visibility: hidden; }}
DashboardPane:focus {{ border: solid {CYAN}; }}
# Keep the Selected Job frame highlighted while its nested Logs viewport owns
# focus; otherwise clicking inside the inspector makes the parent frame look
# inactive even though it is still the active pane.
#selected-pane:focus-within {{ border: solid {CYAN}; }}
#selected-pane.selected-active {{ border: solid {CYAN}; }}
.dashboard-pane-content {{ width: 1fr; height: auto; }}
#jobs-pane {{ height: 1fr; min-height: 7; }}
#selected-pane {{ height: 3; min-height: 3; }}
#resources-pane {{ height: 6; min-height: 6; }}
#selected-pane, #resources-pane {{ overflow-y: auto; scrollbar-size-vertical: 1; }}
#selected-inspector {{ display: none; width: 1fr; height: 1fr; }}
#selected-details {{ width: 1fr; min-width: 0; height: auto; padding: 0 1; }}
.selected-detail-column {{ width: 50%; max-width: 50%; min-width: 0; height: auto; }}
#selected-details-left, #selected-details-right {{ width: 1fr; min-width: 0; height: auto; }}
.selected-section-actions {{ width: 1fr; height: 1; min-height: 1; padding: 0 1; align: right middle; }}
.selected-section-actions Button {{ width: 3; min-width: 3; height: 1; min-height: 1; padding: 0 1; border: none; color: {CYAN}; background: {BACKGROUND}; }}
.selected-section-actions Button:hover, .selected-section-actions Button:focus {{ color: {WHITE}; background: {BORDER}; }}
#selected-command-row {{ width: 1fr; min-width: 0; height: 1; min-height: 1; padding: 0; align: left middle; }}
#selected-command-label {{ width: 18; min-width: 18; height: 1; min-height: 1; color: {GRAY}; }}
#selected-command-row Button {{ width: 3; min-width: 3; height: 1; min-height: 1; padding: 0 1; border: none; color: {CYAN}; background: {BACKGROUND}; }}
#selected-command-row Button:hover, #selected-command-row Button:focus {{ color: {WHITE}; background: {BORDER}; }}
SelectedJobScroll {{ width: 1fr; border: solid {BORDER}; padding: 0 1; scrollbar-size-vertical: 1; overflow-x: hidden; color: {WHITE}; background: {BACKGROUND}; }}
SelectedJobScroll:focus {{ border: solid {CYAN}; }}
SelectedJobScroll.selected {{ border: solid {CYAN}; }}
#selected-logs-scroll {{ width: 1fr; height: 1fr; min-height: 3; border: solid {BORDER}; padding: 0 1; scrollbar-size-vertical: 1; }}
#selected-logs-scroll.collapsed {{ height: 4; min-height: 4; max-height: 4; }}
#selected-restart-summary {{ display: none; width: 1fr; height: 4; min-height: 3; max-height: 6; border: solid {BORDER}; padding: 0 1; scrollbar-size-vertical: 1; }}
#selected-logs-scroll:focus, #selected-logs-scroll.selected, #selected-restart-summary:focus, #selected-restart-summary.selected {{ border: solid {CYAN}; }}
#selected-terminal {{ display: none; width: 1fr; height: 1fr; min-height: 3; border: solid {BORDER}; padding: 0 1; overflow-x: hidden; overflow-y: auto; scrollbar-size-vertical: 1; background: {BACKGROUND}; color: {WHITE}; }}
#selected-terminal:focus {{ border: solid {CYAN}; }}
#selected-terminal-screen {{ width: 1fr; height: auto; }}
#events-pane {{ height: 7; min-height: 3; }}
#resize-message {{ display: none; height: 1fr; content-align: center middle; color: {YELLOW}; }}
#falcon-footer {{ height: 1; color: {GRAY}; padding: 0 1; }}
"""


class FalconDashboard(App):
    TITLE = "Falcon Dashboard"
    ENABLE_COMMAND_PALETTE = False
    CLICK_CHAIN_TIME_THRESHOLD = CLICK_CHAIN_TIME_THRESHOLD
    CSS = CSS
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("ctrl+c", "copy_or_quit", "Copy or quit", show=False, priority=True),
        Binding("command+c", "copy_or_quit", "Copy or quit", show=False, priority=True),
        Binding("cmd+c", "copy_or_quit", "Copy or quit", show=False, priority=True),
        Binding("super+c", "copy_or_quit", "Copy or quit", show=False, priority=True),
        Binding("tab", "next_pane", "Next pane", priority=True),
        Binding("ctrl+t", "new_terminal", "New terminal", show=False, priority=True),
        Binding("ctrl+f", "find_output", "Find output", show=False, priority=True),
        Binding("shift+enter", "previous_output_match", "Previous match", show=False, priority=True),
        Binding("ctrl+w", "close_terminal", "Close terminal", show=False, priority=True),
        Binding("ctrl+d", "close_terminal", "Close terminal", show=False, priority=True),
        Binding("shift+tab", "previous_pane", "Previous pane", priority=True),
        Binding("1", "focus_jobs", "Jobs", show=False), Binding("2", "focus_resources", "Resources", show=False),
        Binding("3", "focus_events", "Events", show=False), Binding("4", "focus_selected", "Selected Job", show=False),
        Binding("enter", "expand", "Expand"), Binding("z", "toggle_expand", "Expand", show=False),
        Binding("escape", "escape", "Restore", show=False), Binding("r", "update_data", "Refresh"),
        Binding("up", "up", "Up", show=False), Binding("down", "down", "Down", show=False),
        Binding("left", "left", "Left", show=False), Binding("right", "right", "Right", show=False),
        Binding("j", "down", "Down", show=False), Binding("k", "kill", "Job actions", show=False, priority=True),
        Binding("pageup", "page_up", "Page up", show=False), Binding("pagedown", "page_down", "Page down", show=False),
        Binding("home", "home", "Oldest", show=False), Binding("end", "end", "Latest", show=False),
        Binding("h", "history_left", "Earlier", show=False), Binding("l", "history_right", "Later", show=False),
        Binding("space", "toggle_mark", "Mark", show=False), Binding("shift+space", "mark_next", "Mark next", show=False),
        Binding("a", "mark_all", "Mark all", show=False), Binding("A", "clear_marks", "Clear marks", show=False),
        Binding("m", "marked_only", "Marked only", show=False), Binding("f9", "kill", "Kill", show=False),
        Binding("c", "toggle_selected_or_cleanup", "Collapse / expand", show=False),
        Binding("/", "search", "Search", show=False), Binding("f", "filters", "Filters", show=False),
        Binding("v", "panes", "Visible panes", show=False),
        Binding("s", "cycle_sort", "Sort", show=False), Binding("?", "help", "Help", show=False),
        Binding("R", "cycle_resource_range", "Range", show=False),
        Binding("Z", "cycle_resource_zoom", "Zoom", show=False),
        Binding("plus", "resource_zoom_in", "Zoom in", show=False),
        Binding("minus", "resource_zoom_out", "Zoom out", show=False),
    ]

    def copy_to_clipboard(self, text: str) -> None:
        """Copy through Textual and any clipboard utility available locally.

        Textual's OSC52 path works in most terminals, but macOS Terminal does
        not accept OSC52 clipboard writes. When Falcon is running on a host
        with a native clipboard utility, use it as a fallback as well.
        """

        super().copy_to_clipboard(text)
        clipboard_commands = (
            ("pbcopy",),
            ("wl-copy",),
            ("xclip", "-selection", "clipboard"),
            ("xsel", "--clipboard", "--input"),
        )
        for command in clipboard_commands:
            executable = shutil.which(command[0])
            if executable is None:
                continue
            try:
                subprocess.run(
                    [executable, *command[1:]],
                    input=text,
                    text=True,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            break

    def __init__(
        self, collector, refresh_seconds: float = 1.0,
        hidden_panes: Optional[List[str]] = None,
        sort_field: str = "Age", sort_direction: str = "desc",
        persist_hidden_panes: Optional[Callable[[Set[str]], None]] = None,
        persist_sort: Optional[Callable[[str, str], None]] = None,
        coder_workspace_action: Optional[Callable[[str, str], None]] = None,
        clock: Optional[Callable[[], str]] = None,
        color_mode: Optional[str] = None,
        log_manager: Optional[DashboardLogManager] = None,
        launch_config: Optional[Mapping[str, Any]] = None,
        terminal_factory: Callable[..., TerminalSession] = TerminalSession,
    ):
        super().__init__()
        self.color_mode = configure_color(self.console, color_mode)
        self.collector = collector
        self.refresh_seconds = refresh_seconds
        self.state = ViewState()
        self.state.hidden_panes = set(hidden_panes or []) & {"selected", "resources", "events"}
        self.state.sort_field = sort_field if sort_field in {"Age", "Name", "Status"} else "Age"
        self.state.sort_direction = sort_direction if sort_direction in {"asc", "desc"} else "desc"
        if self.state.sort_field == "Status":
            self.state.sort_direction = "asc"
        self._persist_hidden_panes = persist_hidden_panes
        self._persist_sort = persist_sort
        self._coder_workspace_action = coder_workspace_action
        self._clock = clock or (lambda: datetime.now().strftime("%H:%M:%S"))
        self.log_manager = log_manager
        self._terminal_factory = terminal_factory
        self._terminals: Dict[str, List[TerminalSession]] = {}
        self._terminal_windows: Dict[str, Optional[int]] = {}
        self._terminal_render_key: object = None
        self._terminal_poll_cursor = 0
        self.launch_config: Mapping[str, Any] = launch_config or {}
        self.rows: List[JobUsage] = []
        self.filtered_rows: List[JobUsage] = []
        self.job_events: List[JobEvent] = []
        self._jobs_display_key: tuple | None = None
        self._resource_display_key: object = None
        self._summary_display: Optional[Text] = None
        self.event_search = ""
        self._output_search_target = None
        self._output_matches = []
        self._output_match_index = -1
        self.histories: Dict[str, Deque[MetricPoint]] = {}
        self.summary_history: Deque[MetricPoint] = deque(maxlen=120)
        self._refreshing = False
        self._inventory_notification_lock = threading.Lock()
        self._inventory_notification_pending = False
        self._inventory_unsubscribe = None
        self._inventory_loading = getattr(collector, "inventory_source", None) is not None
        self._initial_inventory_details_pending = False
        self._presence_stop = threading.Event()
        self._presence_thread = None
        self._last_api_error = None
        self._stale = False
        self._spinner = 0
        self._animation_repaint_pending = False
        self._result_queue = __import__("queue").Queue(maxsize=1)
        self._last_terminal_size: Tuple[int, int] = (-1, -1)
        self._responsive_hidden_panes: Set[str] = set()
        self._wide_layout = False
        self._resource_graph_regions: List[Tuple[int, int, int, int]] = []
        self._expanded_resource_charts: Dict[str, _ResourceHistoryChart] = {}
        self._expanded_resource_uid: Optional[str] = None
        self._resource_history_refresh_pending = False
        self._resource_pane_scroll_pending = 0
        self._resource_pane_scroll_callback_pending = False
        self._building_expanded_resource = False
        self._selected_log_view_key: Optional[Tuple[str, str, int]] = None
        self._selected_detail_cache: Optional[
            Tuple[str, List[Tuple[str, str]], List[Tuple[str, str]]]
        ] = None
        self._jobs_render_pending = False
        self._selection_render_pending = False

    @property
    def selected(self) -> int:
        for index, row in enumerate(self.filtered_rows):
            if row.uid == self.state.cursor_job_uid:
                return index
        return 0

    @selected.setter
    def selected(self, value: int) -> None:
        if self.filtered_rows:
            value = max(0, min(len(self.filtered_rows) - 1, value))
            self.state.cursor_job_uid = self.filtered_rows[value].uid

    def compose(self) -> ComposeResult:
        yield AnimatedContent(id="falcon-header")
        yield Static(id="summary")
        yield Static(id="controls")
        yield Input(placeholder="Search jobs…", id="search-input")
        with DashboardBody(id="dashboard-body"):
            yield DashboardPane(id="jobs-pane")
            yield DashboardPane(id="selected-pane")
            yield DashboardPane(id="resources-pane")
            yield DashboardPane(id="events-pane")
        yield Static(id="resize-message")
        yield Static(id="falcon-footer")

    def on_mount(self) -> None:
        self.query_one("#jobs-pane", DashboardPane).border_title = " JOBS "
        self.query_one("#selected-pane", DashboardPane).border_title = " SELECTED JOB "
        self.query_one("#resources-pane", DashboardPane).border_title = " RESOURCE USAGE "
        self.query_one("#events-pane", DashboardPane).border_title = " EVENTS "
        self.set_focus(
            self.query_one("#jobs-pane", DashboardPane),
            scroll_visible=False,
        )
        self._apply_layout()
        self._start_presence_monitor()
        source = getattr(self.collector, "inventory_source", None)
        if source is not None:
            self._inventory_unsubscribe = source.subscribe(self._inventory_changed)
            self._inventory_changed()
        else:
            self._request_update()
        self.set_interval(self.refresh_seconds, self._request_update)
        self.set_interval(0.2, self._drain_results)
        if self.log_manager is not None:
            self.set_interval(0.2, self._render_log_updates)
        # Textual delivers terminal Resize to the active Screen rather than
        # reliably bubbling it to App in every supported version.  A cheap
        # size watcher makes live resize deterministic across that range.
        self.set_interval(0.1, self._check_terminal_size)
        self.set_interval(1.0, self._tick_clock)
        self.set_interval(0.05, self._poll_terminals)
        self._render_all()

    def on_unmount(self) -> None:
        self._presence_stop.set()
        if self._inventory_unsubscribe:
            self._inventory_unsubscribe()
        for sessions in self._terminals.values():
            for session in sessions:
                session.close()
        if self.log_manager is not None:
            self.log_manager.close()
        close = getattr(self.collector, "close", None)
        if close:
            close()

    def _start_presence_monitor(self) -> None:
        namespace = getattr(self.collector, "namespace", None)
        if not namespace:
            return
        context = getattr(self.collector, "context", None)

        def monitor():
            previous = None
            while not self._presence_stop.is_set():
                uids = connected_jobs(context, namespace)
                if uids != previous and not self._presence_stop.is_set():
                    self.post_message(AgentPresenceChanged(uids))
                    previous = uids
                if self._presence_stop.wait(AGENT_PRESENCE_REFRESH_SECONDS):
                    break

        self._presence_thread = threading.Thread(
            target=monitor, name="falcon-dashboard-presence", daemon=True,
        )
        self._presence_thread.start()

    def on_agent_presence_changed(self, message: AgentPresenceChanged) -> None:
        changed = set()
        for row in self.rows:
            if not row.agent_managed or row.status.lower() in {
                "failed", "unknown", "succeeded", "completed",
            }:
                continue
            state = "connected" if row.uid in message.uids else "disconnected"
            if state != row.agent_state:
                row.agent_state = state
                changed.add(row.uid)
        if not changed:
            return
        self._render_jobs(layout=False)
        selected = self._selected_row()
        if selected is not None and selected.uid in changed:
            self._render_selected_status()

    def on_resize(self, event: events.Resize) -> None:
        # Some terminal backends dispatch Resize before Textual commits the
        # App's new size. Defer layout until the next refresh so minimum-size
        # and responsive-pane decisions use the final dimensions.
        self._last_terminal_size = (-1, -1)
        self.call_after_refresh(self._apply_resized_layout)

    def _apply_resized_layout(self) -> None:
        if not self.is_mounted:
            return
        self._last_terminal_size = (self.size.width, self.size.height)
        try:
            if self._terminal_has_focus() and (self.size.width < WIDE_LAYOUT_MIN_WIDTH or self.size.height < WIDE_LAYOUT_MIN_HEIGHT):
                self.state.expanded_pane = "selected"
            self._apply_layout()
            self._render_all()
        except NoMatches:
            # Resize callbacks may outlive the default screen during teardown.
            return

    def _check_terminal_size(self) -> None:
        current = (self.size.width, self.size.height)
        if current == self._last_terminal_size:
            return
        self._last_terminal_size = current
        try:
            self._apply_layout()
            self._render_all()
        except NoMatches:
            # The compatibility timer may tick after the screen unmounts.
            return

    def _tick_clock(self) -> None:
        self._spinner = (self._spinner + 1) % len(SPINNER_FRAMES)
        glyph = SPINNER_FRAMES[self._spinner]
        try:
            header = self.query_one("#falcon-header", AnimatedContent)
            if header.animate_cells(spinner=glyph, clock=self._clock()):
                self._animation_repaint_pending = True
            if self.query_one("#jobs-pane").display:
                jobs = self.query_one("#jobs-pane-content", AnimatedContent)
                if jobs.animate_cells(spinner=glyph):
                    self._animation_repaint_pending = True
            if self.query_one("#selected-pane").display:
                content = "#selected-details-left" if self.query_one("#selected-inspector").display else "#selected-pane-content"
                if self.query_one(content, AnimatedContent).animate_cells(spinner=glyph):
                    self._animation_repaint_pending = True
        except NoMatches:
            # A timer may race with Textual tearing down the default screen.
            return

    def _display(self, screen, renderable) -> None:
        if self._animation_repaint_pending and renderable is not None:
            self._animation_repaint_pending = False
            if isinstance(renderable, ChopsUpdate):
                # Textual's terminal serializer can include the widget's
                # unchanged prefix when a region starts within a strip.
                renderable = _AnimationUpdate(renderable.chops, renderable.spans, renderable.chop_ends)
        super()._display(screen, renderable)
        if self._initial_inventory_details_pending and renderable is not None:
            # Widget refresh requests reach the screen asynchronously. Start
            # the slower initialization only after Textual emits a frame.
            self.call_next(self._finish_initial_inventory)

    def pane_focused(self, pane: str) -> None:
        self.state.focused_pane = pane
        self._render_footer()
        self._set_titles()

    def watch_app_focus(self, focused: bool) -> None:
        """Keep visual focus in sync with terminal-window focus."""

        if not self.is_mounted:
            return
        try:
            self._set_titles()
            self._render_jobs()
        except NoMatches:
            return

    def pane_clicked(self, pane_id: str, event: events.Click) -> None:
        if pane_id != "jobs-pane" or not self.filtered_rows or self.state.expanded_pane:
            return
        pane = self.query_one("#jobs-pane", DashboardPane)
        content = pane.query_one(".dashboard-pane-content", DashboardPaneContent)
        offset = event.get_content_offset(content)
        if offset is None:
            return
        # With ``show_edge=False`` Rich renders the header and its separator
        # directly at the top of the table. Resolve coordinates against the
        # inner content widget so the pane border doesn't introduce an offset.
        row = offset.y - 2
        if row < 0:
            return
        index = self.state.jobs_scroll_offset + row
        if index < len(self.filtered_rows):
            self.selected = index
            if getattr(event, "ctrl", False):
                self.action_toggle_mark()
            self._selection_changed()

    def scroll_focused(
        self,
        amount: int,
        pane_id: Optional[str] = None,
        event: Optional[events.MouseScrollDown | events.MouseScrollUp] = None,
    ) -> None:
        pane = (pane_id or self.state.focused_pane).replace("-pane", "")
        if pane == "jobs":
            if self.state.expanded_pane == "jobs":
                self._scroll_jobs_view(amount)
            else:
                self._move_cursor(amount)
        elif pane == "selected":
            if self.state.expanded_pane == "selected":
                if self.log_manager is None:
                    self._scroll_expanded_pane("selected", amount)
                else:
                    self._scroll_selected_section(amount)
            elif self._selected_inspector_active() and self._selected_logs_focused():
                self._scroll_selected_section(amount)
            else:
                self._move_cursor(amount)
        elif pane == "events":
            self._scroll_events(amount)
        elif self.state.expanded_pane == "resources":
            resource_pane = self.query_one("#resources-pane", DashboardPane)
            content = resource_pane.query_one(
                ".dashboard-pane-content", DashboardPaneContent
            )
            offset = event.get_content_offset(content) if event else None
            over_graph = offset is not None and any(
                left <= offset.x < right and top <= offset.y < bottom
                for left, top, right, bottom in self._resource_graph_regions
            )
            if over_graph:
                self._scroll_history(amount)
            else:
                self._scroll_expanded_pane("resources", amount)
        else:
            self._scroll_history(amount)

    def _scroll_expanded_pane(self, pane: str, amount: int) -> None:
        if pane == "resources" and self.state.expanded_pane == "resources":
            # Mouse wheels can deliver several events before Textual has had
            # a chance to paint the previous scroll. Apply their combined
            # delta in one compositor update instead of forcing a full Rich
            # inspector repaint for every tick.
            self._resource_pane_scroll_pending += amount
            if self._resource_pane_scroll_callback_pending:
                return
            self._resource_pane_scroll_callback_pending = True

            def flush() -> None:
                self._resource_pane_scroll_callback_pending = False
                amount_to_scroll = self._resource_pane_scroll_pending
                self._resource_pane_scroll_pending = 0
                if (
                    not amount_to_scroll
                    or not self.is_mounted
                    or self.state.expanded_pane != "resources"
                ):
                    return
                target = self.query_one("#resources-pane", DashboardPane)
                target.scroll_relative(
                    y=amount_to_scroll,
                    animate=False,
                    force=True,
                    immediate=True,
                )

            self.call_after_refresh(flush)
            return
        target = self.query_one(f"#{pane}-pane", DashboardPane)
        target.scroll_relative(
            y=amount,
            animate=False,
            force=True,
            immediate=True,
        )

    def _page_expanded_pane(self, pane: str, direction: int) -> None:
        target = self.query_one(f"#{pane}-pane", DashboardPane)
        amount = max(1, target.size.height - 1) * direction
        self._scroll_expanded_pane(pane, amount)

    def _jump_expanded_pane(self, pane: str, end: bool) -> None:
        target = self.query_one(f"#{pane}-pane", DashboardPane)
        if end:
            target.scroll_end(animate=False, force=True, immediate=True)
        else:
            target.scroll_home(animate=False, force=True, immediate=True)

    def _selected_row(self) -> Optional[JobUsage]:
        return next((row for row in self.rows if row.uid == self.state.cursor_job_uid), None)

    def _filter_rows(self) -> None:
        query = self.state.search_query.lower().strip()
        result = []
        for row in self.rows:
            values = [row.job, row.status, row.active_pod_state, row.nodes, row.gpu_type]
            if query and not any(query in str(value).lower() for value in values):
                continue
            filters = self.state.filters
            if filters["status"] != "All" and row.status != filters["status"]:
                continue
            if filters["pod"] != "All" and row.active_pod_state != filters["pod"]:
                continue
            if filters["node"] != "All" and row.nodes != filters["node"]:
                continue
            if filters["gpu"] != "All" and row.gpu_type != filters["gpu"]:
                continue
            if filters["marked"] == "Marked" and row.uid not in self.state.marked_job_uids:
                continue
            result.append(row)
        if self.state.sort_field == "Status":
            status_order = {
                "running": 0,
                "pending": 1, "queued": 1, "suspended": 1,
                "failed": 2, "unknown": 2,
                "succeeded": 3,
            }
            def status_key(row: JobUsage) -> Tuple[int, float]:
                return (
                    status_order.get(row.status.lower(), 2),
                    -_timestamp(row.created_at),
                )

            key = status_key
            reverse = False
        else:
            reverse = self.state.sort_direction == "desc"
            key = {
                "Name": lambda row: row.job.lower(),
                "Age": lambda row: _timestamp(row.created_at),
            }.get(self.state.sort_field, lambda row: _timestamp(row.created_at))
        self.filtered_rows = sorted(result, key=key, reverse=reverse)
        if self.state.cursor_job_uid not in {row.uid for row in self.filtered_rows}:
            self.state.cursor_job_uid = self.filtered_rows[0].uid if self.filtered_rows else ""
        self._ensure_cursor_visible()

    def _record_history(self) -> None:
        for row in self.rows:
            history = self.histories.setdefault(row.uid, deque(maxlen=600))
            # A terminal Pod has no current allocation to sample.  If this
            # dashboard observed the Job while it was active, keep its last
            # captured live series as the final sample; otherwise do not let
            # a backend's partial/stale terminal values create a GPU-only or
            # CPU-only history.  GPU utilization, VRAM, CPU, and RAM therefore
            # have identical completed-job semantics.
            if row.status in {"Succeeded", "Failed"}:
                continue
            values = (
                row.gpu_util if row.gpu_metrics_available else None,
                row.gpu_memory_percent,
                row.cpu_percent,
                row.memory_percent,
            )
            if not any(value is not None for value in values):
                continue
            history.append(
                MetricPoint(
                    time.time(),
                    *values,
                    gpu_capacity=float(
                        row.gpu_allocated_count or row.gpu_count
                    ),
                    vram_capacity=row.gpu_memory_total_gib,
                    cpu_capacity=row.cpu_allocated or row.cpu_requested,
                    ram_capacity=(
                        row.memory_allocated_gib or row.memory_requested_gib
                    ),
                )
            )
        gpu_weight = sum(
            row.gpu_allocated_count
            for row in self.rows
            if row.gpu_util is not None
        )
        gpu = (
            sum(
                (row.gpu_util or 0) * row.gpu_allocated_count
                for row in self.rows
                if row.gpu_util is not None
            )
            / gpu_weight
            if gpu_weight else None
        )
        cpu = _percent(sum(row.cpu_used for row in self.rows), sum(row.cpu_requested for row in self.rows))
        ram = _percent(sum(row.memory_used_gib for row in self.rows), sum(row.memory_requested_gib for row in self.rows))
        self.summary_history.append(MetricPoint(time.time(), gpu, None, cpu, ram))

    def _inventory_changed(self) -> None:
        with self._inventory_notification_lock:
            if self._inventory_notification_pending:
                return
            self._inventory_notification_pending = True
        self.post_message(InventoryChanged())

    def on_inventory_changed(self, message: InventoryChanged) -> None:
        if self._inventory_loading:
            self._flush_inventory()
        else:
            self.set_timer(0.1, self._flush_inventory)

    def _flush_inventory(self) -> None:
        with self._inventory_notification_lock:
            self._inventory_notification_pending = False
        if not self.is_mounted:
            return
        previous_uid = self.state.cursor_job_uid
        previous_events = self.job_events
        previous_stale = self._stale
        was_loading = self._inventory_loading
        self._inventory_loading = not getattr(self.collector.inventory_source, "jobs_ready", True)
        rows = self.collector.collect_inventory()
        rows_changed = rows != self.rows
        first_rows = rows_changed and bool(rows) and not self.rows and was_loading
        if first_rows:
            self._initial_inventory_details_pending = True
        self.rows = rows
        self.state.marked_job_uids.intersection_update(row.uid for row in self.rows)
        self._filter_rows()
        selected = self._selected_row()
        if not self._initial_inventory_details_pending:
            self.job_events = (
                self.collector.events(selected)
                if selected and "events" not in self.state.hidden_panes else []
            )
        self._stale = bool(self.collector.last_error)
        self.state.last_successful_refresh = self.collector.last_successful_refresh
        if rows_changed:
            self._render_summary()
            self._render_controls()
        if rows_changed or was_loading != self._inventory_loading:
            self._render_jobs(layout=False)
        if rows_changed:
            self._render_footer()
            if not self._initial_inventory_details_pending:
                self._refresh_inventory_details()
        if previous_events != self.job_events or previous_uid != self.state.cursor_job_uid:
            self._render_events()
        if previous_stale != self._stale:
            self._render_header()
        if was_loading and not self._inventory_loading:
            self._request_update()

    def _finish_initial_inventory(self) -> None:
        if not self._initial_inventory_details_pending:
            return
        self._initial_inventory_details_pending = False
        if not self.is_mounted:
            return
        self._refresh_inventory_details()
        selected = self._selected_row()
        self.job_events = (
            self.collector.events(selected)
            if selected and "events" not in self.state.hidden_panes else []
        )
        self._render_events()
        self._request_update()

    def _refresh_inventory_details(self) -> None:
        if not self.is_mounted:
            return
        if self.log_manager is not None:
            self.log_manager.reconcile(self.rows)
        self._render_selected()
        self._render_resources()

    def _request_update(self) -> None:
        # Give the first inventory frame priority over metrics and availability
        # requests. The inventory watch can render and recover independently.
        waiting_for_inventory = self._inventory_loading and not self.rows and not self._stale
        if self._refreshing or waiting_for_inventory or self._initial_inventory_details_pending:
            return
        self._refreshing = True
        self.state.loading_states["refresh"] = True
        selected_uid = self.state.cursor_job_uid

        def collect() -> None:
            try:
                rows = self.collector.collect()
                selected = next((row for row in rows if row.uid == selected_uid), rows[0] if rows else None)
                events_method = getattr(self.collector, "events", None)
                job_events = (
                    events_method(selected)
                    if events_method and selected and "events" not in self.state.hidden_panes
                    else []
                )
                payload = (
                    rows, job_events, selected.uid if selected else "",
                    getattr(self.collector, "last_error", "") or None,
                    getattr(self.collector, "last_successful_refresh", 0.0) or time.time(),
                    dict(getattr(self.collector, "gpu_availability", {})),
                )
            except Exception as exc:
                payload = (None, None, "", str(exc), 0.0, None)
            try:
                self._result_queue.put_nowait(payload)
            except __import__("queue").Full:
                pass

        threading.Thread(target=collect, name="falcon-dashboard-refresh", daemon=True).start()

    def _drain_results(self) -> None:
        try:
            rows, job_events, event_uid, error, refreshed_at, gpu_availability = self._result_queue.get_nowait()
        except __import__("queue").Empty:
            return
        self._refreshing = False
        self.state.loading_states["refresh"] = False
        previous_rows = self.rows
        previous_selected = self._selected_row()
        previous_events = self.job_events
        previous_stale = self._stale
        previous_availability = self.state.gpu_availability
        previous_filtered_count = len(self.filtered_rows)
        previous_marked_count = len(self.state.marked_job_uids)
        previous_jobs_scroll = self.state.jobs_scroll_offset
        if rows is not None:
            if getattr(self.collector, "inventory_source", None) is not None:
                # An inventory event can arrive while the metrics worker is
                # blocked in kubectl top. Never restore its older Job state.
                rows = self.collector.collect_inventory()
                error = self.collector.last_error or None
                refreshed_at = self.collector.last_successful_refresh
            current_uids = {row.uid for row in rows}
            self.state.marked_job_uids.intersection_update(current_uids)
            self.rows = rows
            self.job_events = job_events or []
            self.state.last_successful_refresh = refreshed_at
            if gpu_availability is not None:
                self.state.gpu_availability = gpu_availability
            self._stale = bool(error)
            self._record_history()
            self._filter_rows()
            if getattr(self.collector, "inventory_source", None) is not None:
                selected = self._selected_row()
                self.job_events = self.collector.events(selected) if selected else []
                event_uid = self.state.cursor_job_uid
            if self.log_manager is not None and not self._initial_inventory_details_pending:
                self.log_manager.reconcile(self.rows)
            if error and error != self._last_api_error:
                self.notify(f"API error: {error} · retrying…", severity="warning")
            if event_uid != self.state.cursor_job_uid:
                self._request_update()
        else:
            self._stale = True
            if error and error != self._last_api_error:
                self.notify(f"API error: {error} · retrying…", severity="error")
        self._last_api_error = error
        try:
            if previous_stale != self._stale:
                self._render_header()
            rows_changed = previous_rows != self.rows
            selected = self._selected_row()
            if previous_selected is not None and selected is not None:
                # Sampling timestamps are bookkeeping and do not appear in
                # the inspector. Keep the newest row without repainting it.
                previous_selected = replace(
                    previous_selected, metrics_updated_at=selected.metrics_updated_at
                )
            selected_changed = previous_selected != selected
            if self.query_one("#summary").display and (
                rows_changed or previous_availability != self.state.gpu_availability
            ):
                self._render_summary()
            if previous_filtered_count != len(self.filtered_rows) and self.query_one("#controls").display:
                self._render_controls()
            marked_changed = previous_marked_count != len(self.state.marked_job_uids)
            if self.query_one("#jobs-pane").display and (
                rows_changed or marked_changed or previous_jobs_scroll != self.state.jobs_scroll_offset
            ):
                self._render_jobs(layout=False)
            if (previous_selected.uid if previous_selected else "") != self.state.cursor_job_uid:
                self._set_titles()
            if (selected_changed or marked_changed) and self.query_one("#selected-pane").display:
                self._render_selected()
            if marked_changed:
                self._render_footer()
            if self.query_one("#resources-pane").display:
                self._render_resources()
            if previous_events != self.job_events and self.query_one("#events-pane").display:
                self._render_events()
        except NoMatches:
            # The collector thread may deliver its final result while the
            # Textual screen is being torn down.
            return

    def _pane_title(self, pane: str) -> str:
        focused = self.app_focus and pane == self.state.focused_pane
        base = {
            "jobs": "JOBS", "selected": "SELECTED JOB",
            "resources": "RESOURCE USAGE", "events": "EVENTS",
        }[pane]
        if pane == "resources":
            row = self._selected_row()
            if row is not None:
                base += " — " + _truncate(row.job, 42)
        return f" {base}{' · focused' if focused else ''} "

    def _set_titles(self) -> None:
        for pane in ("jobs", "selected", "resources", "events"):
            widget = self.query_one(f"#{pane}-pane", DashboardPane)
            widget.border_title = self._pane_title(pane)
        self._set_selected_subtitle()

    def _render_header(self) -> None:
        target = self.query_one("#falcon-header", AnimatedContent)
        clock = self._clock()
        width = max(30, self.size.width - 2)
        gap = max(1, width - len("Falcon Dashboard") - len(clock) - 4)
        header = Text()
        header.append("Falcon Dashboard", f"bold {CYAN}")
        header.append(" " * gap)
        header.append(clock, Style.parse(GRAY) + CLOCK_STYLE)
        header.append("  ")
        if self._stale:
            header.append("STALE", f"bold {RED}")
        else:
            header.append(SPINNER_FRAMES[self._spinner], Style.parse(CYAN) + SPINNER_STYLE)
        target.update(header)

    def _render_summary(self) -> None:
        running = sum(row.status == "Running" for row in self.rows)
        risk = sum(row.at_risk for row in self.rows)
        succeeded = sum(row.status == "Succeeded" for row in self.rows)
        failed = sum(row.status == "Failed" for row in self.rows)
        nodes = len({row.nodes for row in self.rows if row.nodes not in {"—", "-"}})
        width = self.size.width
        state_items = [
            (running, "RUNNING", GREEN), (risk, "RISK", YELLOW),
            (succeeded, "SUCCESS", GREEN), (failed, "FAILED", RED),
            (len(self.rows), "JOBS", WHITE), (nodes, "NODES", WHITE),
        ]
        if width < 100:
            state_items = [state_items[1], state_items[3]]
        elif width < 130:
            state_items = state_items[:4]

        left = Text()
        for value, label, color in state_items:
            if left:
                left.append("   ")
            left.append(f"{value} {label}", style=f"bold {color}")

        right = Text("RESOURCES AVAILABLE  " if width >= 130 else "", style=f"bold {GRAY}")
        for gpu_type, label in GPU_MODEL_DISPLAY_ORDER:
            if right and not right.plain.endswith("  "):
                right.append("   ")
            free_total = self.state.gpu_availability.get(gpu_type)
            availability = "—/—" if free_total is None else f"{free_total[0]}/{free_total[1]}"
            used_percent = (
                None if free_total is None or free_total[1] <= 0
                else (free_total[1] - free_total[0]) / free_total[1] * 100
            )
            right.append(
                f"{label} {availability}",
                style=f"bold {_metric_color(used_percent) if used_percent is not None else MUTED}",
            )
        gap = max(2, width - len(left.plain) - len(right.plain) - 4)
        left.append(" " * gap)
        left.append_text(right)
        if left != self._summary_display:
            self._summary_display = left
            self.query_one("#summary", Static).update(left)

    def _render_controls(self) -> None:
        filters = self.state.filters
        def control(label: str, value: str) -> str:
            color = CYAN if value != "All" else GRAY
            suffix = " ×" if value != "All" else " ▾"
            return f"[{color}]{label}: {value}{suffix}[/]"
        query = self.state.search_query or "Search jobs… (/)"
        text = (
            f"[{CYAN}][ {query} ][/]  {control('Status', filters['status'])}  "
            f"{control('Pod', filters['pod'])}  {control('Node', filters['node'])}  "
            f"{control('GPU', filters['gpu'])}  [{GRAY}]Sort: {self.state.sort_field} "
            f"{'↓' if self.state.sort_direction == 'desc' else '↑'}[/]"
        )
        count = f"{len(self.filtered_rows)} jobs"
        gap = max(1, self.size.width - len(Text.from_markup(text).plain) - len(count) - 2)
        self.query_one("#controls", Static).update(text + " " * gap + f"[{GRAY}]{count}[/]")

    def _visible_job_count(self) -> int:
        try:
            widget = self.query_one("#jobs-pane", DashboardPane)
        except NoMatches:
            # A refresh worker can finish while Textual is tearing down the
            # test/app screen. Keep filtering state updates safe during that
            # short lifecycle window.
            return 4
        # With ``show_edge=False`` SIMPLE_HEAD contributes the header and its
        # separator. Its trailing spacer may be clipped, so retain every Job
        # data row.
        return max(1, widget.content_size.height - 2)

    def _ensure_cursor_visible(self) -> None:
        count = self._visible_job_count() if self.is_mounted else 4
        index = self.selected
        if index < self.state.jobs_scroll_offset:
            self.state.jobs_scroll_offset = index
        elif index >= self.state.jobs_scroll_offset + count:
            self.state.jobs_scroll_offset = index - count + 1
        maximum = max(0, len(self.filtered_rows) - count)
        self.state.jobs_scroll_offset = max(0, min(self.state.jobs_scroll_offset, maximum))

    def _scroll_jobs_view(self, amount: int) -> None:
        maximum = max(0, len(self.filtered_rows) - self._visible_job_count())
        next_offset = max(
            0,
            min(maximum, self.state.jobs_scroll_offset + amount),
        )
        if next_offset == self.state.jobs_scroll_offset:
            return
        self.state.jobs_scroll_offset = next_offset
        self._schedule_jobs_render()

    def _schedule_jobs_render(self) -> None:
        """Coalesce repeated Jobs-table movement into one render per frame."""

        if self._jobs_render_pending:
            return
        self._jobs_render_pending = True

        def flush() -> None:
            self._jobs_render_pending = False
            if not self.is_mounted:
                return
            try:
                self._render_jobs(layout=False)
            except NoMatches:
                return

        self.call_after_refresh(flush)

    def _render_jobs(self, *, layout: bool = True) -> None:
        target = self.query_one("#jobs-pane", DashboardPane)
        if not self.rows:
            layout = layout or self._jobs_display_key is not None
            self._jobs_display_key = None
            message = (
                "Loading Jobs from Kubernetes…"
                if self._inventory_loading
                else "No Jobs found.\nPress f to change filters or r to refresh."
            )
            target.update(
                Align.center(message, vertical="middle"),
                layout=layout,
            )
            return
        if not self.filtered_rows:
            layout = layout or self._jobs_display_key is not None
            self._jobs_display_key = None
            target.update(
                Align.center(
                    f"No Jobs match “{self.state.search_query}”.\nPress Esc to clear search.",
                    vertical="middle",
                ),
                layout=layout,
            )
            return
        width = max(1, target.content_size.width or self.size.width - 4)
        expanded = self.state.expanded_pane == "jobs"
        gpu_header = "GPUs"
        # Keep these fixed rather than resizing on every refresh or changing
        # widths as Jobs scroll. GPU request values remain visible within the
        # supported Falcon GPU model/count range.
        mark_width = JOBS_MARK_WIDTH
        status_width = JOBS_STATUS_WIDTH
        active_pod_width = JOBS_ACTIVE_POD_WIDTH
        node_width = JOBS_NODE_WIDTH
        gpu_width = JOBS_GPU_WIDTH
        restart_width = JOBS_RESTARTS_WIDTH
        completion_width = JOBS_COMPLETIONS_WIDTH
        age_width = JOBS_AGE_WIDTH
        # GPU requests remain useful even in the half-width Jobs pane. They
        # take precedence over the active Pod and timestamp when the minimum
        # supported Dashboard width cannot hold every identity column.
        show_gpu = width >= 72
        show_active_pod = width >= 72 and not (expanded and width < 95)
        if show_gpu and width < 80:
            show_active_pod = False
        show_node = width >= 95
        show_age = width >= 80
        show_restarts = expanded and width >= 95
        show_completions = expanded and width >= 115
        table = Table(
            box=box.SIMPLE_HEAD,
            expand=True,
            # Use one shared horizontal cell space between every adjacent
            # column, rather than two spaces from both cells' padding.
            padding=(0, 1),
            collapse_padding=True,
            show_edge=False,
            show_header=True,
            header_style=f"bold {CYAN_2}",
        )
        table.add_column("MARK", width=mark_width, no_wrap=True)
        table.add_column(
            "NAME", ratio=3, min_width=16, no_wrap=True, overflow="ellipsis"
        )
        table.add_column("STATUS", width=status_width, no_wrap=True)
        if show_active_pod:
            table.add_column("ACTIVE POD", width=active_pod_width, no_wrap=True)
        if show_node:
            table.add_column("NODE", width=node_width, no_wrap=True)
        if show_gpu:
            table.add_column(
                gpu_header,
                width=gpu_width,
                no_wrap=False,
                overflow="fold",
            )
        if show_restarts:
            table.add_column("RESTARTS", width=restart_width, justify="right")
        if show_completions:
            table.add_column("COMPLETIONS", width=completion_width, justify="right")
        if show_age:
            table.add_column("AGE", width=age_width, justify="right")
        count = self._visible_job_count()
        start = self.state.jobs_scroll_offset
        jobs_focused = self.app_focus and self.state.focused_pane == "jobs"
        displayed_rows = []
        for index, row in enumerate(self.filtered_rows[start:start + count], start=start):
            selected = row.uid == self.state.cursor_job_uid
            marked = row.uid in self.state.marked_job_uids
            marker = ">" if selected else " "
            mark = "[x]" if marked else "[ ]"
            icon, status_text, status_color = _job_status_display(row, self._spinner)
            selection_active = selected and jobs_focused
            cells: List[Text] = [Text(f"{marker}{mark}", style=CYAN if selection_active or marked else GRAY)]
            name_style = f"bold {WHITE}" if selected else WHITE
            cells.append(Text(row.job, style=name_style, no_wrap=True, overflow="ellipsis"))
            cells.append(_status_text(f"{icon} {status_text}", status_color))
            if show_active_pod:
                cells.append(Text(_active_pod_state_display(row.active_pod_state), style=WHITE, no_wrap=True, overflow="ellipsis"))
            if show_node:
                cells.append(Text(row.nodes, style=WHITE))
            if show_gpu:
                cells.append(Text(_gpu_display(row.gpu_type, row.gpu_count), style=WHITE))
            if show_restarts:
                cells.append(Text(str(row.restarts), style=WHITE))
            if show_completions:
                cells.append(Text(row.completions, style=WHITE))
            if show_age:
                cells.append(Text(row.age, style=WHITE))
            displayed_rows.append(
                tuple(
                    (SPINNER_FRAMES[0] + cell.plain[1:], cell.style)
                    if column == 2 and icon in SPINNER_FRAMES
                    else (cell.plain, cell.style)
                    for column, cell in enumerate(cells)
                )
            )
            table.add_row(*cells)
        position = f" {min(start + 1, len(self.filtered_rows))}-{min(start + count, len(self.filtered_rows))}/{len(self.filtered_rows)} "
        subtitle = position if len(self.filtered_rows) > count else ""
        display_key = (width, expanded, subtitle, tuple(displayed_rows))
        if display_key == self._jobs_display_key:
            return
        # Jobs content has auto height. An in-place repaint keeps the old
        # bounds, which can clip all rows when replacing the loading message.
        previous = self._jobs_display_key
        layout = layout or previous is None or len(previous[-1]) != len(displayed_rows)
        self._jobs_display_key = display_key
        target.border_subtitle = subtitle
        target.update(table, layout=layout)

    def _wrapped_command(self, row: JobUsage) -> List[str]:
        width = max(20, self.size.width - 10)
        lines: List[str] = []
        for source_line in (row.command or "—").splitlines() or ["—"]:
            lines.extend(textwrap.wrap(source_line, width=width, replace_whitespace=False) or [""])
        return lines

    def _selected_attempts(self, row: JobUsage) -> List[PodAttempt]:
        attempts = list(row.attempt_details)
        archived = []
        if self.log_manager is not None:
            reader = getattr(self.log_manager, "archived_attempts", None)
            for entry in reader(row) if callable(reader) else []:
                summary = entry.get("summary")
                archived.append(PodAttempt(
                    name=entry["pod"], uid=entry["pod_uid"], phase=entry["phase"],
                    created_at=entry.get("created_at", ""), container=entry["container"],
                    archived_job_uid=entry["source_uid"],
                    restart_summary=f"Issue: {summary['issue']}\nFix: {summary['fix']}" if summary else "",
                ))
        if attempts:
            return archived + attempts
        if row.active_pod:
            return archived + [
                PodAttempt(
                    name=row.active_pod,
                    uid=row.active_pod_uid or row.active_pod,
                    phase=(
                        "Running"
                        if row.active_pod_state.lower() == "running"
                        else "Unknown"
                    ),
                )
            ]
        return archived

    def _selected_attempt(self, row: JobUsage) -> Optional[PodAttempt]:
        attempts = self._selected_attempts(row)
        if not attempts:
            self.state.selected_attempt_index = -1
            return None
        index = self.state.selected_attempt_index
        if index < 0:
            active = [
                attempt_index
                for attempt_index, attempt in enumerate(attempts)
                if not attempt.terminal
            ]
            index = active[-1] if active else len(attempts) - 1
        index = max(0, min(len(attempts) - 1, index))
        self.state.selected_attempt_index = index
        return attempts[index]

    @staticmethod
    def _command_quantity(value: float, suffix: str = "") -> str:
        if float(value).is_integer():
            return f"{int(value)}{suffix}"
        return f"{value:g}{suffix}"

    def _reconstructed_command(self, row: JobUsage) -> str:
        """Build the shortest valid Falcon invocation for a Job.

        The Job inventory contains resolved manifest values, while Falcon's
        CLI intentionally supplies most of those values from configuration or
        planner defaults.  Prefer the public GPU-preset shorthand, omit the
        generated name and default image, and only retain arguments that a
        caller must provide to express this workload.
        """

        command: List[str] = ["falcon"]
        if row.gpu_requested_count > 0 and row.gpu_requested_type not in {"", "-"}:
            model = canonical_gpu(row.gpu_requested_type) or row.gpu_requested_type
            preset = self._gpu_preset_name(model, row.gpu_requested_count)
            if preset:
                token = preset
                if row.gpu_requested_count != 1:
                    token = f"{token}x{row.gpu_requested_count}"
                command.append(token)
            else:
                # An inventory can outlive a changed preset list or count
                # limit.  The explicit form remains valid for custom models
                # and avoids emitting a shorthand that the current config
                # would reject.
                command.extend(["--gpu", row.gpu_requested_type])
                if row.gpu_requested_count != 1:
                    command.extend(["--gpus", str(row.gpu_requested_count)])
        else:
            # CPU-only launches have no planner shorthand; both values are
            # required by the CLI even when their limits default to requests.
            command.extend(
                [
                    "--cpu",
                    self._command_quantity(row.cpu_requested),
                    "--memory",
                    self._command_quantity(row.memory_requested_gib, "Gi"),
                ]
            )

        default_image = self._configured_default_image()
        if row.image and row.image != default_image:
            command.extend(["--image", row.image])
        try:
            command_argv = shlex.split(row.command) if row.command else []
        except ValueError:
            command_argv = [row.command] if row.command else []
        if command_argv:
            command.extend(["--", *command_argv])
        return shlex.join(command)

    def _configured_default_image(self) -> Optional[str]:
        runtime = self.launch_config.get("runtime", {})
        if isinstance(runtime, Mapping):
            image = runtime.get("image")
            return str(image) if image else None
        return None

    def _gpu_preset_name(self, model: str, count: int) -> Optional[str]:
        presets = self.launch_config.get("presets", {})
        if not isinstance(presets, Mapping):
            return None
        wanted = canonical_gpu(model)
        for name, preset in presets.items():
            if not isinstance(preset, Mapping):
                continue
            configured = preset.get("gpu_type", name)
            if canonical_gpu(str(configured)) == wanted:
                try:
                    maximum = int(preset.get("max_count", 8))
                except (TypeError, ValueError):
                    maximum = 8
                if count <= maximum:
                    return str(name)
                return None
        return None

    def selected_section_focused(self, section_id: str) -> None:
        # A nested inspector viewport is still part of the Selected Job pane.
        # Record both levels of focus here.  In particular, after a terminal
        # reconnect Textual may restore the last top-level pane (usually
        # Jobs) without changing the widget under the mouse; relying only on
        # ``screen.focused`` would then leave arrows and the footer routed to
        # the wrong pane even though Logs visibly received the click.
        self.state.focused_pane = "selected"
        if section_id in {"selected-logs-scroll", "selected-terminal"}:
            self.state.selected_section = "logs"
        elif section_id == "selected-restart-summary":
            self.state.selected_section = "summary"
        self._set_titles()
        self._set_selected_subtitle()
        self._render_footer()

    def selected_section_scrolled(
        self, section_id: str, scroll_y: float, max_scroll_y: float
    ) -> None:
        """Track whether a manually scrolled Logs viewport should follow."""

        if section_id != "selected-logs-scroll":
            return
        self.state.logs_auto_follow = float(scroll_y) >= float(max_scroll_y) - 0.01

    def _selected_attempt_label(self, row: Optional[JobUsage]) -> str:
        if row is None:
            return "No Pod attempt"
        attempts = self._selected_attempts(row)
        attempt = self._selected_attempt(row)
        if attempt is None:
            return "No Pod attempt"
        index = attempts.index(attempt) if attempt in attempts else -1
        return (
            f"{'Archived ' if attempt.archived_job_uid else ''}Pod {index + 1}/{len(attempts)} · {attempt.name}{' / ' + attempt.container if attempt.archived_job_uid else ''} · {attempt.phase}"
            if index >= 0
            else f"Pod · {attempt.name} · {attempt.phase}"
        )

    def _set_selected_subtitle(self) -> None:
        """Highlight inspector focus; inner output borders identify the attempt."""

        try:
            target = self.query_one("#selected-pane", DashboardPane)
        except NoMatches:
            return
        inspector_visible = self._selected_inspector_visible()
        selected_active = (
            inspector_visible
            and self.app_focus
            and self.state.focused_pane == "selected"
        )
        target.set_class(selected_active, "selected-active")
        if not inspector_visible:
            target.border_subtitle = ""
            return
        # Keep the selected section visibly marked even when the terminal
        # itself is unfocused (Textual may clear its :focus pseudo-class while
        # a tmux pane is being reattached).
        summary = self.query_one("#selected-restart-summary", RestartSummaryScroll)
        if self.state.selected_section == "summary" and not summary.display:
            self.state.selected_section = "logs"
        for section, selector in (("logs", "#selected-logs-scroll"), ("summary", "#selected-restart-summary")):
            try:
                widget = self.query_one(selector)
                widget.set_class(
                    selected_active and widget.display and self.state.selected_section == section, "selected"
                )
            except NoMatches:
                pass
        target.border_subtitle = ""

    def _focus_selected_section(self) -> None:
        """Give the selected output or issue/fix viewport keyboard focus."""

        row = self._selected_row()
        if not self._selected_inspector_visible() or (self.log_manager is None and not (row and self._terminals.get(row.uid))):
            return
        self.state.focused_pane = "selected"
        target_id = "#selected-terminal" if self._active_terminal() else "#selected-logs-scroll"
        if self.state.selected_section == "summary" and self.query_one("#selected-restart-summary").display:
            target_id = "#selected-restart-summary"
        try:
            target = self.query_one(target_id)
        except NoMatches:
            return
        self.set_focus(target, scroll_visible=False)
        self._set_selected_subtitle()

    def _selected_inspector_active(self) -> bool:
        return (
            self._selected_inspector_visible()
            and (self.log_manager is not None or self._wide_layout)
        )

    def _selected_inspector_visible(self) -> bool:
        """Return whether Selected Job is showing its detailed inspector."""

        if self._selected_row() is None:
            return False
        if self.state.expanded_pane == "selected":
            return True
        return self._wide_layout and "selected" in self._visible_panes()

    def _selected_logs_focused(self) -> bool:
        """Return whether the nested log viewport currently owns focus."""

        try:
            return self.screen.focused is self.query_one("#selected-logs-scroll") or self.screen.focused is self.query_one("#selected-terminal")
        except NoMatches:
            return False

    def _copy_selected_content(self, section: Optional[str] = None) -> None:
        """Copy the focused Logs pane or the command copy affordance."""

        row = self._selected_row()
        if row is None:
            self.notify("No Job selected", severity="warning")
            return
        requested_section = section
        if section == "logs":
            self.state.selected_section = "logs"
        section = requested_section or self.state.selected_section
        if section == "command":
            value = self._reconstructed_command(row)
            label = "command"
        elif (terminal := self._active_terminal()) is not None:
            value = "\n".join(
                line.rstrip()
                for line in terminal.render(cursor=False, scrollback=True).plain.splitlines()
            ).rstrip("\n")
            if not value:
                self.notify("No terminal output yet", severity="warning")
                return
            label = "terminal output"
        else:
            attempt = self._selected_attempt(row)
            if self.log_manager is None or attempt is None:
                self.notify("Logs unavailable", severity="warning")
                return
            self._ensure_selected_terminal_logs(row)
            snapshot = self.log_manager.snapshot(row, attempt)
            value = "\n".join(snapshot.lines)
            if snapshot.error:
                value += f"\n\n[{snapshot.error}]" if value else f"[{snapshot.error}]"
            if not value:
                self.notify("No log output yet", severity="warning")
                return
            label = "logs"
        try:
            self.copy_to_clipboard(value)
        except Exception as exc:
            self.notify(
                f"Could not copy {label}: {exc}",
                severity="warning",
            )
        else:
            self.notify(f"Copied {label}")
        self._set_selected_subtitle()

    def selected_button_pressed(self, button_id: str) -> None:
        if button_id == "selected-command-copy":
            self._copy_selected_content("command")
            # Command is a metadata action, not a selectable inspector pane.
            # Return focus to Logs after the click so the copy action cannot
            # leave the outer inspector in a transient focus-within layout.
            self.call_after_refresh(self._focus_selected_section)
            return
        elif button_id == "selected-logs-copy":
            self._copy_selected_content("logs")
        else:
            return
        self.call_after_refresh(self._focus_selected_section)

    def _copy_text_selection(self) -> bool:
        """Copy the selected text from Logs or the focused issue/fix box."""

        try:
            logs = (
                self.focused if isinstance(self.focused, RestartSummaryScroll)
                else self.query_one("#selected-logs-scroll", SelectedJobScroll)
            )
        except NoMatches:
            return False
        value = logs.selection_for_copy()
        if value is None:
            return False
        try:
            self.copy_to_clipboard(value)
        except Exception as exc:
            self.notify(f"Could not copy selection: {exc}", severity="warning")
        else:
            self.notify("Copied selection")
        return True

    def _copy_terminal_selection(self) -> bool:
        if self._active_terminal() is None:
            return False
        try:
            value = self.query_one("#selected-terminal", DashboardTerminal).selection_for_copy()
        except NoMatches:
            return False
        if not value:
            return False
        try:
            self.copy_to_clipboard(value)
        except Exception as exc:
            self.notify(f"Could not copy selection: {exc}", severity="warning")
        else:
            self.notify("Copied selection")
        return True

    def action_copy_or_quit(self) -> None:
        if self._terminal_has_focus():
            self._copy_terminal_selection()
            return
        if self._copy_text_selection():
            return
        if isinstance(self.focused, RestartSummaryScroll):
            # This box copies only an explicit selection; do not accidentally
            # copy the Pod's logs when no issue/fix text is selected.
            return
        if self._selected_inspector_active():
            self._copy_selected_content()
            return
        self.action_quit()

    def action_toggle_selected_or_cleanup(self) -> None:
        # The Selected Job inspector remains visible beside Jobs in the wide
        # layout, but visibility is not keyboard focus. Only the nested Logs
        # viewport owns ``c`` for collapsing its height; when Jobs (or the
        # outer Selected Job pane) has focus, ``c`` must retain its global
        # cleanup action.
        if self._selected_logs_focused():
            if self.state.selected_section != "logs":
                return
            self.state.logs_collapsed = not self.state.logs_collapsed
            # Re-opening a log viewport starts at its newest output.
            self.state.logs_auto_follow = True
            self._render_selected()
            self.call_after_refresh(self._focus_selected_section)
            return
        self.action_cleanup()

    def _ensure_selected_terminal_logs(self, row: JobUsage) -> None:
        if self.log_manager is None:
            return
        attempt = self._selected_attempt(row)
        if attempt is not None and attempt.terminal:
            self.log_manager.ensure_terminal_logs(row, attempt)

    def _ensure_selected_terminal_logs_for_current(self) -> None:
        row = self._selected_row()
        if row is not None:
            self._ensure_selected_terminal_logs(row)

    def _render_log_updates(self) -> None:
        if self.log_manager is not None and self.is_mounted:
            prune = getattr(self.log_manager, "prune", None)
            if callable(prune):
                prune()
        if (
            self.log_manager is not None
            and self.is_mounted
            and self._selected_inspector_visible()
        ):
            try:
                row = self._selected_row()
                attempt = self._selected_attempt(row) if row is not None else None
                revision_for = getattr(
                    self.log_manager, "snapshot_revision", None
                )
                if row is not None and attempt is not None and callable(revision_for):
                    view_key = (
                        row.uid,
                        attempt.uid or attempt.name,
                        int(revision_for(row, attempt)),
                    )
                    if view_key == self._selected_log_view_key:
                        return
                else:
                    view_key = None
                if row is None or attempt is None:
                    return
                snapshot = self.log_manager.snapshot(row, attempt)
                inspector = self.query_one(
                    "#selected-inspector", SelectedJobInspector
                )
                inspector.update_logs(
                    snapshot,
                    logs_collapsed=self.state.logs_collapsed,
                    attempt_label=self._selected_attempt_label(row),
                )
                if view_key is not None:
                    self._selected_log_view_key = view_key
            except NoMatches:
                return

    def _scroll_selected_section(self, amount: int) -> None:
        target_id = "#selected-restart-summary" if self.state.selected_section == "summary" else "#selected-logs-scroll"
        try:
            target = self.query_one(target_id, SelectedJobScroll)
        except NoMatches:
            return
        target.scroll_relative(
            y=amount,
            animate=False,
            force=True,
            immediate=False,
        )
        if self.state.selected_section == "logs":
            self.state.logs_auto_follow = (
                float(target.scroll_y) >= float(target.max_scroll_y) - 0.01
            )

    def _page_selected_section(self, direction: int) -> None:
        target_id = "#selected-restart-summary" if self.state.selected_section == "summary" else "#selected-logs-scroll"
        try:
            target = self.query_one(target_id, SelectedJobScroll)
        except NoMatches:
            return
        self._scroll_selected_section(max(1, target.size.height - 1) * direction)

    def _jump_selected_section(self, end: bool) -> None:
        target_id = "#selected-restart-summary" if self.state.selected_section == "summary" else "#selected-logs-scroll"
        try:
            target = self.query_one(target_id, SelectedJobScroll)
        except NoMatches:
            return
        if end:
            target.scroll_end(animate=False, force=True, immediate=True)
        else:
            target.scroll_home(animate=False, force=True, immediate=True)
        if self.state.selected_section == "logs":
            self.state.logs_auto_follow = end

    def _active_terminal(self) -> Optional[TerminalSession]:
        row = self._selected_row()
        if row is None:
            return None
        index = self._terminal_windows.get(row.uid)
        sessions = self._terminals.get(row.uid, [])
        return sessions[index] if index is not None and 0 <= index < len(sessions) else None

    def _terminal_has_focus(self) -> bool:
        return isinstance(self.focused, DashboardTerminal) and self._active_terminal() is not None

    def action_new_terminal(self) -> None:
        self._close_output_search(restore_focus=False)
        if self.state.focused_pane != "selected":
            return
        row = self._selected_row()
        if row is None:
            return
        attempt = self._selected_attempt(row)
        if attempt is None or not attempt.running:
            attempt = next((item for item in reversed(self._selected_attempts(row)) if item.running), None)
        if attempt is None:
            self.notify("Exec requires a running Pod.", severity="warning")
            return
        if sum(len(items) for items in self._terminals.values()) >= 32:
            self.notify("Close a terminal first (maximum 32 open windows).", severity="warning")
            return
        from .config import detect_shell

        namespace = getattr(self.log_manager, "namespace", None) or getattr(self.collector, "namespace", None)
        if not namespace:
            self.notify("Exec is unavailable without a Kubernetes namespace.", severity="warning")
            return
        client = getattr(self.log_manager, "_client", None)
        executable = getattr(client, "executable", None) or shutil.which("kubectl") or "kubectl"
        try:
            shell, shell_rc = detect_shell()
            session = self._terminal_factory(
                exec_command(namespace, attempt.name, attempt.container, shell, executable, rc_path=str(shell_rc or ""), prompt_label=row.job),
                label=f"{attempt.name} · {attempt.container or 'main'}",
            )
        except (ImportError, OSError, ValueError) as exc:
            self.notify(f"Could not open terminal: {exc}", severity="error")
            return
        sessions = self._terminals.setdefault(row.uid, [])
        sessions.append(session)
        self._terminal_windows[row.uid] = len(sessions) - 1
        self.state.logs_collapsed = False
        if not self._selected_inspector_visible():
            self.state.expanded_pane = "selected"
        self._apply_layout()
        self._render_selected()
        self.call_after_refresh(self._focus_selected_section)

    def action_close_terminal(self) -> None:
        self._close_output_search(restore_focus=False)
        row = self._selected_row()
        session = self._active_terminal()
        if row is None or session is None:
            return
        index = self._terminal_windows[row.uid]
        session.close()
        self._terminals[row.uid].pop(index)
        self._terminal_windows[row.uid] = None
        self._terminal_render_key = None
        self._render_selected()
        self._sync_terminal_view()
        self.set_focus(self.query_one("#selected-logs-scroll"), scroll_visible=False)

    def _send_terminal_input(self, data: bytes) -> None:
        session = self._active_terminal()
        if session is not None and data:
            try:
                session.send(data)
            except ValueError as exc:
                self.notify(str(exc), severity="warning")

    def _poll_terminals(self) -> None:
        sessions = [session for items in self._terminals.values() for session in items]
        if sessions:
            # Drain at most 64 KiB/tick; rotate background windows fairly.
            start = self._terminal_poll_cursor % len(sessions)
            batch = (sessions[start:] + sessions[:start])[:8]
            self._terminal_poll_cursor += len(batch)
            for session in batch:
                try:
                    session.poll()
                except OSError:
                    session.close()
        if self._active_terminal() is not None and self._selected_inspector_visible():
            self._sync_terminal_view()

    def _sync_terminal_view(self) -> None:
        if not self.is_mounted:
            return
        try:
            terminal = self.query_one("#selected-terminal", DashboardTerminal)
            logs = self.query_one("#selected-logs-scroll", SelectedJobScroll)
            copy_button = self.query_one("#selected-logs-copy", Button)
        except NoMatches:
            # Modal screens and teardown may temporarily hide the inspector.
            return
        session = self._active_terminal()
        summary = self.query_one("#selected-restart-summary", RestartSummaryScroll)
        summary_visible = session is None and bool(summary._source_lines)
        if summary.display != summary_visible:
            summary.display = summary_visible
        tooltip = "Copy terminal output" if session is not None else "Ctrl/Cmd+C"
        if copy_button.tooltip != tooltip:
            copy_button.tooltip = tooltip
        if terminal.display != (session is not None):
            terminal.display = session is not None
        if logs.display != (session is None):
            logs.display = session is None
        if session is None:
            self._terminal_render_key = None
            return
        viewport = terminal.scrollable_content_region
        if viewport.width > 0 and viewport.height > 0:
            session.resize(viewport.width, viewport.height)
        row = self._selected_row()
        index = self._terminal_windows[row.uid]
        label = f" TERMINAL {index + 1}/{len(self._terminals[row.uid])} · {session.label} "
        if terminal.border_title != label:
            terminal.border_title = label
        subtitle = f" exited {session.returncode} · Ctrl+D close " if session.returncode is not None else " Ctrl+T new · ←/→ windows · Ctrl+D close "
        if terminal.border_subtitle != subtitle:
            terminal.border_subtitle = subtitle
        key = (id(session), session.revision, self._terminal_has_focus(), terminal.search_query, terminal.search_match)
        if key != self._terminal_render_key:
            first_line = max(0, session.screen.history_rows_seen + session.screen.lines - max(TERMINAL_SCROLLBACK_LINES, session.screen.lines))
            terminal.update_screen(session.render(cursor=self._terminal_has_focus(), scrollback=True), source=(id(session), first_line))
            self._terminal_render_key = key

    def _move_selected_window(self, amount: int) -> None:
        self._close_output_search(restore_focus=False)
        row = self._selected_row()
        if row is None:
            return
        attempts = self._selected_attempts(row)
        sessions = self._terminals.get(row.uid, [])
        index = self._terminal_windows.get(row.uid)
        current = len(attempts) + index if index is not None else self.state.selected_attempt_index
        if current < 0:
            current = max(0, len(attempts) - 1)
        total = len(attempts) + len(sessions)
        if not total:
            return
        target = max(0, min(total - 1, current + amount))
        if target < len(attempts):
            self._terminal_windows[row.uid] = None
            self.state.selected_attempt_index = target
            self.state.logs_auto_follow = True
            self._ensure_selected_terminal_logs(row)
        else:
            self._terminal_windows[row.uid] = target - len(attempts)
        self._render_selected()
        self._sync_terminal_view()
        self.call_after_refresh(self._focus_selected_section)

    def _selected_detail_table(
        self,
        row: JobUsage,
        values: List[Tuple[str, str]],
        status_color: str,
    ) -> Table:
        table = Table.grid(expand=True, padding=(0, 1))
        # Keep each metadata item to one terminal row. In addition to avoiding
        # wrapped pod names, this guarantees that the Command row cannot
        # overlap the right column's last row.
        table.add_column(
            style=GRAY, width=18, no_wrap=True, overflow="ellipsis"
        )
        table.add_column(
            style=WHITE, ratio=1, no_wrap=True, overflow="ellipsis"
        )
        for label, value in values:
            value_style = (
                status_color
                if label == "Status"
                else RED
                if label == "Eviction risk" and row.at_risk
                else WHITE
            )
            table.add_row(label, _status_text(value, value_style) if label == "Status" else Text(value, style=value_style))
        return table

    def _render_selected_status(self) -> None:
        """Update selected-job status without repainting logs or charts."""

        row = self._selected_row()
        if row is None:
            return
        if not self._selected_inspector_visible():
            self._render_selected()
            return
        try:
            inspector = self.query_one("#selected-inspector", SelectedJobInspector)
        except NoMatches:
            return
        # Demo mode may intentionally render its legacy overview in the parent
        # pane even though the inspector layout is logically selected.
        if not inspector.display:
            self._render_selected()
            return
        cache = self._selected_detail_cache
        if cache is None or cache[0] != row.uid:
            self._render_selected()
            return
        status_icon, status_label, status_color = _job_status_display(
            row, self._spinner
        )
        details = list(cache[1])
        if len(details) > 1 and details[1][0] == "Status":
            details[1] = ("Status", f"{status_icon} {status_label}")
        right_details = list(cache[2])
        inspector.update_details(
            (
                self._selected_detail_table(row, details, status_color),
                self._selected_detail_table(row, right_details, status_color),
            )
        )
        self._selected_detail_cache = (row.uid, details, right_details)

    def _render_selected(self) -> None:
        if self._initial_inventory_details_pending:
            return
        row = self._selected_row()
        target = self.query_one("#selected-pane", DashboardPane)
        inspector_visible = self._selected_inspector_visible()
        target.set_class(inspector_visible, "selected-active")
        compact_content = target.query_one(
            "#selected-pane-content", DashboardPaneContent
        )
        inspector = target.query_one("#selected-inspector", SelectedJobInspector)
        if not row:
            self._selected_log_view_key = None
            self._selected_detail_cache = None
            compact_content.update(Text("No Job selected", style=MUTED))
            inspector.clear()
            compact_content.display = True
            inspector.display = False
            return
        if inspector_visible:
            compact_content.display = False
            inspector.display = True
            status_icon, status_label, status_color = _job_status_display(row, self._spinner)
            attempt = self._selected_attempt(row)
            attempts = self._selected_attempts(row)
            attempt_index = attempts.index(attempt) if attempt in attempts else -1
            selected_pod = attempt.name if attempt is not None else (row.active_pod or "—")
            pod_phase = attempt.phase if attempt is not None else _active_pod_state_display(row.active_pod_state)
            pod_uid = _truncate(attempt.uid, 16) if attempt is not None and attempt.uid else "—"
            pod_container = attempt.container if attempt is not None and attempt.container else "—"
            details = [
                ("Job", row.job), ("Status", f"{status_icon} {status_label}"),
                ("Active pod state", _active_pod_state_display(row.active_pod_state)), ("Active pod", row.active_pod or "—"),
                ("Node", row.nodes), ("Age", row.age),
                (
                    "GPU requested",
                    _gpu_display(
                        row.gpu_requested_type,
                        row.gpu_requested_count,
                    ),
                ),
                (
                    "GPU allocated now",
                    _gpu_display(
                        row.gpu_allocated_type,
                        row.gpu_allocated_count,
                    ),
                ),
                ("CPU request", f"{_short_cpu(row.cpu_requested)} vCPU"),
                ("RAM request", _short_memory(row.memory_requested_gib)),
            ]
            right_details = [
                ("Container restarts", str(row.container_restarts)),
                ("Pod attempts", str(row.pod_attempts)),
                ("Succeeded attempts", str(row.succeeded_attempts)),
                ("Failed attempts", str(row.failed_attempts)),
                (
                    "Backoff limit",
                    "—" if row.backoff_limit is None else str(row.backoff_limit),
                ),
                ("Completions", row.completions or "—"),
                ("GPU EMA", "—" if row.gpu_ema is None else f"{row.gpu_ema:.1f}%"),
                ("GPU 60s average", "—" if row.gpu_risk_average is None else f"{row.gpu_risk_average:.1f}%"),
                ("VRAM 60s average", "—" if row.vram_risk_average is None else f"{row.vram_risk_average:.1f} GiB/GPU"),
                ("Eviction risk", "YES" if row.at_risk else "No"),
            ]
            # Real dashboards have a selected attempt and log manager, so
            # expose the Pod identity alongside the Job-level metrics.  The
            # deterministic demo collector keeps its legacy single-page
            # layout for visual fixtures and does not pretend its synthetic
            # Pod metadata came from Kubernetes.
            if self.log_manager is not None:
                details[4:4] = [
                    ("Selected pod", selected_pod),
                    ("Pod phase", pod_phase),
                ]
                # Keep both detail columns at the same fixed row budget.  A
                # separate UID and container row made the right column one
                # line taller than the left column; its final Eviction-risk
                # line then overlapped the left Command row at the exact same
                # screen coordinate, causing Rich/Textual to composite the
                # line with a changing horizontal offset on clicks.
                pod_identity = pod_uid
                if pod_container not in {"", "—"}:
                    pod_identity = f"{pod_uid} · {_truncate(pod_container, 12)}"
                right_details[0:0] = [
                    ("Pod identity", pod_identity),
                    (
                        "Pod selection",
                        f"{attempt_index + 1}/{len(attempts)}"
                        if attempt_index >= 0
                        else "—",
                    ),
                ]
            self._selected_detail_cache = (
                row.uid,
                list(details),
                list(right_details),
            )
            detail_columns = (
                self._selected_detail_table(row, details, status_color),
                self._selected_detail_table(row, right_details, status_color),
            )
            # Demo collectors do not own a Kubernetes log manager. Keep their
            # explicit full-screen rendering as a single Rich page so the
            # deterministic visual/scroll fixtures remain useful without
            # starting fake subprocesses; wide mode still uses the nested
            # inspector below to exercise the responsive layout.
            if self.log_manager is None and not self._wide_layout and not self._terminals.get(row.uid):
                compact_content.display = True
                inspector.display = False
                legacy_overview = Table.grid(expand=True, padding=(0, 2))
                legacy_overview.add_column(style=GRAY, width=18)
                legacy_overview.add_column(style=WHITE, ratio=1)
                legacy_values = (
                    details[:6]
                    + [("Created", row.created_at or "—"), ("Started", row.started_at or "—")]
                    + details[6:]
                    + right_details
                )
                for label, value in legacy_values:
                    value_style = (
                        status_color
                        if label == "Status"
                        else RED
                        if label == "Eviction risk" and row.at_risk
                        else WHITE
                    )
                    legacy_overview.add_row(
                        label, _status_text(value, value_style) if label == "Status" else Text(value, style=value_style)
                    )
                target.update(
                    Group(
                        Panel(
                            legacy_overview,
                            title=Text(" JOB DETAILS ", style=f"bold {CYAN}"),
                            border_style=BORDER,
                            box=box.SQUARE,
                        ),
                        Panel(
                            Text("\n".join(self._wrapped_command(row)), style=WHITE),
                            title=Text(" COMMAND ", style=f"bold {CYAN}"),
                            border_style=BORDER,
                            box=box.SQUARE,
                        ),
                    )
                )
                target.border_subtitle = ""
                return
            if attempt is not None:
                self._ensure_selected_terminal_logs(row)
            if self.log_manager is not None and attempt is not None:
                logs = self.log_manager.snapshot(row, attempt)
                self._selected_log_view_key = (
                    row.uid,
                    attempt.uid or attempt.name,
                    int(getattr(logs, "revision", 0)),
                )
            else:
                logs = LogSnapshot(
                    pod_name=attempt.name if attempt else "",
                    status="unavailable",
                    error="Logs unavailable in demo mode" if self.log_manager is None else "",
                )
                self._selected_log_view_key = None
            attempt_label = (
                f"{'Archived ' if attempt.archived_job_uid else ''}Pod {attempt_index + 1}/{len(attempts)} · {attempt.name}{' / ' + attempt.container if attempt.archived_job_uid else ''} · {attempt.phase}"
                if attempt is not None
                else "No Pod attempt"
            )
            inspector.update_view(
                detail_columns,
                logs,
                logs_collapsed=self.state.logs_collapsed,
                attempt_label=attempt_label,
                restart_summary=attempt.restart_summary if attempt else "",
            )
            self._set_selected_subtitle()
            return
        compact_content.display = True
        inspector.display = False
        command = _truncate(row.command or "—", max(8, self.size.width // 3))
        marked = len(self.state.marked_job_uids)
        text = Text(row.job, style=f"bold {WHITE}")
        status_icon, status_label, status_color = _job_status_display(row, self._spinner)
        text.append("   ", style=GRAY)
        text.append_text(_status_text(f"{status_icon} {status_label}", status_color))
        text.append(f"   Active pod: {_active_pod_state_display(row.active_pod_state)}   {row.nodes}   {row.age}", style=GRAY)
        if command and self.size.width >= 90:
            text.append(f"   {command}", style=WHITE)
        if marked:
            text.append(f"   Marked: {marked}", style=CYAN)
        target.border_subtitle = " Enter expand " if self.state.focused_pane == "selected" else ""
        target.update(text)

    def _history_slice(self, uid: str) -> List[MetricPoint]:
        history = list(self.histories.get(uid, []))
        width = min(
            600,
            max(self.state.resource_range_samples, self.size.width) * self.state.resource_zoom,
        )
        end = len(history) - self.state.resource_scroll_offset
        return history[max(0, end - width):max(0, end)]

    def _metric_cell(
        self,
        label: str,
        current: Optional[float],
        values: List[Optional[float]],
        detail: str,
        *,
        terminal: bool = False,
    ) -> Text:
        color = MUTED if terminal else _metric_color(current)
        text = Text(label + "\n", style=f"bold {WHITE}")
        text.append("—" if current is None else f"{current:.0f}%", style=color)
        text.append("\n" + _spark(values, 24) + "\n", style=color)
        text.append(detail, style=GRAY)
        return text

    @staticmethod
    def _resource_metric_color(metric: Dict, value: Optional[float]) -> str:
        return MUTED if metric.get("terminal") else _metric_color(value)

    @staticmethod
    def _device_value(value: Optional[float], suffix: str = "", precision: int = 0) -> str:
        return "—" if value is None else f"{value:.{precision}f}{suffix}"

    def _resource_layout(self) -> str:
        """Choose a layout from the real terminal dimensions, not sample count."""
        if self.size.height < 38:
            return "collapsed"
        if self.size.width >= 125 and self.size.height >= 48:
            return "wide"
        return "compact"

    @staticmethod
    def _absolute_metric(value: Optional[float], capacity: float, unit: str) -> str:
        if value is None or capacity <= 0:
            return "—"
        used = capacity * value / 100
        if unit == "GPU":
            return f"{used:.2f} / {capacity:.2f} GPU"
        if unit == "vCPU":
            return f"{_short_cpu(used)} / {_short_cpu(capacity)} vCPU"
        return f"{_short_memory(used)} / {_short_memory(capacity)}"

    def _resource_metrics(self, row: JobUsage, points: List[MetricPoint]) -> List[Dict]:
        last = points[-1]
        terminal = row.status in {"Succeeded", "Failed"}
        gpu_capacity = last.gpu_capacity or float(row.gpu_count)
        vram_capacity = last.vram_capacity or row.gpu_memory_total_gib
        cpu_capacity = last.cpu_capacity or row.cpu_allocated or row.cpu_requested
        ram_capacity = (
            last.ram_capacity
            or row.memory_allocated_gib
            or row.memory_requested_gib
        )
        return [
            {
                "label": "GPU", "values": [point.gpu for point in points],
                "current": last.gpu, "capacity": gpu_capacity, "unit": "GPU",
                "terminal": terminal,
                "sample_period": 1,
                "absolute": self._absolute_metric(
                    last.gpu, gpu_capacity, "GPU"
                ),
            },
            {
                "label": "VRAM", "values": [point.vram for point in points],
                "current": last.vram, "capacity": vram_capacity, "unit": "GiB",
                "terminal": terminal,
                "sample_period": 1,
                "absolute": self._absolute_metric(
                    last.vram, vram_capacity, "GiB"
                ),
            },
            {
                "label": "CPU", "values": [point.cpu for point in points],
                "current": last.cpu, "capacity": cpu_capacity, "unit": "vCPU",
                "terminal": terminal,
                "sample_period": int(KUBERNETES_USAGE_SECONDS),
                "absolute": self._absolute_metric(
                    last.cpu, cpu_capacity, "vCPU"
                ),
            },
            {
                "label": "RAM", "values": [point.ram for point in points],
                "current": last.ram, "capacity": ram_capacity, "unit": "GiB",
                "terminal": terminal,
                "sample_period": int(KUBERNETES_USAGE_SECONDS),
                "absolute": self._absolute_metric(
                    last.ram, ram_capacity, "GiB"
                ),
            },
        ]

    def _resource_history_width(self, layout: str, stats_width: int = 0) -> int:
        """Use all chart space made available by terminal resizing."""
        if stats_width:
            if layout == "wide":
                return max(24, self.size.width - stats_width - 8)
            card_width = max(20, (self.size.width - 4) // 2)
            return max(8, card_width - stats_width - 5)
        if layout == "wide":
            return max(24, self.size.width - 48)
        return max(8, self.size.width // 5 - 5)

    def _resource_history_height(self, layout: str) -> int:
        # Multi-row ANSI updates visibly tear on terminals that don't support
        # synchronized output. Preserve the richer graph only when Textual has
        # confirmed that the complete frame can be presented atomically.
        if not getattr(self, "_sync_available", False):
            return 1
        return 3 if layout == "wide" else 4

    def _wide_metric_panel(self, metric: Dict) -> Panel:
        values = metric["values"]
        valid = [value for value in values if value is not None]
        current = metric["current"]
        color = self._resource_metric_color(metric, current)
        average = mean(valid) if valid else None
        peak = max(valid) if valid else None
        summary = Text()
        summary.append("Now      ", style=GRAY)
        summary.append("—" if current is None else f"{current:.0f}%", style=f"bold {color}")
        summary.append(f"  {metric['absolute']}\n", style=WHITE)
        summary.append("Average  ", style=GRAY)
        summary.append("—" if average is None else f"{average:.0f}%", style=self._resource_metric_color(metric, average))
        summary.append("  " + self._absolute_metric(average, metric["capacity"], metric["unit"]) + "\n", style=WHITE)
        summary.append("Peak     ", style=GRAY)
        summary.append("—" if peak is None else f"{peak:.0f}%", style=self._resource_metric_color(metric, peak))
        summary.append("  " + self._absolute_metric(peak, metric["capacity"], metric["unit"]), style=WHITE)
        stats_width = max(len(line) for line in summary.plain.splitlines())
        history_width = self._resource_history_width("wide", stats_width)
        history_height = self._resource_history_height("wide")
        history_color = (
            self._resource_metric_color(metric, current)
            if metric.get("terminal")
            else None
        )
        history = _ResourceHistoryChart(
            values,
            history_width,
            history_height,
            self.state.resource_zoom,
            metric["sample_period"],
            history_color,
        )
        if self._building_expanded_resource:
            self._expanded_resource_charts[metric["label"]] = history
        body = Table.grid(expand=True, padding=0)
        body.add_column(width=stats_width, justify="left")
        body.add_column(width=1)
        body.add_column(ratio=1, justify="right", vertical="bottom")
        body.add_row(summary, " ", history)
        return Panel(
            body, title=Text(f" {metric['label']} ", style=f"bold {CYAN}"),
            border_style=CYAN_2, box=box.SQUARE, padding=(0, 1),
        )

    def _compact_metric_panel(self, metric: Dict, collapsed: bool = False) -> Panel:
        valid = [value for value in metric["values"] if value is not None]
        current = metric["current"]
        average = mean(valid) if valid else None
        peak = max(valid) if valid else None
        stats = Text()
        stats.append("Now      ", style=GRAY)
        stats.append("—" if current is None else f"{current:.0f}%", style=f"bold {self._resource_metric_color(metric, current)}")
        stats.append("\nUsed     ", style=GRAY)
        stats.append(metric["absolute"], style=WHITE)
        stats.append("\nAverage  ", style=GRAY)
        stats.append("—" if average is None else f"{average:.0f}%", style=self._resource_metric_color(metric, average))
        stats.append("\nPeak     ", style=GRAY)
        stats.append("—" if peak is None else f"{peak:.0f}%", style=self._resource_metric_color(metric, peak))
        layout = "collapsed" if collapsed else "compact"
        stats_width = max(len(line) for line in stats.plain.splitlines())
        history_width = self._resource_history_width(layout, stats_width)
        history_height = self._resource_history_height(layout)
        history_color = (
            self._resource_metric_color(metric, current)
            if metric.get("terminal")
            else None
        )
        history = _ResourceHistoryChart(
            metric["values"],
            history_width,
            history_height,
            self.state.resource_zoom,
            metric["sample_period"],
            history_color,
        )
        if self._building_expanded_resource:
            self._expanded_resource_charts[metric["label"]] = history
        body = Table.grid(expand=True, padding=0)
        body.add_column(width=stats_width, justify="left")
        body.add_column(width=1)
        body.add_column(ratio=2, justify="right", vertical="bottom")
        body.add_row(stats, " ", history)
        return Panel(
            body, title=Text(f" {metric['label']} ", style=f"bold {CYAN}"),
            border_style=CYAN_2, box=box.SQUARE, padding=(0, 1 if not collapsed else 0),
        )

    def _compact_metrics_grid(self, metrics: List[Dict], collapsed: bool = False) -> Table:
        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        grid.add_row(
            self._compact_metric_panel(metrics[0], collapsed),
            self._compact_metric_panel(metrics[1], collapsed),
        )
        grid.add_row(
            self._compact_metric_panel(metrics[2], collapsed),
            self._compact_metric_panel(metrics[3], collapsed),
        )
        return grid

    def _selected_resource_strip(self, row: JobUsage, layout: str) -> Panel:
        icon, status_label, status_color = _job_status_display(row, self._spinner)
        command = row.command or "—"
        risk = ""
        if row.at_risk:
            threshold = "—" if row.gpu_risk_threshold is None else f"{row.gpu_risk_threshold:.0f}%"
            reasons = []
            if row.gpu_at_risk or not row.vram_at_risk:
                average = "—" if row.gpu_risk_average is None else f"{row.gpu_risk_average:.1f}%"
                reasons.append(f"GPU {average} < {threshold}")
            if row.vram_at_risk:
                average = "—" if row.vram_risk_average is None else f"{row.vram_risk_average:.1f} GiB"
                floor = "—" if row.vram_risk_threshold is None else f"{row.vram_risk_threshold:.0f} GiB"
                reasons.append(f"VRAM {average}/GPU < {floor}")
            risk = "! EVICTION RISK · " + " · ".join(reasons)
        text = Text()
        if layout == "wide":
            text.append("Selected job: ", style=GRAY)
            text.append(_truncate(row.job, max(20, self.size.width // 4)), style=f"bold {CYAN_2}")
            text.append(f"   {icon} {status_label}", style=status_color)
            text.append(f"   Active Pod {_active_pod_state_display(row.active_pod_state)}   ", style=GRAY)
            text.append(row.nodes, style=CYAN_2)
            text.append(f"   {row.age}   ", style=GRAY)
            text.append(_truncate(command, max(12, self.size.width - 106)), style=WHITE)
        elif layout == "compact":
            text.append("Job: ", style=GRAY)
            text.append(_truncate(row.job, max(20, self.size.width - 8)), style=f"bold {CYAN_2}")
            text.append(f"\n{icon} {status_label} | Pod {_active_pod_state_display(row.active_pod_state)} | ", style=status_color)
            text.append(f"{row.nodes} | {row.age} | ", style=GRAY)
            text.append(_truncate(command, max(12, self.size.width // 2)), style=WHITE)
        else:
            text.append("Job: ", style=GRAY)
            text.append(_truncate(row.job, max(12, self.size.width // 3)), style=f"bold {CYAN_2}")
            text.append(f" | {status_label} | Pod {_active_pod_state_display(row.active_pod_state)} | {row.nodes} | {row.age} | ", style=GRAY)
            text.append(_truncate(command, max(8, self.size.width // 4)), style=WHITE)
        if risk:
            text.append("\n" + risk, style=f"bold {RED}")
        return Panel(
            text, title=Text(" SELECTED JOB ", style=f"bold {CYAN}"),
            border_style=CYAN_2, box=box.SQUARE, padding=(0, 1),
        )

    def _gpu_devices_panel(self, row: JobUsage, layout: str) -> Panel:
        del layout
        show_power = self.size.width >= 95
        show_ecc = self.size.width >= 110
        show_driver = self.size.width >= 135
        show_uuid = self.size.width >= 175
        devices = Table(
            box=box.SIMPLE_HEAD,
            expand=True,
            padding=(0, 1),
            header_style=f"bold {CYAN}",
        )
        devices.add_column("GPU", width=4)
        devices.add_column("MODEL", ratio=2, overflow="ellipsis", no_wrap=True)
        if show_uuid:
            devices.add_column("UUID", ratio=2, overflow="ellipsis", no_wrap=True)
        devices.add_column("VRAM", width=13, justify="right")
        devices.add_column("UTIL", width=6, justify="right")
        devices.add_column("TEMP", width=6, justify="right")
        if show_power:
            devices.add_column("POWER", width=8, justify="right")
        if show_ecc:
            devices.add_column("ECC", width=5, justify="right")
        if show_driver:
            devices.add_column("DRIVER", width=8, overflow="ellipsis", no_wrap=True)
        for device in row.gpu_devices:
            memory = (
                "—" if device.memory_used_gib is None or device.memory_total_gib is None
                else f"{device.memory_used_gib:.1f}/{device.memory_total_gib:.1f}G"
            )
            cells = [
                Text(str(device.index), style=WHITE),
                Text(device.name, style=WHITE, no_wrap=True, overflow="ellipsis"),
            ]
            if show_uuid:
                cells.append(
                    Text(device.uuid, style=GRAY, no_wrap=True, overflow="ellipsis")
                )
            cells.extend([
                Text(memory, style=WHITE),
                Text(
                    self._device_value(device.utilization, "%"),
                    style=(MUTED if row.status in {"Succeeded", "Failed"} else _metric_color(device.utilization)),
                ),
                Text(self._device_value(device.temperature_c, "°C"), style=WHITE),
            ])
            if show_power:
                cells.append(Text(self._device_value(device.power_w, "W"), style=WHITE))
            if show_ecc:
                cells.append(
                    Text(
                        "—" if device.ecc_errors is None else str(device.ecc_errors),
                        style=WHITE,
                    )
                )
            if show_driver:
                cells.append(Text(device.driver_version, style=WHITE))
            devices.add_row(*cells)
            for process in device.processes:
                process_cells = [
                    Text("", style=GRAY),
                    Text(
                        f"  └─ {process.pid}  {process.name}",
                        style=GRAY,
                        no_wrap=True,
                        overflow="ellipsis",
                    ),
                ]
                if show_uuid:
                    process_cells.append(Text("", style=GRAY))
                process_cells.extend(
                    [
                        Text(
                            "—"
                            if process.memory_used_gib is None
                            else f"{process.memory_used_gib:.1f}G",
                            style=CYAN_2,
                        ),
                        Text(
                            "—"
                            if process.gpu_utilization is None
                            else f"{process.gpu_utilization:.1f}%",
                            style=CYAN_2,
                        ),
                        Text("", style=GRAY),
                    ]
                )
                if show_power:
                    process_cells.append(Text("", style=GRAY))
                if show_ecc:
                    process_cells.append(Text("", style=GRAY))
                if show_driver:
                    process_cells.append(Text("", style=GRAY))
                devices.add_row(*process_cells)

        column_count = 5 + sum((show_uuid, show_power, show_ecc, show_driver))
        if not row.gpu_devices:
            devices.add_row(
                *(["—", "GPU device metrics unavailable"] + [""] * (column_count - 2))
            )

        return Panel(
            devices,
            title=Text(f" GPU DEVICES ({len(row.gpu_devices)}) ", style=f"bold {CYAN}"),
            border_style=CYAN_2, box=box.SQUARE, padding=(0, 0),
        )

    def _renderable_height(self, renderable, width: int) -> int:
        options = self.console.options.update(width=max(1, width), height=None)
        options.max_height = None
        return len(self.console.render_lines(renderable, options, pad=True))

    def _render_expanded_resources(self, target: DashboardPane, row: JobUsage, points: List[MetricPoint]) -> None:
        screen_layout = self._resource_layout()
        # The expanded Resource Usage inspector has enough room to make a
        # four-card overview useful at every supported size.  The old
        # ``wide`` layout stacked all four cards vertically, which made a
        # taller terminal spend most of its viewport on one metric at a time.
        # Keep the wide selected-job strip, but use the compact card density
        # whenever the screen would otherwise choose that vertical layout.
        layout = "compact" if screen_layout == "wide" else screen_layout
        metrics = self._resource_metrics(row, points)
        selected = self._selected_resource_strip(row, screen_layout)
        self._expanded_resource_charts = {}
        self._expanded_resource_uid = row.uid
        self._building_expanded_resource = True
        width = max(1, target.size.width)
        metric_start = self._renderable_height(selected, width)
        graph_height = self._resource_history_height(layout)
        graph_regions: List[Tuple[int, int, int, int]] = []
        if layout == "compact":
            panels = [self._compact_metric_panel(metric) for metric in metrics]
            metric_content = Table.grid(expand=True, padding=(0, 1))
            metric_content.add_column(ratio=1)
            metric_content.add_column(ratio=1)
            metric_content.add_row(panels[0], panels[1])
            metric_content.add_row(panels[2], panels[3])
            card_width = max(1, (width - 2) // 2)
            row_top = metric_start
            for row_index in range(2):
                row_panels = panels[row_index * 2:row_index * 2 + 2]
                row_height = max(
                    self._renderable_height(panel, card_width)
                    for panel in row_panels
                )
                for column, panel in enumerate(row_panels):
                    stats_width = int(panel.renderable.columns[0].width or 0)
                    history_width = self._resource_history_width(
                        "compact", stats_width
                    )
                    card_left = column * (card_width + 2)
                    graph_regions.append(
                        (
                            card_left + max(2, card_width - history_width - 2),
                            max(row_top + 1, row_top + row_height - 1 - graph_height),
                            min(width, card_left + card_width - 1),
                            row_top + row_height - 1,
                        )
                    )
                row_top += row_height
        else:
            panels = [
                self._compact_metric_panel(metric, collapsed=True)
                for metric in metrics
            ]
            metric_content = Table.grid(expand=True, padding=(0, 1))
            metric_content.add_column(ratio=1)
            metric_content.add_column(ratio=1)
            metric_content.add_row(panels[0], panels[1])
            metric_content.add_row(panels[2], panels[3])
            card_width = max(1, (width - 2) // 2)
            row_top = metric_start
            for row_index in range(2):
                row_panels = panels[row_index * 2:row_index * 2 + 2]
                row_height = max(
                    self._renderable_height(panel, card_width)
                    for panel in row_panels
                )
                for column, panel in enumerate(row_panels):
                    stats_width = int(panel.renderable.columns[0].width or 0)
                    history_width = self._resource_history_width(
                        "collapsed", stats_width
                    )
                    card_left = column * (card_width + 2)
                    graph_regions.append(
                        (
                            card_left + max(2, card_width - history_width - 2),
                            max(row_top + 1, row_top + row_height - 1 - graph_height),
                            min(width, card_left + card_width - 1),
                            row_top + row_height - 1,
                        )
                    )
                row_top += row_height
        self._building_expanded_resource = False
        self._resource_graph_regions = graph_regions
        content = Group(
            selected,
            metric_content,
            self._gpu_devices_panel(row, screen_layout),
        )
        target.border_subtitle = ""
        target.update(content)

    def _render_resources(self) -> None:
        target = self.query_one("#resources-pane", DashboardPane)
        row = self._selected_row()
        target.border_title = self._pane_title("resources")
        points = self._history_slice(row.uid) if row else []
        if not points:
            message = "Waiting for samples" if row else "Resource metrics unavailable for this Job."
            target.border_subtitle = ""
            if self._resource_display_key != message:
                self._resource_display_key = message
                target.update(Align.center(message, vertical="middle"))
            return
        last = points[-1]
        if row.status in {"Succeeded", "Failed"}:
            elapsed = max(0, int(time.time() - last.timestamp))
            age = f"{elapsed}s" if elapsed < 120 else (f"{elapsed // 60}m" if elapsed < 7200 else f"{elapsed // 3600}h")
            target.border_subtitle = f" Final sample · {age} ago "
        elif self._stale and self.state.last_successful_refresh:
            elapsed = max(0, int(time.time() - self.state.last_successful_refresh))
            target.border_subtitle = f" Metrics stale · last updated {elapsed}s ago "
        else:
            target.border_subtitle = ""
        if self.state.expanded_pane == "resources":
            self._resource_display_key = None
            self._render_expanded_resources(target, row, points)
            return
        metrics = self._resource_metrics(row, points)
        cells = [
            self._metric_cell(
                metric["label"],
                metric["current"],
                metric["values"],
                metric["absolute"],
                terminal=metric.get("terminal", False),
            )
            for metric in metrics
        ]
        table = Table(box=None, expand=True, padding=(0, 1), show_header=False)
        pane_width = target.content_size.width or target.size.width or self.size.width
        columns = 2 if pane_width < 90 else 4
        display_key = (columns, tuple(cells))
        if display_key == self._resource_display_key:
            return
        self._resource_display_key = display_key
        for _ in range(columns):
            table.add_column(ratio=1)
        if columns == 4:
            table.add_row(*cells)
        else:
            table.add_row(*cells[:2])
            table.add_row(*cells[2:])
        target.update(table)

    def _filtered_events(self) -> List[JobEvent]:
        query = self.event_search.lower().strip()
        if not query:
            return self.job_events
        return [event for event in self.job_events if query in " ".join(
            [event.event_type, event.reason, event.message, event.object_name]
        ).lower()]

    def _visible_event_count(self) -> int:
        # Textual's Widget.size is already the content box (the border is not
        # included), and the compact event table has no header. Every content
        # line can therefore hold an event.
        return max(1, self.query_one("#events-pane").size.height)

    def _render_events(self) -> None:
        target = self.query_one("#events-pane", DashboardPane)
        events_list = self._filtered_events()
        if not events_list:
            target.update(Align.center("No events found for the selected Job.", vertical="middle"))
            return
        visible = self._visible_event_count()
        if self.state.events_auto_follow:
            self.state.events_scroll_offset = max(0, len(events_list) - visible)
        start = max(0, min(self.state.events_scroll_offset, max(0, len(events_list) - visible)))
        table = Table(box=None, expand=True, padding=(0, 1), show_header=False)
        table.add_column("TIME", width=9, style=GRAY)
        table.add_column("TYPE", width=9)
        table.add_column("REASON", width=20)
        # One event must always consume exactly one terminal row.  Folding
        # messages made logical offsets diverge from the physical viewport,
        # which was the root cause of the old unreachable-last-event bug.
        table.add_column("MESSAGE", ratio=4, no_wrap=True, overflow="ellipsis")
        for event in events_list[start:start + visible]:
            stamp = datetime.fromtimestamp(_timestamp(event.timestamp)).strftime("%H:%M:%S") if _timestamp(event.timestamp) else "—"
            color = _event_style(event)
            reason = f"{event.reason} ×{event.count}" if event.count > 1 else event.reason
            cells = [Text(stamp, style=GRAY), Text(event.event_type, style=color), Text(reason, style=color)]
            cells.append(
                Text(
                    event.message,
                    style=WHITE,
                    no_wrap=True,
                    overflow="ellipsis",
                )
            )
            table.add_row(*cells)
        newer = len(events_list) - (start + visible)
        target.border_subtitle = f" {newer} newer events ↓ " if newer > 0 and not self.state.events_auto_follow else ""
        target.update(table)

    def _render_footer(self) -> None:
        if self.size.width < MINIMUM_WIDTH or self.size.height < MINIMUM_HEIGHT:
            self.query_one("#falcon-footer", Static).update(Text("q Quit   r Retry after resizing", style=GRAY))
            return
        marked = len(self.state.marked_job_uids)
        pane_action = (
            "Esc Restore"
            if self.state.expanded_pane == self.state.focused_pane
            else "Enter Expand"
        )
        if self.state.focused_pane == "jobs":
            mark_label = f"Space Mark ({marked})" if marked else "Space Mark"
            clean_label = "c Clean marked" if marked else "c Clean succeeded"
            if self.size.width < 140:
                value = (
                    f"s Sort  {mark_label}  k Kill  c Clean  {pane_action}  "
                    "Tab Next pane  q Quit"
                )
            elif self.size.width < 160:
                value = (
                    f"↑/↓ Jobs  s Sort  {mark_label}  k/F9 Kill  {clean_label}  "
                    f"f Filter  / Search  {pane_action}  Tab Next pane  r Refresh  q Quit"
                )
            else:
                value = (
                    f"↑/↓ Navigate   s Sort   {mark_label}   f Filters   v Panes   "
                    f"k/F9 Kill   {clean_label}   {pane_action}   Tab Next pane   "
                    "/ Search   r Refresh   q Quit"
                )
        elif self.state.focused_pane == "selected":
            selected_action = (
                "Esc Restore"
                if self.state.expanded_pane == "selected"
                else "Enter Expand"
            )
            value = (
                f"↑/↓ Scroll   ←/→ Pods   PgUp/PgDn Page   Home/End   {selected_action}   Tab Next pane   r Refresh   q Quit"
                if self._selected_inspector_visible()
                else f"↑/↓ Change Job   v Panes   {pane_action}   Tab Next pane   r Refresh   q Quit"
            )
            if self._terminal_has_focus():
                value = "Ctrl+T New terminal   Ctrl+D Close terminal   ←/→ Windows   Alt+←/→ Cursor   Ctrl+C Copy selection / interrupt"
            elif self._active_terminal() is not None:
                value = "k Kill   c Clean   Ctrl+T New terminal   " + value
        elif self.state.focused_pane == "resources":
            zoom = round(100 / self.state.resource_zoom)
            if self.state.expanded_pane == "resources":
                value = f"↑/↓ Scroll   ←/→ History   Hover charts: history   R Range   +/- Zoom {zoom}%   Esc Restore   Tab Next pane   q Quit"
            else:
                value = f"←/→ History   Home/End Range   +/- Zoom {zoom}%   v Panes   {pane_action}   Tab Next pane   r Refresh   q Quit"
        else:
            value = f"↑/↓ Scroll   PgUp/PgDn Page   Home Oldest   End Newest   / Search   v Panes   {pane_action}   Tab Next pane   r Refresh   q Quit"
        self.query_one("#falcon-footer", Static).update(Text(value, style=GRAY))

    def _render_all(self) -> None:
        if not self.is_mounted:
            return
        self._apply_layout()
        self._set_titles()
        self._render_header()
        self._render_summary()
        self._render_controls()
        self._render_jobs()
        self._render_selected()
        self._render_resources()
        self._render_events()
        self._render_footer()

    def _apply_layout(self) -> None:
        if not self.is_mounted:
            return
        pane_ids = [
            "jobs-pane",
            "selected-pane",
            "resources-pane",
            "events-pane",
            "summary",
            "controls",
        ]
        body = self.query_one("#dashboard-body")
        resize = self.query_one("#resize-message", Static)
        if self.size.width < MINIMUM_WIDTH or self.size.height < MINIMUM_HEIGHT:
            self._wide_layout = False
            body.display = False
            for pane_id in pane_ids:
                self.query_one(f"#{pane_id}").display = False
            resize.display = True
            resize.update(
                f"Falcon Dashboard requires at least {MINIMUM_WIDTH}×{MINIMUM_HEIGHT}.\n"
                f"Current terminal: {self.size.width}×{self.size.height}.\n\nResize the terminal to inspect and manage Jobs."
            )
            return
        resize.display = False
        # Keep the resource-usage pane at a readable fixed height. At the
        # smallest supported heights, Events is the least disruptive pane to
        # hide temporarily; persisted pane preferences remain unchanged.
        self._responsive_hidden_panes = (
            {"events"}
            if self.size.height < 28 and "events" not in self.state.hidden_panes
            else set()
        )
        visible_panes = self._visible_panes()
        if (
            self.state.expanded_pane
            and self.state.expanded_pane in self._responsive_hidden_panes
        ):
            # An already-expanded pane remains usable while resizing; the
            # responsive hide applies to the compact multi-pane layout.
            visible_panes = [*visible_panes, self.state.expanded_pane]
        if self.state.focused_pane not in visible_panes:
            # Keep focus state across a transient responsive hide so restoring
            # the terminal does not unexpectedly move the user to Jobs.
            if self.state.focused_pane not in self._responsive_hidden_panes:
                self.state.focused_pane = "jobs"
        if (
            self.state.expanded_pane
            and self.state.expanded_pane not in visible_panes
            and self.state.expanded_pane not in self._responsive_hidden_panes
        ):
            self.state.expanded_pane = None
        if self.state.expanded_pane:
            self._wide_layout = False
            body.display = True
            active = self.state.expanded_pane + "-pane"
            for pane_id in pane_ids:
                if pane_id in {"summary", "controls"}:
                    self.query_one(f"#{pane_id}").display = False
                else:
                    self.query_one(f"#{pane_id}").display = pane_id == active
            expanded = self.query_one(f"#{active}")
            expanded.styles.height = "1fr"
            return
        self._wide_layout = (
            self.size.width >= WIDE_LAYOUT_MIN_WIDTH
            and self.size.height >= WIDE_LAYOUT_MIN_HEIGHT
        )
        body.display = True
        for pane_id in pane_ids:
            pane = pane_id.removesuffix("-pane")
            widget = self.query_one(f"#{pane_id}")
            widget.display = pane_id in {"summary", "controls"} or pane in visible_panes
        if self._wide_layout:
            # DashboardBodyLayout owns the exact regions in split mode. Give
            # each visible pane a flexible height so its content does not
            # fight the placement calculated for that region.
            for pane in visible_panes:
                self.query_one(f"#{pane}-pane").styles.height = "1fr"
        else:
            self.query_one("#jobs-pane").styles.height = "1fr"
            self.query_one("#summary").styles.height = 2
            self.query_one("#selected-pane").styles.height = 3
            self.query_one("#resources-pane").styles.height = RESOURCE_PANE_HEIGHT
            self.query_one("#events-pane").styles.height = 7

    def _visible_panes(self) -> List[str]:
        hidden = self.state.hidden_panes | self._responsive_hidden_panes
        return [
            pane
            for pane in ("jobs", "selected", "resources", "events")
            if pane not in hidden
        ]

    def _focus(self, pane: str) -> None:
        if pane not in self._visible_panes():
            self.notify(f"{pane.title()} pane is hidden · press v to configure panes")
            return
        self.state.focused_pane = pane
        self.set_focus(
            self.query_one(f"#{pane}-pane", DashboardPane),
            scroll_visible=False,
        )
        self._set_titles()
        self._render_footer()

    def action_next_pane(self) -> None:
        self._cycle_pane(1)

    def action_previous_pane(self) -> None:
        self._cycle_pane(-1)

    def _cycle_pane(self, amount: int, panes: Optional[List[str]] = None) -> None:
        summary = self.query_one("#selected-restart-summary", RestartSummaryScroll)
        if self.state.focused_pane == "selected" and self._selected_inspector_visible() and summary.display:
            if amount > 0 and self.state.selected_section == "logs":
                self.state.selected_section = "summary"
                self._focus_selected_section()
                return
            if amount < 0 and self.state.selected_section == "summary":
                self.state.selected_section = "logs"
                self._focus_selected_section()
                return
        panes = panes or self._visible_panes()
        if self.state.focused_pane not in panes:
            self.state.focused_pane = "jobs"
        pane = panes[(panes.index(self.state.focused_pane) + amount) % len(panes)]
        if self.state.expanded_pane:
            self.state.focused_pane = pane
            self.state.expanded_pane = pane
            self._apply_layout()
            self._focus(pane)
            self._render_all()
        else:
            self._focus(pane)
        if pane == "selected" and self._selected_inspector_visible() and summary.display:
            self.state.selected_section = "logs" if amount > 0 else "summary"
            self._focus_selected_section()

    def action_focus_jobs(self) -> None: self._focus("jobs")
    def action_focus_selected(self) -> None: self._focus("selected")
    def action_focus_resources(self) -> None: self._focus("resources")
    def action_focus_events(self) -> None: self._focus("events")

    def action_expand(self) -> None:
        self.state.expanded_pane = self.state.focused_pane
        if self.state.expanded_pane == "selected":
            self.state.selected_section = "logs"
            self.state.logs_auto_follow = True
            self._ensure_selected_terminal_logs_for_current()
        self._apply_layout()
        self._render_all()
        self.call_after_refresh(self._render_all)
        if self.state.expanded_pane == "selected" and self.log_manager is not None:
            self.call_after_refresh(self._focus_selected_section)

    def action_toggle_expand(self) -> None:
        self.state.expanded_pane = None if self.state.expanded_pane else self.state.focused_pane
        if self.state.expanded_pane == "selected":
            self.state.selected_section = "logs"
            self.state.logs_auto_follow = True
            self._ensure_selected_terminal_logs_for_current()
        self._apply_layout()
        self._render_all()
        self.call_after_refresh(self._render_all)
        if self.state.expanded_pane == "selected" and self.log_manager is not None:
            self.call_after_refresh(self._focus_selected_section)

    def action_escape(self) -> None:
        if self._output_search_target is not None:
            self._close_output_search()
            return
        # Application bindings remain active while a ModalScreen is mounted in
        # the Textual version supported by Falcon.  Handle Escape here as well
        # as on each dialog so it can never leak through to the dashboard.
        if isinstance(self.screen, (FilterDialog, KillDialog, CleanupDialog, PaneVisibilityDialog)):
            self.screen.dismiss(None)
            return
        search = self.query_one("#search-input", Input)
        if search.display:
            search.display = False
            self.query_one("#controls").display = True
            self._focus(self.state.focused_pane)
        elif self.state.expanded_pane:
            self.state.expanded_pane = None
            self._apply_layout()
            self._render_all()
        elif self.state.search_query:
            self.state.search_query = ""
            self._filter_rows()
            self._render_all()
        else:
            self._focus("jobs")

    def _move_cursor(self, amount: int) -> None:
        if self.filtered_rows:
            previous_uid = self.state.cursor_job_uid
            self.selected = self.selected + amount
            if self.state.cursor_job_uid == previous_uid:
                return
            self._ensure_cursor_visible()
            self._selection_changed()

    def _selection_changed(self) -> None:
        self._close_output_search(restore_focus=False)
        self.state.events_scroll_offset = 0
        self.state.events_auto_follow = True
        self.state.resource_scroll_offset = 0
        self.state.selected_attempt_index = -1
        self.state.selected_section = "logs"
        self.state.logs_collapsed = False
        self.state.logs_auto_follow = True
        for pane in ("selected", "resources"):
            self.query_one(f"#{pane}-pane", DashboardPane).scroll_home(
                animate=False,
                force=True,
                immediate=False,
            )
        if getattr(self.collector, "inventory_source", None) is not None:
            selected = self._selected_row()
            self.job_events = self.collector.events(selected) if selected else []
        else:
            self._request_update()
        self._schedule_selection_render()

    def _schedule_selection_render(self) -> None:
        """Render the latest cursor selection once per terminal frame."""

        if self._selection_render_pending:
            return
        self._selection_render_pending = True

        def flush() -> None:
            self._selection_render_pending = False
            if not self.is_mounted:
                return
            try:
                # Header, summary, controls, and layout do not change when
                # only the cursor moves. Avoid rebuilding them—and coalesce
                # quick wheel/key bursts—while keeping all Job-dependent
                # panes synchronized to the newest cursor position.
                self._render_jobs(layout=False)
                self._render_selected()
                self._render_resources()
                self._render_events()
            except NoMatches:
                return

        self.call_after_refresh(flush)

    def action_up(self) -> None:
        if self.state.focused_pane == "selected" and self.state.expanded_pane == "selected":
            if self.log_manager is None:
                self._scroll_expanded_pane("selected", -1)
            else:
                self._scroll_selected_section(-1)
            return
        if (
            self.state.focused_pane == "selected"
            and self._selected_inspector_active()
            and self._selected_logs_focused()
        ):
            self._scroll_selected_section(-1)
            return
        if self.state.focused_pane in {"jobs", "selected"}:
            self._move_cursor(-1)
        elif self.state.focused_pane == "events":
            self._scroll_events(-1)
        elif self.state.expanded_pane == "resources":
            self._scroll_expanded_pane("resources", -1)
        else:
            self._scroll_history(1)

    def action_down(self) -> None:
        if self.state.focused_pane == "selected" and self.state.expanded_pane == "selected":
            if self.log_manager is None:
                self._scroll_expanded_pane("selected", 1)
            else:
                self._scroll_selected_section(1)
            return
        if (
            self.state.focused_pane == "selected"
            and self._selected_inspector_active()
            and self._selected_logs_focused()
        ):
            self._scroll_selected_section(1)
            return
        if self.state.focused_pane in {"jobs", "selected"}:
            self._move_cursor(1)
        elif self.state.focused_pane == "events":
            self._scroll_events(1)
        elif self.state.expanded_pane == "resources":
            self._scroll_expanded_pane("resources", 1)
        else:
            self._scroll_history(-1)

    def action_kill_or_up(self) -> None:
        self.action_kill()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool:
        if action == "copy_or_quit" and getattr(self.focused, "id", None) == "output-search-input":
            return False
        if action == "find_output":
            return not isinstance(self.screen, ModalScreen) and (
                self._selected_logs_focused()
                or getattr(self.focused, "id", None) == "output-search-input"
            )
        if action == "previous_output_match":
            return getattr(self.focused, "id", None) == "output-search-input"
        if action in {"new_terminal", "close_terminal"} and isinstance(self.screen, ModalScreen):
            return False
        if self._terminal_has_focus():
            if action == "copy_or_quit":
                return bool(self.query_one("#selected-terminal", DashboardTerminal).selection_for_copy())
            return action in {"new_terminal", "close_terminal"}
        # Global job actions must not intercept typing or stack dialogs.
        if action == "kill" and (isinstance(self.screen, ModalScreen) or isinstance(self.focused, Input)):
            return False
        return True

    def action_left(self) -> None:
        if self.state.focused_pane == "selected":
            self._move_selected_window(-1)
        elif self.state.focused_pane == "resources":
            self._scroll_history(1)

    def action_right(self) -> None:
        if self.state.focused_pane == "selected":
            self._move_selected_window(1)
        elif self.state.focused_pane == "resources":
            self._scroll_history(-1)

    def _scroll_events(self, amount: int) -> None:
        events_list = self._filtered_events()
        visible = self._visible_event_count()
        maximum = max(0, len(events_list) - visible)
        if self.state.events_auto_follow:
            self.state.events_scroll_offset = maximum
        self.state.events_scroll_offset = max(
            0,
            min(maximum, self.state.events_scroll_offset + amount),
        )
        # Reaching the newest page is the natural way to resume follow mode.
        # Scrolling anywhere above it freezes the viewport when events arrive.
        self.state.events_auto_follow = self.state.events_scroll_offset >= maximum
        self._render_events()

    def _schedule_resource_history_refresh(self) -> None:
        """Repaint expanded history once after a burst of wheel events.

        Updating the four chart renderables is cheap, but invalidating the
        Rich/Textual content tree on every wheel tick makes a fast mouse wheel
        repaint the entire expanded inspector repeatedly.  Keep the latest
        values in the mutable charts immediately, then let Textual coalesce
        the actual repaint at the next refresh boundary.
        """
        if self._resource_history_refresh_pending:
            return
        self._resource_history_refresh_pending = True

        def refresh() -> None:
            self._resource_history_refresh_pending = False
            if (
                not self.is_mounted
                or self.state.expanded_pane != "resources"
            ):
                return
            try:
                self.query_one(
                    "#resources-pane .dashboard-pane-content",
                    DashboardPaneContent,
                ).refresh(layout=False)
            except NoMatches:
                return

        self.call_after_refresh(refresh)

    def _scroll_history(self, amount: int) -> None:
        row = self._selected_row()
        maximum = max(0, len(self.histories.get(row.uid, [])) - 1) if row else 0
        self.state.resource_scroll_offset = max(0, min(maximum, self.state.resource_scroll_offset + amount))
        if (
            row
            and self.state.expanded_pane == "resources"
            and self._expanded_resource_uid == row.uid
            and self._expanded_resource_charts
        ):
            points = self._history_slice(row.uid)
            metrics = self._resource_metrics(row, points) if points else []
            for metric in metrics:
                chart = self._expanded_resource_charts.get(metric["label"])
                if chart is not None:
                    chart.update(
                        metric["values"],
                        self.state.resource_zoom,
                        (
                            self._resource_metric_color(metric, metric["current"])
                            if metric.get("terminal")
                            else None
                        ),
                )
            self._schedule_resource_history_refresh()
            return
        self._render_resources()

    def action_page_up(self) -> None:
        if self.state.focused_pane == "selected" and self.state.expanded_pane == "selected":
            if self.log_manager is None:
                self._page_expanded_pane("selected", -1)
            else:
                self._page_selected_section(-1)
        elif (
            self.state.focused_pane == "selected"
            and self._selected_inspector_active()
            and self._selected_logs_focused()
        ):
            self._page_selected_section(-1)
        elif self.state.focused_pane == "resources" and self.state.expanded_pane == "resources":
            self._page_expanded_pane("resources", -1)
        elif self.state.focused_pane == "resources":
            self.state.resource_zoom = min(16, self.state.resource_zoom * 2)
            self._render_resources()
            self._render_footer()
        else:
            self._scroll_events(-self._visible_event_count())

    def action_page_down(self) -> None:
        if self.state.focused_pane == "selected" and self.state.expanded_pane == "selected":
            if self.log_manager is None:
                self._page_expanded_pane("selected", 1)
            else:
                self._page_selected_section(1)
        elif (
            self.state.focused_pane == "selected"
            and self._selected_inspector_active()
            and self._selected_logs_focused()
        ):
            self._page_selected_section(1)
        elif self.state.focused_pane == "resources" and self.state.expanded_pane == "resources":
            self._page_expanded_pane("resources", 1)
        elif self.state.focused_pane == "resources":
            self.state.resource_zoom = max(1, self.state.resource_zoom // 2)
            self._render_resources()
            self._render_footer()
        else:
            self._scroll_events(self._visible_event_count())

    def action_home(self) -> None:
        if self.state.focused_pane == "selected" and self.state.expanded_pane == "selected":
            if self.log_manager is None:
                self._jump_expanded_pane("selected", False)
            else:
                self._jump_selected_section(False)
        elif (
            self.state.focused_pane == "selected"
            and self._selected_inspector_active()
            and self._selected_logs_focused()
        ):
            self._jump_selected_section(False)
        elif self.state.focused_pane == "events":
            self.state.events_auto_follow = False
            self.state.events_scroll_offset = 0
            self._render_events()
        elif self.state.focused_pane == "resources":
            if self.state.expanded_pane == "resources":
                self._jump_expanded_pane("resources", False)
            else:
                row = self._selected_row()
                self.state.resource_scroll_offset = max(0, len(self.histories.get(row.uid, [])) - 1) if row else 0
                self._render_resources()

    def action_end(self) -> None:
        if self.state.focused_pane == "selected" and self.state.expanded_pane == "selected":
            if self.log_manager is None:
                self._jump_expanded_pane("selected", True)
            else:
                self._jump_selected_section(True)
        elif (
            self.state.focused_pane == "selected"
            and self._selected_inspector_active()
            and self._selected_logs_focused()
        ):
            self._jump_selected_section(True)
        elif self.state.focused_pane == "events":
            self.state.events_auto_follow = True
            self._render_events()
        elif self.state.focused_pane == "resources":
            if self.state.expanded_pane == "resources":
                self._jump_expanded_pane("resources", True)
            else:
                self.state.resource_scroll_offset = 0
                self._render_resources()

    def action_history_left(self) -> None:
        if self.state.focused_pane == "resources":
            self._scroll_history(1)

    def action_history_right(self) -> None:
        if self.state.focused_pane == "resources":
            self._scroll_history(-1)

    def action_cycle_resource_range(self) -> None:
        if self.state.focused_pane != "resources":
            return
        ranges = [60, 300, 600]
        current = self.state.resource_range_samples
        self.state.resource_range_samples = ranges[(ranges.index(current) + 1) % len(ranges)] if current in ranges else 60
        self.state.resource_scroll_offset = 0
        self._render_resources()

    def action_cycle_resource_zoom(self) -> None:
        if self.state.focused_pane != "resources":
            return
        zooms = [1, 2, 4, 8, 16]
        current = self.state.resource_zoom
        self.state.resource_zoom = zooms[(zooms.index(current) + 1) % len(zooms)] if current in zooms else 1
        self._render_resources()
        self._render_footer()

    def action_resource_zoom_in(self) -> None:
        if self.state.focused_pane != "resources":
            return
        self.state.resource_zoom = max(1, self.state.resource_zoom // 2)
        self._render_resources()
        self._render_footer()

    def action_resource_zoom_out(self) -> None:
        if self.state.focused_pane != "resources":
            return
        self.state.resource_zoom = min(16, self.state.resource_zoom * 2)
        self._render_resources()
        self._render_footer()

    def action_toggle_mark(self) -> None:
        row = self._selected_row()
        if not row:
            return
        if row.uid in self.state.marked_job_uids:
            self.state.marked_job_uids.remove(row.uid)
        else:
            self.state.marked_job_uids.add(row.uid)
        self._filter_rows()
        self._render_all()

    def action_mark_next(self) -> None:
        self.action_toggle_mark()
        self._move_cursor(1)

    def action_mark_all(self) -> None:
        self.state.marked_job_uids.update(row.uid for row in self.filtered_rows)
        self._render_all()

    def action_clear_marks(self) -> None:
        self.state.marked_job_uids.clear()
        self._filter_rows()
        self._render_all()

    def action_marked_only(self) -> None:
        self.state.filters["marked"] = "All" if self.state.filters["marked"] == "Marked" else "Marked"
        self._filter_rows()
        self._render_all()

    def action_search(self) -> None:
        control = self.query_one("#search-input", Input)
        control.placeholder = "Search events…" if self.state.focused_pane == "events" else "Search jobs…"
        control.value = self.event_search if self.state.focused_pane == "events" else self.state.search_query
        self.query_one("#controls").display = False
        control.display = True
        control.focus()

    def action_find_output(self) -> None:
        self.screen.clear_selection()
        target_id = "selected-terminal" if self._active_terminal() is not None else "selected-logs-scroll"
        self._output_search_target = target_id
        self.query_one("#output-search-bar").display = True
        control = self.query_one("#output-search-input", Input)
        control.focus()
        self._search_output(0, reset=True)

    def _close_output_search(self, *, restore_focus: bool = True) -> None:
        target_id = self._output_search_target
        if target_id is None:
            return
        self._output_search_target = None
        self._output_matches = []
        self._output_match_index = -1
        try:
            self.query_one("#output-search-bar").display = False
        except NoMatches:
            return
        for selector in ("#selected-logs-scroll", "#selected-terminal"):
            target = self.query_one(selector)
            target.search_query = ""
            target.search_match = None
            target.refresh()
        if restore_focus:
            self.set_focus(self.query_one(f"#{target_id}"), scroll_visible=False)
        self._sync_terminal_view()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "output-search-input" and self._output_search_target:
            self._search_output(0, reset=True)
            event.stop()

    def action_previous_output_match(self) -> None:
        self._search_output(-1)

    def _search_output(self, amount: int, *, reset: bool = False) -> None:
        if self._output_search_target is None:
            return
        target = self.query_one(f"#{self._output_search_target}")
        query = self.query_one("#output-search-input", Input).value
        if isinstance(target, SelectedJobScroll):
            lines = [line.text for line in target.lines]
        else:
            session = self._active_terminal()
            lines = session.render(cursor=False, scrollback=True).plain.split("\n") if session else []
        matches = output_matches(lines, query)
        old_match = self._output_matches[self._output_match_index] if self._output_matches and self._output_match_index >= 0 else None
        if reset:
            index = 0
        elif old_match in matches:
            index = matches.index(old_match) + amount
        else:
            index = 0 if amount >= 0 else -1
        self._output_matches = matches
        self._output_match_index = index % len(matches) if matches else -1
        target.search_query = query
        target.search_match = matches[self._output_match_index] if matches else None
        self.query_one("#output-search-count", Static).update(
            f"{self._output_match_index + 1}/{len(matches)}" if matches else ("No matches" if query else "Type to search")
        )
        if isinstance(target, SelectedJobScroll):
            self.state.logs_auto_follow = False if query else self.state.logs_auto_follow
            target.refresh()
        else:
            self._sync_terminal_view()
        if target.search_match:
            target.call_after_refresh(target.scroll_to, y=target.search_match[0], animate=False, force=True)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "output-search-input":
            self._search_output(1)
            event.stop()
            return
        if event.input.id != "search-input":
            return
        if "events" in event.input.placeholder.lower():
            self.event_search = event.value.strip()
        else:
            self.state.search_query = event.value.strip()
        event.input.display = False
        self.query_one("#controls").display = True
        self._filter_rows()
        self._focus(self.state.focused_pane)
        self._render_all()

    def action_cycle_status(self) -> None:
        values = ["All", "Running", "Pending", "Succeeded", "Failed", "Suspended"]
        current = self.state.filters["status"]
        self.state.filters["status"] = values[(values.index(current) + 1) % len(values)]
        self._filter_rows()
        self._render_all()

    def action_filters(self) -> None:
        self.push_screen(FilterDialog(self.state.filters, self.rows), self._filters_applied)

    def _filters_applied(self, filters: Optional[Dict[str, str]]) -> None:
        if filters is None:
            return
        self.state.filters = filters
        self._filter_rows()
        self._render_all()

    def action_cycle_sort(self) -> None:
        values = ["Age", "Name", "Status"]
        current = self.state.sort_field
        self.state.sort_field = values[(values.index(current) + 1) % len(values)]
        self.state.sort_direction = {
            "Age": "desc", "Name": "asc", "Status": "asc",
        }[self.state.sort_field]
        self._filter_rows()
        self._render_all()
        if self._persist_sort:
            try:
                self._persist_sort(self.state.sort_field, self.state.sort_direction)
            except (OSError, ValueError) as exc:
                self.notify(f"Could not save sort selection: {exc}", severity="error")

    def action_update_data(self) -> None:
        invalidate = getattr(self.collector, "invalidate", None)
        if invalidate:
            invalidate()
        self._request_update()

    def action_help(self) -> None:
        self.notify("Tab panes · v show/hide panes · 1/2/3 focus · Space mark · k/F9 kill marked · c clean succeeded Jobs within marked set · / search · z expand · r refresh · q quit", timeout=8)

    def action_panes(self) -> None:
        self.push_screen(PaneVisibilityDialog(self.state.hidden_panes), self._panes_selected)

    def _panes_selected(self, hidden: Optional[Set[str]]) -> None:
        if hidden is None:
            return
        self.state.hidden_panes = set(hidden)
        if self.state.focused_pane in hidden:
            self.state.focused_pane = "jobs"
        if self.state.expanded_pane in hidden:
            self.state.expanded_pane = None
        self._apply_layout()
        self._focus(self.state.focused_pane)
        self._render_all()
        self._request_update()
        if self._persist_hidden_panes:
            try:
                self._persist_hidden_panes(self.state.hidden_panes)
            except (OSError, ValueError) as exc:
                self.notify(f"Could not save pane visibility: {exc}", severity="error")

    def action_cleanup(self) -> None:
        marked_rows = [row for row in self.rows if row.uid in self.state.marked_job_uids]
        candidates = marked_rows or self.rows
        targets = [row for row in candidates if row.status == "Succeeded"]
        if not targets:
            message = "No marked succeeded Jobs to clean" if marked_rows else "No succeeded Jobs to clean"
            self.notify(message)
            return
        self.push_screen(
            CleanupDialog(
                targets,
                marked=bool(marked_rows),
                excluded_marked=len(marked_rows) - len(targets),
            ),
            lambda confirmed: self._cleanup_confirmed(confirmed, targets),
        )

    def _cleanup_confirmed(self, confirmed: bool, targets: List[JobUsage]) -> None:
        if confirmed:
            self._job_action_confirmed(("job", targets))

    def action_kill(self) -> None:
        selected = self._selected_row()
        targets = [row for row in self.rows if row.uid in self.state.marked_job_uids]
        if not targets and selected:
            targets = [selected]
        if not targets:
            return
        self.state.kill_dialog.update({"isOpen": True, "targets": [row.uid for row in targets]})
        self.push_screen(KillDialog(targets), self._job_action_confirmed)

    def _job_action_confirmed(self, result: Optional[Tuple[str, List[JobUsage]]]) -> None:
        self.state.kill_dialog["isOpen"] = False
        if not result:
            return
        action, rows = result

        def apply_action() -> None:
            succeeded = 0
            coder_succeeded = 0
            failures: List[str] = []
            for row in rows:
                if row.job.startswith("coder-") and action in {"job", "restart"}:
                    if self._coder_workspace_action is None:
                        failures.append(
                            f"{row.job}: Coder workspace actions are unavailable"
                        )
                        continue
                    try:
                        self._coder_workspace_action(
                            row.job,
                            "delete" if action == "job" else "restart",
                        )
                        succeeded += 1
                        coder_succeeded += 1
                    except Exception as exc:
                        detail = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                        failures.append(f"{row.job}: {detail}")
                    continue
                if action == "restart":
                    try:
                        fetched = subprocess.run(
                            ["kubectl", "get", "job", row.job, "--namespace", self.collector.namespace, "-o", "json"],
                            capture_output=True, text=True, timeout=20,
                        )
                        if fetched.returncode != 0:
                            failures.append(f"{row.job}: could not read Job manifest")
                            continue
                        manifest = _restart_job_manifest(json.loads(fetched.stdout), row.job, self.collector.namespace)
                        deleted = subprocess.run(
                            [
                                "kubectl", "delete", "job", row.job,
                                "--namespace", self.collector.namespace,
                                "--wait=true", "--timeout=30s",
                            ],
                            capture_output=True, text=True, timeout=40,
                        )
                        if deleted.returncode != 0:
                            failures.append(f"{row.job}: Kubernetes deletion failed")
                            continue
                        created = subprocess.run(
                            ["kubectl", "create", "-f", "-", "--namespace", self.collector.namespace],
                            input=json.dumps(manifest), capture_output=True, text=True, timeout=20,
                        )
                        if created.returncode == 0:
                            succeeded += 1
                        else:
                            failures.append(f"{row.job}: Kubernetes creation failed")
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        failures.append(f"{row.job}: {exc}")
                    continue
                command = [
                    "kubectl", "delete", "job", row.job, "--wait=false",
                    "--namespace", self.collector.namespace,
                ]
                try:
                    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
                    succeeded += int(result.returncode == 0)
                    if result.returncode != 0:
                        failures.append(f"{row.job}: Kubernetes deletion failed")
                except (OSError, subprocess.SubprocessError) as exc:
                    failures.append(f"{row.job}: {exc}")
            def finish() -> None:
                if action == "restart":
                    if succeeded == len(rows):
                        detail = f" {rows[0].job}" if succeeded == 1 else ""
                        self.notify(f"Restarted {succeeded} Job{'s' if succeeded != 1 else ''}{detail}")
                    else:
                        detail = f" · {failures[0]}" if failures else ""
                        self.notify(f"Restarted {succeeded} of {len(rows)} Jobs · {len(rows) - succeeded} failed{detail}", severity="error")
                elif succeeded == len(rows):
                    if coder_succeeded == len(rows):
                        self.notify(
                            f"Deleting {succeeded} Coder workspace"
                            f"{'s' if succeeded != 1 else ''} through Coder"
                        )
                    else:
                        self.notify(f"Deleted {succeeded} Job{'s' if succeeded != 1 else ''}")
                else:
                    detail = f" · {failures[0]}" if failures else ""
                    self.notify(f"Deleted {succeeded} of {len(rows)} Jobs · {len(rows) - succeeded} failed{detail}", severity="error")
                invalidate = getattr(self.collector, "invalidate", None)
                if invalidate and getattr(self.collector, "inventory_source", None) is None:
                    invalidate()
                self._request_update()
            self.call_from_thread(finish)

        threading.Thread(target=apply_action, name="falcon-job-action", daemon=True).start()
