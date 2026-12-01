"""GUI helpers for RAVEE.

The original cluster-selection dialog is retained. Video labeling is presented
in one Tkinter window with an embedded OpenCV video preview.
"""

import tkinter as tk
from tkinter import ttk, messagebox
from queue import Empty
from threading import Thread
from label_suggester import suggest_activity  # RAVEE_LABEL_SUGGESTER_INTEGRATED
from batch_label_suggester import suggest_all_activities
from gemini_runtime import redact_text
from ai_providers import provider_status
from gui.ai_upload import UploadConsent

import cv2
from PIL import Image, ImageTk
from gui.theme import COLORS, apply_theme, fit_window, style_text, workspace_header
from gui.quota_recovery import QuotaRecovery
from gui.lifecycle import WindowLifetime, WorkerInbox, AIJob, run_ai_job, new_window


# Different cluster numbers offered by FINCH
OPTIONS = ["No options available"]

# Number of clusters selected by the user
NUM_CLUSTER = 0

# Labels consumed by toolbox/main.py. Keys are 1-based segment indices.
LABEL = {}
counter = 1


def uncommitted_segments(labels, drafts, count):
    """Zero-based segments whose current draft still needs explicit Commit."""
    return [i for i in range(count)
            if not labels.get(i + 1, '').strip()
            or labels.get(i + 1) != drafts.get(i, labels.get(i + 1, ''))]


def _unpack_suggestion(value):
    """Normalize a label suggestion (str or {'label', 'alternatives'}) to (top1, alternatives)."""
    if isinstance(value, dict):
        top1 = str(value.get("label", "")).strip()
        raw_alts = value.get("alternatives") or []
    elif isinstance(value, str):
        top1 = value.strip()
        raw_alts = []
    else:
        return "", []
    seen = {top1.casefold()} if top1 else set()
    alts = []
    for item in raw_alts:
        if not isinstance(item, str):
            continue
        cleaned = " ".join(item.split())
        if cleaned and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            alts.append(cleaned)
    return top1, alts[:2]


def _dropdown_values(top1, alts):
    """Build ordered Combobox dropdown values: [top1] + unique non-empty alternatives."""
    if not top1:
        return []
    return [top1] + [alt for alt in alts if alt and alt != top1]


def popupmsg(msg, title):
    """Show a simple modal information window."""
    root = new_window()
    lifetime = WindowLifetime(root)
    apply_theme(root)
    root.title(title)
    root.resizable(False, False)
    root.transient()

    label = ttk.Label(root, text=msg, padding=16, wraplength=420)
    label.pack(fill="x")
    button = ttk.Button(root, text="OK", command=lifetime.request_close)
    button.pack(pady=(0, 12))

    root.update_idletasks()
    x = (root.winfo_screenwidth() - root.winfo_width()) // 2
    y = (root.winfo_screenheight() - root.winfo_height()) // 2
    root.geometry(f"+{x}+{y}")
    try:
        root.mainloop()
    finally:
        lifetime.destroy()


def inputboxList():
    """Let the user choose one of the available cluster granularities."""
    global NUM_CLUSTER

    root = new_window()
    lifetime = WindowLifetime(root)
    apply_theme(root)
    root.title("RAVEE - Select granularity")
    root.resizable(False, False)

    frame = ttk.Frame(root, padding=24)
    frame.pack(fill="both", expand=True)

    ttk.Label(frame, text="RAVEE   /   Setup", style="Brand.TLabel").pack(anchor="w")
    ttk.Label(frame, text="Choose granularity", style="Title.TLabel").pack(anchor="w", pady=(10, 12))

    ttk.Label(
        frame,
        text="Select the number of clusters to inspect:",
    ).pack(anchor="w", pady=(0, 8))

    display = lifetime.variable(tk.StringVar, value=str(OPTIONS[0]))

    dropdown = ttk.OptionMenu(
        frame,
        display,
        str(OPTIONS[0]),
        *[str(x) for x in OPTIONS]
    )
    dropdown.pack(fill="x", pady=(0, 12))

    def confirm():
        global NUM_CLUSTER  # THÊM DÒNG NÀY

        NUM_CLUSTER = display.get()

        print("Selected cluster count:", NUM_CLUSTER)

        lifetime.request_close()

    ttk.Button(
        frame,
        text="Continue",
        style="Primary.TButton",
        command=confirm
    ).pack(fill="x")

    root.update_idletasks()

    x = (root.winfo_screenwidth() - root.winfo_width()) // 2
    y = (root.winfo_screenheight() - root.winfo_height()) // 2

    root.geometry(f"+{x}+{y}")
    try:
        root.mainloop()
    finally:
        lifetime.destroy()

def setOptions(options):
    """Set the cluster-count options displayed in inputboxList."""
    global OPTIONS
    OPTIONS = list(options) if options is not None else ["No options available"]
    if not OPTIONS:
        OPTIONS = ["No options available"]


def inputboxLine():
    """Legacy single-label dialog, retained for compatibility."""
    global LABEL, counter

    root = new_window()
    lifetime = WindowLifetime(root)
    apply_theme(root)
    root.title("RAVEE - Activity label")
    root.resizable(False, False)

    frame = ttk.Frame(root, padding=12)
    frame.pack(fill="both", expand=True)

    ttk.Label(frame, text="Activity label:").pack(anchor="w")
    text_box = tk.Text(frame, height=3, width=34, wrap="word")
    style_text(text_box)
    text_box.pack(fill="both", expand=True, pady=8)

    def commit():
        value = text_box.get("1.0", "end-1c").strip()
        if not value:
            messagebox.showwarning("Missing label", "Enter an activity label first.", parent=root)
            return
        LABEL[counter] = value
        counter += 1
        text_box.delete("1.0", "end")

    buttons = ttk.Frame(frame)
    buttons.pack(fill="x")
    ttk.Button(buttons, text="Commit", style="Primary.TButton", command=commit).pack(side="left", expand=True, fill="x")
    ttk.Button(buttons, text="Exit", command=lifetime.request_close).pack(side="left", expand=True, fill="x", padx=(8, 0))
    try:
        root.mainloop()
    finally:
        lifetime.destroy()


def label_video_clusters(video_path, segments):
    """Display and label all video segments in one Tkinter window.

    Parameters
    ----------
    video_path : str
        Path to the video being labeled.
    segments : list[dict]
        Each item must contain ``cluster_id``, ``start_frame`` and ``end_frame``.

    Labels are stored in the global LABEL dictionary with 1-based keys so the
    existing main.py / extractLog workflow can consume them unchanged.
    """
    global LABEL, counter

    if not segments:
        raise ValueError("No video segments were supplied for labeling.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    playback_delay = max(15, int(1000 / fps))

    # Start a fresh labeling session. Labels are keyed by segment order,
    # not by the cluster ID, because the same cluster may occur more than once.
    LABEL.clear()
    counter = 1

    root = new_window()
    lifetime = WindowLifetime(root)
    apply_theme(root)
    root.title("RAVEE - Segment Activity Labeling")
    fit_window(root, 1240, 820, 980, 640)

    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)

    header = workspace_header(root, "Label video segments",
        "Preview each segment, name the activity, then save your label.", "01  /  Segment labels")
    progress_text = lifetime.variable(tk.StringVar, value=f"0 / {len(segments)} labeled")
    ttk.Label(header, textvariable=progress_text, style="Muted.TLabel").grid(row=1, column=1, sticky="e")

    body = ttk.Frame(root, padding=(24, 0, 24, 16))
    body.grid(row=1, column=0, sticky="nsew")
    body.columnconfigure(0, weight=3, minsize=380)
    body.columnconfigure(1, weight=2, minsize=370)
    body.rowconfigure(0, weight=1)

    # Left side: embedded video preview and playback controls.
    video_panel = ttk.Frame(body, style="Card.TFrame", padding=16)
    video_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
    video_panel.columnconfigure(0, weight=1)
    video_panel.rowconfigure(1, weight=1)
    ttk.Label(video_panel, text="Video preview", style="Section.TLabel").grid(
        row=0, column=0, sticky="w", pady=(0, 12))

    video_label = tk.Label(
        video_panel,
        text="Loading video...",
        bg=COLORS["preview"],
        fg=COLORS["surface"],
        width=1, height=1,
        font=("Segoe UI", 12),
        anchor="center",
    )
    video_label.grid(row=1, column=0, sticky="nsew")

    video_status = lifetime.variable(tk.StringVar, value="Frame: -")
    ttk.Label(video_panel, textvariable=video_status, style="CardMuted.TLabel").grid(row=2, column=0, sticky="w", pady=(8, 2))

    playback_controls = ttk.Frame(video_panel, style="Card.TFrame")
    playback_controls.grid(row=3, column=0, sticky="ew", pady=(8, 0))
    ttk.Label(playback_controls, text="Space  Play / pause     |     Left / right  Browse",
              style="CardMuted.TLabel").pack(anchor="w")

    # Right side: cluster details, label editor and segment overview.
    side = ttk.Frame(body, style="Card.TFrame", padding=16)
    side.grid(row=0, column=1, sticky="nsew")
    side.columnconfigure(0, weight=1)

    cluster_title = lifetime.variable(tk.StringVar)
    cluster_range = lifetime.variable(tk.StringVar)
    ttk.Label(side, text="Current segment", style="Section.TLabel").grid(row=0, column=0, sticky="w")
    ttk.Label(side, textvariable=cluster_title, style="Card.TLabel", font=("Segoe UI", 16, "bold")).grid(row=1, column=0, sticky="w", pady=(4, 0))
    ttk.Label(side, textvariable=cluster_range, style="CardMuted.TLabel").grid(row=2, column=0, sticky="w", pady=(0, 12))

    ttk.Label(side, text="Activity label", style="Section.TLabel").grid(row=3, column=0, sticky="w")
    use_batch_button = ttk.Button(side, text="Use batch suggestion", state="disabled")
    use_batch_button.grid(row=3, column=0, sticky="e", pady=(0, 4))
    label_entry = ttk.Combobox(side, state="normal", values=[])
    label_entry.grid(row=4, column=0, sticky="new", pady=(5, 8))

    label_status = lifetime.variable(tk.StringVar, value="Not saved")
    ttk.Label(side, textvariable=label_status, style="CardMuted.TLabel").grid(row=5, column=0, sticky="w", pady=(0, 8))

    action_button = ttk.Button(side, text="Commit & Next", style="Primary.TButton")
    action_button.grid(row=6, column=0, sticky="ew", pady=(0, 6))

    navigation = ttk.Frame(side, style="Card.TFrame")
    navigation.grid(row=7, column=0, sticky="ew", pady=(0, 12))
    navigation.columnconfigure(0, weight=1)
    navigation.columnconfigure(1, weight=1)
    previous_button = ttk.Button(navigation, text="Previous")
    previous_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
    play_button = ttk.Button(navigation, text="Play")
    play_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
    suggestion_controls = ttk.Frame(navigation, style="Card.TFrame")
    suggestion_controls.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
    suggestion_controls.columnconfigure(0, weight=1)
    suggestion_controls.columnconfigure(1, weight=1)
    suggest_button = ttk.Button(suggestion_controls, text="Suggest label")
    suggest_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
    suggest_all_button = ttk.Button(suggestion_controls, text="Suggest All")
    suggest_all_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
    refresh_button = ttk.Button(suggestion_controls, text="Refresh label")
    refresh_button.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(6, 0))
    refresh_all_button = ttk.Button(suggestion_controls, text="Refresh All")
    refresh_all_button.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(6, 0))

    ttk.Label(side, text="Segment overview", style="Section.TLabel").grid(row=8, column=0, sticky="w", pady=(0, 5))
    tree = ttk.Treeview(
        side,
        columns=("cluster", "frames", "status", "batch"),
        show="headings",
        height=11,
        selectmode="browse",
    )
    tree.heading("cluster", text="Cluster")
    tree.heading("frames", text="Frames")
    tree.heading("status", text="Status")
    tree.heading("batch", text="Batch suggestion")
    tree.column("cluster", width=65, anchor="center")
    tree.column("frames", width=90, anchor="center")
    tree.column("status", width=75, anchor="center")
    tree.column("batch", width=155, minwidth=100, anchor="w")
    tree.tag_configure("alternate", background=COLORS['stripe'])
    tree.grid(row=9, column=0, sticky="nsew")
    side.rowconfigure(9, weight=1)

    tree_scroll = ttk.Scrollbar(side, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=tree_scroll.set)
    tree_scroll.grid(row=9, column=1, sticky="ns")

    suggestion_text = lifetime.variable(tk.StringVar, value="Click Suggest label for an AI suggestion.")
    suggestion_status = ttk.Label(side, textvariable=suggestion_text,
                                  style="CardMuted.TLabel", wraplength=340)
    suggestion_status.grid(row=10, column=0, sticky="w", pady=(6, 0))
    batch_text = lifetime.variable(tk.StringVar, value="Suggest All proposes labels for every segment in one request.")
    ai_status = ttk.Label(side, text=provider_status('label'), style='CardMuted.TLabel', wraplength=340)
    ai_status.grid(row=11, column=0, sticky='w', pady=(4, 0))
    upload_consent = UploadConsent(root, timers=lifetime)

    footer = ttk.Frame(root, padding=(24, 0, 24, 16))
    footer.grid(row=2, column=0, sticky="ew")
    footer.columnconfigure(0, weight=1)
    progress_bar = ttk.Progressbar(footer, maximum=len(segments), mode="determinate")
    progress_bar.grid(row=0, column=0, sticky="ew")

    current_index = 0
    current_frame = int(segments[0]["start_frame"])
    playing = False
    after_id = None
    suggestions = {}  # segment index -> top-1 proposed text (not committed)
    batch_suggestions = {}  # Separate from individual V3; never written to LABEL.
    suggestion_alternatives = {}  # segment index -> list[str] of alternative labels
    batch_alternatives = {}  # segment index -> list[str] of batch alternative labels
    auto_filled = {}  # segment index -> (source, text) for untouched AI auto-fills
    batch_pending = False
    batch_refresh = False
    suggestion_queue = WorkerInbox()
    pending_suggestion = None
    pending_refresh = False
    ai_scope = provider_status('label')
    suggestion_scopes = {ai_scope: (suggestions, batch_suggestions, suggestion_alternatives, batch_alternatives)}

    def sync_ai_scope():
        nonlocal ai_scope, suggestions, batch_suggestions, suggestion_alternatives, batch_alternatives
        # A pending worker finishes into its original proposal dictionaries.
        # Switching provider/model never clears drafts or committed labels.
        if lifetime.closed or pending_suggestion is not None or batch_pending:
            return
        selected = provider_status('label')
        if selected != ai_scope:
            ai_scope = selected
            suggestions, batch_suggestions, suggestion_alternatives, batch_alternatives = (
                suggestion_scopes.setdefault(ai_scope, ({}, {}, {}, {}))
            )
            update_progress_and_tree()
            sync_combobox_for_current(auto_fill=False)
        ai_status.configure(text=ai_scope)
    preview_image = None

    def segment_at(index):
        return segments[index]

    def label_is_saved(index):
        value = LABEL.get(index + 1, "")
        return bool(value.strip()) and value == drafts.get(index, value)

    drafts = {i: LABEL.get(i + 1, "") for i in range(len(segments))}

    def update_progress_and_tree():
        saved_count = sum(
            1 for i in range(len(segments))
            if bool(LABEL.get(i + 1, "").strip()) and LABEL.get(i + 1) == drafts.get(i, LABEL.get(i + 1, ""))
        )
        progress_text.set(f"{saved_count} / {len(segments)} labeled")
        progress_bar.configure(value=saved_count)

        for i, seg in enumerate(segments):
            saved = bool(LABEL.get(i + 1, "").strip()) and LABEL.get(i + 1) == drafts.get(i, LABEL.get(i + 1, ""))
            status = "Saved" if saved else ("Editing" if i == current_index else "Pending")
            tree.item(
                str(i),
                values=(
                    str(seg["cluster_id"]),
                    f'{seg["start_frame"]}-{seg["end_frame"]}',
                    status,
                    batch_suggestions.get(i, ""),
                ),
            )

        current_saved = label_is_saved(current_index)
        label_status.set("Saved" if current_saved else "Not saved")

    def resize_preview(_event=None):
        if preview_image is None:
            return
        image = preview_image.copy()
        # Fit the frame inside the preview without changing its aspect ratio.
        max_width = max(video_label.winfo_width(), 1)
        max_height = max(video_label.winfo_height(), 1)
        image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        photo = lifetime.image(ImageTk.PhotoImage(image=image, master=root))
        video_label.configure(image=photo, text="")
        video_label.image = photo

    def render_frame(frame, frame_number):
        nonlocal preview_image
        preview_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        resize_preview()
        video_status.set(f"Frame: {frame_number}")

    def stop_playback():
        nonlocal playing, after_id
        playing = False
        if after_id is not None:
            lifetime.cancel(after_id)
            after_id = None
        if not lifetime.destroyed:
            play_button.configure(text="Play")

    def show_segment_first_frame():
        nonlocal current_frame, preview_image
        seg = segment_at(current_index)
        start_frame = int(seg["start_frame"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ret, frame = cap.read()
        if not ret:
            preview_image = None
            video_label.configure(image="", text=f"Could not read frame {start_frame}")
            video_label.image = None
            video_status.set(f"Frame: {start_frame} (unavailable)")
            current_frame = start_frame
            return
        current_frame = start_frame
        render_frame(frame, current_frame)

    def play_next_frame():
        nonlocal after_id, current_frame, playing
        if lifetime.closed or not playing:
            return

        seg = segment_at(current_index)
        next_frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if next_frame_number > int(seg["end_frame"]):
            stop_playback()
            return

        ret, frame = cap.read()
        if not ret:
            stop_playback()
            return

        current_frame = next_frame_number
        render_frame(frame, current_frame)
        after_id = lifetime.after(playback_delay, play_next_frame)

    def toggle_playback():
        nonlocal playing
        if playing:
            stop_playback()
            return

        seg = segment_at(current_index)
        if current_frame >= int(seg["end_frame"]):
            show_segment_first_frame()

        playing = True
        play_button.configure(text="Pause")
        play_next_frame()

    def save_current_draft():
        drafts[current_index] = label_entry.get().strip()

    def sync_combobox_for_current(*, prefer=None, auto_fill=False, force_fill=False, previous_top1=None):
        source = None
        top1, alts = "", []
        if prefer == "batch" and current_index in batch_suggestions:
            source, top1, alts = "batch", batch_suggestions[current_index], batch_alternatives.get(current_index, [])
        elif prefer == "individual" and current_index in suggestions:
            source, top1, alts = "individual", suggestions[current_index], suggestion_alternatives.get(current_index, [])
        elif current_index in suggestions:
            source, top1, alts = "individual", suggestions[current_index], suggestion_alternatives.get(current_index, [])
        elif current_index in batch_suggestions:
            source, top1, alts = "batch", batch_suggestions[current_index], batch_alternatives.get(current_index, [])
        values = _dropdown_values(top1, alts)
        label_entry.configure(values=values)
        if not top1 or not (auto_fill or force_fill):
            return
        current_text = label_entry.get().strip()
        is_untouched_autofill = (
            current_text != ""
            and auto_filled.get(current_index) == (source, current_text)
            and (previous_top1 is None or current_text == previous_top1)
            and not label_is_saved(current_index)
        )
        if force_fill or not current_text or is_untouched_autofill:
            label_entry.set(top1)
            label_entry.icursor("end")
            if force_fill:
                auto_filled.pop(current_index, None)
            else:
                auto_filled[current_index] = (source, top1)
            save_current_draft()
            update_progress_and_tree()

    def update_suggestion_ui():
        sync_ai_scope()
        busy = pending_suggestion is not None or batch_pending
        ai_disabled = busy or recovery.disabled
        suggest_all_button.configure(state="disabled" if ai_disabled else "normal")
        refresh_button.configure(state="disabled" if ai_disabled else "normal")
        refresh_all_button.configure(state="disabled" if ai_disabled else "normal")
        use_batch_button.configure(state="normal" if current_index in batch_suggestions else "disabled")
        # Share the status area to leave room for the scrollable segment list.
        suggestion_status.configure(textvariable=batch_text if batch_pending or
            (current_index in batch_suggestions and pending_suggestion is None) else suggestion_text)
        if current_index in batch_suggestions:
            batch_text.set(f"Batch suggestion: {batch_suggestions[current_index]} (review before committing)")
        if batch_pending:
            suggest_button.configure(text="Suggest label", state="disabled")
        elif pending_suggestion is not None:
            suggest_button.configure(text="Suggesting...", state="disabled")
            suggestion_text.set(
                ("Refreshing this segment..." if pending_refresh else "Analyzing this segment...")
                if pending_suggestion == current_index
                else ("AI is refreshing another segment..." if pending_refresh else "AI is analyzing another segment...")
            )
        elif current_index in suggestions:
            suggest_button.configure(text="Use suggestion", state="normal")
            suggestion_text.set(f"AI suggestion: {suggestions[current_index]}")
        elif recovery.disabled:
            suggest_button.configure(text="AI disabled for this review", state="disabled")
            suggestion_text.set("Manual labeling is available. Completed suggestions are preserved.")
        else:
            suggest_button.configure(text="Suggest label", state="normal")
            suggestion_text.set("Click Suggest label to generate a suggestion.")

    def request_suggestion(force_refresh=False):
        nonlocal pending_suggestion, pending_refresh
        if lifetime.closed or pending_suggestion is not None or batch_pending:
            return
        sync_ai_scope()
        index = current_index
        if not force_refresh and index in suggestions:
            # The user explicitly chooses to put the suggestion in the entry;
            # Commit & Next remains the only action that stores a LABEL.
            sync_combobox_for_current(prefer="individual", force_fill=True)
            label_entry.focus_set()
            suggestion_text.set("Suggestion inserted. Review and click Commit & Next.")
            suggestion_status.configure(textvariable=suggestion_text)
            return
        if recovery.disabled:
            return

        save_current_draft()
        pending_suggestion = index
        pending_refresh = bool(force_refresh)
        update_suggestion_ui()
        segment = segment_at(index)

        job = AIJob(suggest_activity,
                    (video_path, int(segment["start_frame"]), int(segment["end_frame"])),
                    dict(on_daily_quota=recovery.handle_quota, on_upload=upload_consent.authorize,
                         include_alternatives=True, force_refresh=bool(force_refresh)),
                    index, index)
        Thread(target=run_ai_job, args=(job, suggestion_queue), daemon=True).start()

    def request_all_suggestions(force_refresh=False):
        nonlocal batch_pending, batch_refresh
        if lifetime.closed or batch_pending or pending_suggestion is not None or recovery.disabled:
            return
        sync_ai_scope()
        save_current_draft()
        batch_pending = True
        batch_refresh = bool(force_refresh)
        update_suggestion_ui()
        batch_text.set(
            f"Refreshing suggestions for all {len(segments)} segments..."
            if force_refresh else f"Preparing suggestions for all {len(segments)} segments..."
        )
        # Freeze IDs/boundaries on the UI thread; workers never read widgets.
        boundaries = [dict(segment_id=i + 1, start_frame=int(segment['start_frame']),
                           end_frame=int(segment['end_frame'])) for i, segment in enumerate(segments)]

        job = AIJob(suggest_all_activities, (video_path, boundaries),
                    dict(on_daily_quota=recovery.handle_quota, on_upload=upload_consent.authorize,
                         include_alternatives=True, force_refresh=bool(force_refresh)),
                    'batch', 'batch', progress_tag='batch_progress')
        Thread(target=run_ai_job, args=(job, suggestion_queue), daemon=True).start()

    def use_batch_suggestion():
        sync_ai_scope()
        update_suggestion_ui()
        if current_index not in batch_suggestions:
            return
        sync_combobox_for_current(prefer="batch", force_fill=True)
        label_entry.focus_set()
        batch_text.set('Batch suggestion inserted. Review and click Commit & Next.')
        suggestion_status.configure(textvariable=batch_text)

    def poll_suggestions():
        nonlocal pending_suggestion, pending_refresh, batch_pending, batch_refresh
        if lifetime.closed:
            return
        try:
            while True:
                index, label, error = suggestion_queue.get_nowait()
                if index == 'batch_progress':
                    batch_text.set(label)
                    continue
                if index == 'batch':
                    completed_scope = ai_scope
                    was_refresh = batch_refresh
                    batch_pending = False
                    batch_refresh = False
                    prev_batch_top1 = batch_suggestions.get(current_index)
                    if label is not None:
                        for identifier, value in label.items():
                            top1, alts = _unpack_suggestion(value)
                            if top1:
                                batch_suggestions[identifier - 1] = top1
                                batch_alternatives[identifier - 1] = alts
                        update_progress_and_tree()
                    update_suggestion_ui()
                    if label is not None and completed_scope == ai_scope and current_index in batch_suggestions:
                        sync_combobox_for_current(prefer="batch", auto_fill=True, previous_top1=prev_batch_top1)
                    suggestion_status.configure(textvariable=batch_text)
                    batch_text.set('Suggest All unavailable; your labels and drafts are preserved. ' + error
                                   if error else (
                                       f'{len(batch_suggestions)} refreshed batch suggestions ready. '
                                       if was_refresh else f'{len(batch_suggestions)} batch suggestions ready. '
                                   ) + 'Select a segment and use its batch suggestion when ready; nothing was committed.')
                    if completed_scope != ai_scope:
                        batch_text.set('Completed suggestions retained for ' + completed_scope +
                                       '. Request suggestions for the newly selected provider/model.')
                    continue
                completed_scope = ai_scope
                pending_suggestion = None
                pending_refresh = False
                prev_top1 = suggestions.get(index)
                top1, alts = _unpack_suggestion(label) if label else ("", [])
                if top1:
                    suggestions[index] = top1
                    suggestion_alternatives[index] = alts
                update_suggestion_ui()
                if index == current_index and completed_scope == ai_scope:
                    if error:
                        suggestion_status.configure(textvariable=suggestion_text)
                        suggestion_text.set(
                            "AI unavailable; manual labeling still works. " + error[:160]
                        )
                    elif top1:
                        sync_combobox_for_current(prefer="individual", auto_fill=True, previous_top1=prev_top1)
                        suggestion_status.configure(textvariable=suggestion_text)
        except Empty:
            pass
        lifetime.after(150, poll_suggestions)

    def go_to_segment(index):
        nonlocal current_index
        if index < 0 or index >= len(segments):
            return

        save_current_draft()
        stop_playback()
        current_index = index
        seg = segment_at(current_index)

        cluster_title.set(f'Segment {current_index + 1} of {len(segments)}')
        cluster_range.set(f'Cluster {seg["cluster_id"]}   /   Frames {seg["start_frame"]} – {seg["end_frame"]}')

        label_entry.delete(0, "end")
        label_entry.insert(0, drafts.get(current_index, LABEL.get(current_index + 1, "")))
        previous_button.configure(state="normal" if current_index > 0 else "disabled")
        action_button.configure(text="Commit & Finish" if current_index == len(segments) - 1 else "Commit & Next")

        tree.selection_set(str(current_index))
        tree.see(str(current_index))
        show_segment_first_frame()
        update_progress_and_tree()
        update_suggestion_ui()
        sync_combobox_for_current(auto_fill=True)
        label_entry.focus_set()

    def commit_and_next():
        global counter
        value = label_entry.get().strip()
        if not value:
            messagebox.showwarning(
                "Missing activity label",
                "Enter an activity label before continuing.",
                parent=root,
            )
            label_entry.focus_set()
            return

        drafts[current_index] = value
        LABEL[current_index + 1] = value
        counter = len(LABEL) + 1
        update_progress_and_tree()

        if current_index < len(segments) - 1:
            go_to_segment(current_index + 1)
            return

        missing = uncommitted_segments(LABEL, drafts, len(segments))
        if missing:
            messagebox.showinfo(
                "Labels remaining",
                "The last segment is saved. Review and commit the remaining label edits.",
                parent=root,
            )
            go_to_segment(missing[0])
            return

        messagebox.showinfo(
            "Labeling complete",
            f"All {len(segments)} video segments have been labeled.",
            parent=root,
        )
        lifetime.request_close()

    def go_previous():
        if current_index > 0:
            go_to_segment(current_index - 1)

    def on_tree_double_click(_event=None):
        selected = tree.selection()
        if selected:
            try:
                go_to_segment(int(selected[0]))
            except (ValueError, IndexError):
                pass

    def on_entry_change(_event=None):
        auto_filled.pop(current_index, None)
        save_current_draft()
        if not drafts[current_index]:
            label_entry.configure(values=[])
        update_progress_and_tree()

    def on_combobox_selected(_event=None):
        auto_filled.pop(current_index, None)
        save_current_draft()
        update_progress_and_tree()
        label_entry.icursor("end")

    def on_space(event):
        if root.focus_get() == label_entry:
            return None
        toggle_playback()
        return "break"

    def on_left(_event=None):
        if root.focus_get() == label_entry:
            return None
        go_previous()
        return "break"

    def on_right(_event=None):
        if root.focus_get() == label_entry:
            return None
        # Arrow-right previews the next segment; it does not commit a label.
        if current_index < len(segments) - 1:
            go_to_segment(current_index + 1)
        return "break"

    def on_enter(_event=None):
        commit_and_next()
        return "break"

    def on_close():
        save_current_draft()
        missing = uncommitted_segments(LABEL, drafts, len(segments))
        if missing:
            messagebox.showwarning(
                "Labeling incomplete",
                f"There are {len(missing)} unlabeled segments. Use Commit & Next to finish labeling before closing.",
                parent=root,
            )
            return
        lifetime.request_close()

    def show_quota_status(message):
        (batch_text if batch_pending else suggestion_text).set(message)

    recovery = QuotaRecovery(root, timers=lifetime,
        on_pause=lambda: show_quota_status('AI provider quota exhausted. Request paused; manual labeling is available.'),
        on_decision=lambda action: show_quota_status({
            'manual': 'Further AI requests disabled. Continue labeling manually.',
            'cancel': 'Pending AI request cancelled. Your labels and drafts are preserved.',
            'select': 'Resuming the pending AI request with the selected project.'}[action]))
    previous_button.configure(command=go_previous)
    play_button.configure(command=toggle_playback)
    suggest_button.configure(command=request_suggestion)
    suggest_all_button.configure(command=request_all_suggestions)
    refresh_button.configure(command=lambda: request_suggestion(force_refresh=True))
    refresh_all_button.configure(command=lambda: request_all_suggestions(force_refresh=True))
    use_batch_button.configure(command=use_batch_suggestion)
    action_button.configure(command=commit_and_next)
    video_label.bind("<Configure>", resize_preview)
    tree.bind("<Double-1>", on_tree_double_click)
    label_entry.bind("<KeyRelease>", on_entry_change)
    label_entry.bind("<<ComboboxSelected>>", on_combobox_selected)
    root.bind("<space>", on_space)
    root.bind("<Left>", on_left)
    root.bind("<Right>", on_right)
    root.bind("<Return>", on_enter)
    root.protocol("WM_DELETE_WINDOW", on_close)

    # Populate the segment overview before entering the event loop.
    for i, seg in enumerate(segments):
        tree.insert(
            "",
            "end",
            iid=str(i),
            tags=("alternate",) if i % 2 else (),
            values=(str(seg["cluster_id"]), f'{seg["start_frame"]}-{seg["end_frame"]}', "Pending", ""),
        )

    root.update_idletasks()
    go_to_segment(0)
    lifetime.after(150, poll_suggestions)
    try:
        root.mainloop()
    finally:
        lifetime.close()
        suggestion_queue.close()
        recovery.close()
        upload_consent.close()
        stop_playback()
        cap.release()
        lifetime.destroy()

    # The existing main.py expects a label for every segment.
    missing = [i + 1 for i in uncommitted_segments(LABEL, drafts, len(segments))]
    if missing:
        raise RuntimeError(
            "Labeling window closed before all segments were labeled. "
            f"Missing segment indices: {missing}"
        )

    counter = len(LABEL) + 1
