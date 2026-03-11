"""
app.py  —  AI-Based Fake Profile Detection System
Improvements:
  • Animated loading spinner on predict
  • Detailed result breakdown card
  • Collapsible inline JSON paste panel
"""

import tkinter as tk
from tkinter import ttk, messagebox
import pickle, json, os, csv
import numpy as np
from datetime import datetime
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ── Colours ──────────────────────────────────────────────────────────
BG        = "#1a1a2e"
CARD      = "#16213e"
CARD2     = "#0d1b2a"
ACCENT    = "#e94560"
ACCENT2   = "#0f3460"
TEXT      = "#eaeaea"
MUTED     = "#8892a4"
SUCCESS   = "#00d26a"
WARNING   = "#f5a623"
INFO      = "#4fc3f7"
FONT_HEAD = ("Segoe UI", 22, "bold")
FONT_SUB  = ("Segoe UI", 12)
FONT_BODY = ("Segoe UI", 11)
FONT_TINY = ("Segoe UI", 9)
FONT_MONO = ("Courier New", 10)

MODEL_PATH = "models/best_model.pkl"
META_PATH  = "models/metadata.json"
LOG_PATH   = "prediction_log.csv"

FIELDS = [
    ("Has Profile Picture?",      "profile pic",          "bool"),
    ("Nums in Username (ratio)",  "nums/length username", "float"),
    ("Full Name Word Count",      "fullname words",       "int"),
    ("Nums in Full Name (ratio)", "nums/length fullname", "float"),
    ("Name Equals Username?",     "name==username",       "bool"),
    ("Bio / Description Length",  "description length",   "int"),
    ("Has External URL?",         "external URL",         "bool"),
    ("Private Account?",          "private",              "bool"),
    ("Number of Posts",           "#posts",               "int"),
    ("Number of Followers",       "#followers",           "int"),
    ("Number of Following",       "#follows",             "int"),
]

# ════════════════════════════════════════════════════════════════════
class FakeProfileApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI-Based Fake Profile & Bot Detection System")
        self.geometry("1160x800")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(960, 700)

        self._spinner_frames = ["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]
        self._spinner_idx    = 0
        self._spinner_job    = None

        self._load_model()
        self._build_header()
        self._build_tabs()
        self._build_statusbar()

    # ── Model ─────────────────────────────────────────────────────
    def _load_model(self):
        try:
            with open(MODEL_PATH, "rb") as f:
                self.model = pickle.load(f)
            with open(META_PATH) as f:
                self.meta = json.load(f)
            self.features   = self.meta["features"]
            self.model_name = self.meta["best_model_name"]
            self.loaded_ok  = True
        except FileNotFoundError:
            self.loaded_ok  = False
            self.model_name = "Not loaded"

    # ── Header ────────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=ACCENT2, pady=12)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🔍  AI Fake Profile & Bot Detection",
                 font=FONT_HEAD, bg=ACCENT2, fg=TEXT).pack(side="left", padx=24)
        color = SUCCESS if self.loaded_ok else ACCENT
        label = f"● Model: {self.model_name}" if self.loaded_ok else "⚠ Model not loaded"
        tk.Label(hdr, text=label, font=FONT_TINY, bg=ACCENT2, fg=color).pack(side="right", padx=24)

    # ── Tabs ──────────────────────────────────────────────────────
    def _build_tabs(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook",     background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=CARD, foreground=MUTED,
                         padding=[18, 8], font=FONT_SUB)
        style.map("TNotebook.Tab",
                  background=[("selected", ACCENT2)],
                  foreground=[("selected", TEXT)])

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=16, pady=(8, 0))

        self.tab_predict = tk.Frame(self.tabs, bg=BG)
        self.tab_charts  = tk.Frame(self.tabs, bg=BG)
        self.tab_history = tk.Frame(self.tabs, bg=BG)
        self.tab_about   = tk.Frame(self.tabs, bg=BG)

        self.tabs.add(self.tab_predict, text="🔮  Predict")
        self.tabs.add(self.tab_charts,  text="📊  Model Analysis")
        self.tabs.add(self.tab_history, text="🕓  History")
        self.tabs.add(self.tab_about,   text="ℹ  About")

        self._build_predict_tab()
        self._build_charts_tab()
        self._build_history_tab()
        self._build_about_tab()

    # ══════════════════════════════════════════════════════════════
    # TAB 1 — PREDICT
    # ══════════════════════════════════════════════════════════════
    def _build_predict_tab(self):
        outer = tk.Frame(self.tab_predict, bg=BG)
        outer.pack(fill="both", expand=True, padx=20, pady=16)

        # ── LEFT ─────────────────────────────────────────────────
        left = tk.Frame(outer, bg=CARD)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        title_row = tk.Frame(left, bg=CARD)
        title_row.pack(fill="x", padx=20, pady=(16, 2))
        tk.Label(title_row, text="Enter Profile Details",
                 font=("Segoe UI", 14, "bold"), bg=CARD, fg=TEXT).pack(side="left")

        # Collapsible JSON panel
        self._json_open = tk.BooleanVar(value=False)
        self._build_json_panel(left)

        tk.Label(left, text="Fill in manually  —  or expand  { } JSON  above to auto-fill",
                 font=FONT_TINY, bg=CARD, fg=MUTED).pack(anchor="w", padx=20, pady=(0, 8))

        # Form fields
        self.inputs = {}
        form = tk.Frame(left, bg=CARD)
        form.pack(fill="both", expand=True, padx=20)

        for label, key, kind in FIELDS:
            row = tk.Frame(form, bg=CARD)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=label, font=FONT_BODY, bg=CARD, fg=TEXT,
                     width=28, anchor="w").pack(side="left")
            if kind == "bool":
                var = tk.IntVar(value=1)
                f = tk.Frame(row, bg=CARD)
                f.pack(side="left")
                for txt, val in [("Yes", 1), ("No", 0)]:
                    tk.Radiobutton(f, text=txt, variable=var, value=val,
                                   bg=CARD, fg=TEXT, selectcolor=ACCENT2,
                                   activebackground=CARD, font=FONT_TINY).pack(side="left", padx=4)
                self.inputs[key] = var
            else:
                e = tk.Entry(row, width=14, font=FONT_BODY, bg=CARD2, fg=TEXT,
                             insertbackground=TEXT, relief="flat", bd=4)
                e.pack(side="left", ipady=3)
                self.inputs[key] = e

        # Buttons
        btn_row = tk.Frame(left, bg=CARD)
        btn_row.pack(pady=14)
        self._btn(btn_row, "🔮  Predict",       self._predict,                    ACCENT   ).pack(side="left", padx=6)
        self._btn(btn_row, "🔄  Clear",          self._clear,                      ACCENT2  ).pack(side="left", padx=6)
        self._btn(btn_row, "📋  Sample (Fake)", lambda: self._fill_sample("fake"), "#533483").pack(side="left", padx=6)
        self._btn(btn_row, "📋  Sample (Real)", lambda: self._fill_sample("real"), "#1a6b3c").pack(side="left", padx=6)

        # ── RIGHT ────────────────────────────────────────────────
        right = tk.Frame(outer, bg=CARD, width=360)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="Prediction Result",
                 font=("Segoe UI", 14, "bold"), bg=CARD, fg=TEXT).pack(pady=(20, 6))

        # Spinner
        self.spinner_var = tk.StringVar(value="")
        tk.Label(right, textvariable=self.spinner_var,
                 font=("Segoe UI", 26), bg=CARD, fg=INFO).pack()

        # Verdict
        self.verdict_var = tk.StringVar(value="—")
        self.verdict_lbl = tk.Label(right, textvariable=self.verdict_var,
                                     font=("Segoe UI", 38, "bold"), bg=CARD, fg=MUTED)
        self.verdict_lbl.pack(pady=(0, 2))

        self.verdict_sub = tk.Label(right, text="Awaiting input...",
                                     font=FONT_SUB, bg=CARD, fg=MUTED, wraplength=310)
        self.verdict_sub.pack()

        # Confidence bar
        tk.Label(right, text="Fake Probability", font=FONT_TINY, bg=CARD, fg=MUTED).pack(pady=(14, 2))
        ttk.Style().configure("Pred.Horizontal.TProgressbar",
                               troughcolor=CARD2, background=ACCENT, thickness=14)
        self.conf_bar = ttk.Progressbar(right, length=300, mode="determinate",
                                         style="Pred.Horizontal.TProgressbar")
        self.conf_bar.pack()
        self.conf_lbl = tk.Label(right, text="", font=("Segoe UI", 16, "bold"),
                                  bg=CARD, fg=TEXT)
        self.conf_lbl.pack(pady=2)

        # Separator
        tk.Frame(right, bg=ACCENT2, height=1).pack(fill="x", padx=16, pady=(12, 8))

        # Detailed breakdown
        tk.Label(right, text="📋  Detailed Breakdown",
                 font=("Segoe UI", 11, "bold"), bg=CARD, fg=TEXT).pack(anchor="w", padx=16)
        self.breakdown_frame = tk.Frame(right, bg=CARD)
        self.breakdown_frame.pack(fill="x", padx=16, pady=(6, 0))
        self._build_breakdown_placeholder()

        # Donut chart
        self.result_fig, self.result_ax = plt.subplots(figsize=(2.6, 2.6))
        self.result_fig.patch.set_facecolor(CARD)
        self.result_canvas = FigureCanvasTkAgg(self.result_fig, master=right)
        self.result_canvas.get_tk_widget().pack(pady=4)
        self._draw_donut(50)

    # ── Collapsible JSON panel ────────────────────────────────────
    def _build_json_panel(self, parent):
        self._json_toggle_btn = tk.Button(
            parent,
            text="{ }  Paste JSON  ▶  Click to expand",
            bg="#1a3a2a", fg=SUCCESS, font=FONT_TINY, relief="flat",
            padx=10, pady=5, cursor="hand2",
            activebackground=CARD, activeforeground=SUCCESS,
            command=self._toggle_json_panel, anchor="w"
        )
        self._json_toggle_btn.pack(fill="x", padx=20, pady=(4, 0))

        self._json_body = tk.Frame(parent, bg=CARD2)

        inner = tk.Frame(self._json_body, bg=CARD2)
        inner.pack(fill="x", padx=12, pady=8)

        tk.Label(inner,
                 text="Supported keys: username · full_name · biography · profile_pic · "
                      "external_url · is_private · media_count · follower_count · following_count",
                 font=("Segoe UI", 8), bg=CARD2, fg=MUTED,
                 wraplength=540, justify="left").pack(anchor="w", pady=(0, 6))

        txt_row = tk.Frame(inner, bg=CARD2)
        txt_row.pack(fill="x")
        self._json_txt = tk.Text(txt_row, font=FONT_MONO, bg="#070f1a", fg=TEXT,
                                  insertbackground=TEXT, relief="flat", bd=4,
                                  height=7, wrap="none")
        jsb = ttk.Scrollbar(txt_row, orient="vertical", command=self._json_txt.yview)
        self._json_txt.configure(yscrollcommand=jsb.set)
        self._json_txt.pack(side="left", fill="x", expand=True)
        jsb.pack(side="right", fill="y")

        bottom = tk.Frame(inner, bg=CARD2)
        bottom.pack(fill="x", pady=(6, 0))
        self._json_status = tk.Label(bottom, text="", font=FONT_TINY, bg=CARD2, fg=MUTED)
        self._json_status.pack(side="left")
        self._btn(bottom, "✅ Auto-Fill",  self._apply_json,                              SUCCESS).pack(side="right", padx=(4, 0))
        self._btn(bottom, "📄 Example",   self._insert_example,                           ACCENT2).pack(side="right", padx=4)
        self._btn(bottom, "🗑 Clear",     lambda: self._json_txt.delete("1.0", "end"), "#333"  ).pack(side="right")

    def _toggle_json_panel(self):
        if self._json_open.get():
            self._json_body.pack_forget()
            self._json_toggle_btn.config(text="{ }  Paste JSON  ▶  Click to expand")
            self._json_open.set(False)
        else:
            self._json_body.pack(fill="x", padx=20, pady=(0, 6))
            self._json_toggle_btn.config(text="{ }  Paste JSON  ▼  Click to collapse")
            self._json_open.set(True)

    def _insert_example(self):
        self._json_txt.delete("1.0", "end")
        self._json_txt.insert("1.0", json.dumps({
            "username": "user_1234xyz", "full_name": "John Doe",
            "biography": "Just a regular person who loves travel!",
            "profile_pic": True, "external_url": "https://mysite.com",
            "is_private": False, "media_count": 87,
            "follower_count": 1200, "following_count": 430
        }, indent=2))

    def _apply_json(self):
        raw = self._json_txt.get("1.0", "end").strip()
        if not raw:
            self._json_status.config(text="⚠ Paste JSON first", fg=WARNING)
            return
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            self._json_status.config(text=f"❌ Invalid JSON: {e}", fg=ACCENT)
            return
        filled, skipped = self._fill_from_json(data)
        if filled == 0:
            self._json_status.config(text="⚠ No matching keys found", fg=WARNING)
        else:
            msg = f"✅ {filled} field(s) filled"
            if skipped:
                msg += f"  ({len(skipped)} unknown keys ignored)"
            self._json_status.config(text=msg, fg=SUCCESS)

    # ── Breakdown ─────────────────────────────────────────────────
    def _build_breakdown_placeholder(self):
        for w in self.breakdown_frame.winfo_children():
            w.destroy()
        tk.Label(self.breakdown_frame,
                 text="Run a prediction to see the full breakdown",
                 font=FONT_TINY, bg=CARD, fg=MUTED).pack(pady=6)

    def _build_breakdown_card(self, raw, fake_prob, pred):
        for w in self.breakdown_frame.winfo_children():
            w.destroy()

        fol   = raw.get("#followers", 0)
        fow   = raw.get("#follows",   0)
        post  = raw.get("#posts",     0)
        ratio = fol / (fow + 1)

        checks = [
            ("Profile Picture",  raw.get("profile pic", 1) == 1,        "Present",              "Missing ⚠"),
            ("Username Pattern", raw.get("nums/length username", 0) < 0.3, "Normal",             "Suspicious (numbers)"),
            ("Bio Length",       raw.get("description length", 0) >= 20, "Has bio",              "Short / empty bio"),
            ("Follower Ratio",   ratio >= 0.1,                           f"Ratio {ratio:.2f}",   f"Low ratio ({ratio:.2f})"),
            ("Post Activity",    post >= 5,                              f"{post} posts",         f"Only {post} posts"),
            ("Following Count",  fow <= 1000,                            f"{fow} following",      f"Very high ({fow})"),
        ]

        for label, is_ok, ok_text, bad_text in checks:
            row = tk.Frame(self.breakdown_frame, bg=CARD)
            row.pack(fill="x", pady=2)
            icon  = "✓" if is_ok else "✗"
            color = SUCCESS if is_ok else ACCENT
            value = ok_text if is_ok else bad_text
            tk.Label(row, text=icon, font=("Segoe UI", 10, "bold"),
                     bg=CARD, fg=color, width=2).pack(side="left")
            tk.Label(row, text=f"{label}:", font=FONT_TINY, bg=CARD,
                     fg=MUTED, width=16, anchor="w").pack(side="left")
            tk.Label(row, text=value, font=("Segoe UI", 9, "bold"),
                     bg=CARD, fg=color).pack(side="left")

        risk_score = sum(1 for _, ok, _, _ in checks if not ok)
        tk.Frame(self.breakdown_frame, bg=ACCENT2, height=1).pack(fill="x", pady=(8, 4))
        risk_row = tk.Frame(self.breakdown_frame, bg=CARD)
        risk_row.pack(fill="x")
        tk.Label(risk_row, text="Risk Score:", font=FONT_TINY, bg=CARD, fg=MUTED).pack(side="left")
        risk_color = ACCENT if risk_score >= 3 else WARNING if risk_score >= 2 else SUCCESS
        tk.Label(risk_row, text=f"  {risk_score} / 6 flags triggered",
                 font=("Segoe UI", 9, "bold"), bg=CARD, fg=risk_color).pack(side="left")

    # ── Spinner ───────────────────────────────────────────────────
    def _start_spinner(self):
        self.spinner_var.set(self._spinner_frames[self._spinner_idx])
        self._spinner_idx = (self._spinner_idx + 1) % len(self._spinner_frames)
        self._spinner_job = self.after(80, self._start_spinner)

    def _stop_spinner(self):
        if self._spinner_job:
            self.after_cancel(self._spinner_job)
            self._spinner_job = None
        self.spinner_var.set("")

    # ── Donut chart ───────────────────────────────────────────────
    def _draw_donut(self, fake_pct):
        ax = self.result_ax
        ax.clear()
        ax.set_facecolor(CARD)
        ax.pie([fake_pct, 100 - fake_pct],
               colors=[ACCENT, SUCCESS], startangle=90,
               wedgeprops=dict(width=0.45, edgecolor=CARD, linewidth=2))
        center_color = ACCENT if fake_pct >= 50 else SUCCESS
        ax.text(0, 0, f"{fake_pct:.0f}%", ha="center", va="center",
                fontsize=15, fontweight="bold", color=center_color)
        ax.set_title("Fake Probability", color=TEXT, fontsize=8, pad=4)
        self.result_fig.tight_layout()
        self.result_canvas.draw()

    # ── Predict ───────────────────────────────────────────────────
    def _predict(self):
        if not self.loaded_ok:
            messagebox.showerror("Model Missing", "Please run train_model.py first.")
            return
        try:
            raw = self._collect_inputs()
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            return

        self._start_spinner()
        self.verdict_var.set("")
        self.verdict_sub.config(text="Analysing profile...", fg=INFO)
        self.conf_lbl.config(text="")
        self.update()
        self.after(600, lambda: self._run_prediction(raw))

    def _run_prediction(self, raw):
        fol  = raw["#followers"]
        fow  = raw["#follows"]
        post = raw["#posts"]
        raw["follower_follow_ratio"] = fol / (fow + 1)
        raw["posts_per_follower"]    = post / (fol + 1)
        raw["low_activity"]          = int(post < 5 and fol < 50)
        raw["bot_pattern"]           = int(fow > 1000 and fol < 100)

        X         = np.array([[raw[f] for f in self.features]])
        proba     = self.model.predict_proba(X)[0]
        fake_prob = proba[1] * 100
        pred      = int(fake_prob >= 50)

        self._stop_spinner()

        if pred:
            self.verdict_var.set("🤖 FAKE")
            self.verdict_lbl.config(fg=ACCENT)
            self.verdict_sub.config(text="This account shows BOT / fake characteristics", fg=ACCENT)
        else:
            self.verdict_var.set("✅ REAL")
            self.verdict_lbl.config(fg=SUCCESS)
            self.verdict_sub.config(text="This account appears to be genuine", fg=SUCCESS)

        bar_color = ACCENT if pred else SUCCESS
        self.conf_bar["value"] = fake_prob
        ttk.Style().configure("Pred.Horizontal.TProgressbar", background=bar_color)
        self.conf_lbl.config(text=f"{fake_prob:.1f}% fake probability", fg=bar_color)
        self._draw_donut(fake_prob)
        self._build_breakdown_card(raw, fake_prob, pred)
        self._log(raw, pred, fake_prob)
        self._refresh_history()
        self.status_var.set(
            f"Last prediction: {'FAKE' if pred else 'REAL'}  ({fake_prob:.1f}%)  ·  "
            f"{datetime.now().strftime('%H:%M:%S')}")

    # ── Input helpers ─────────────────────────────────────────────
    def _collect_inputs(self):
        raw = {}
        int_flds   = ["fullname words","description length","#posts","#followers","#follows"]
        float_flds = ["nums/length username","nums/length fullname"]
        bool_flds  = ["profile pic","name==username","external URL","private"]
        for key, widget in self.inputs.items():
            if key in bool_flds:
                raw[key] = widget.get()
            elif key in int_flds:
                v = widget.get().strip()
                if not v:
                    raise ValueError(f"Please fill in: {key}")
                raw[key] = int(v)
            elif key in float_flds:
                v = widget.get().strip()
                if not v:
                    raise ValueError(f"Please fill in: {key}")
                fv = float(v)
                if not 0 <= fv <= 1:
                    raise ValueError(f"'{key}' must be between 0 and 1")
                raw[key] = fv
        return raw

    def _clear(self):
        for key, widget in self.inputs.items():
            if isinstance(widget, tk.Entry):
                widget.delete(0, tk.END)
        self.verdict_var.set("—")
        self.verdict_lbl.config(fg=MUTED)
        self.verdict_sub.config(text="Awaiting input...", fg=MUTED)
        self.conf_bar["value"] = 0
        self.conf_lbl.config(text="")
        self._build_breakdown_placeholder()
        self._draw_donut(50)
        self._stop_spinner()
        self.spinner_var.set("")

    def _fill_sample(self, kind):
        self._clear()
        if kind == "fake":
            data = {"nums/length username":"0.6","fullname words":"1",
                    "nums/length fullname":"0.5","description length":"5",
                    "#posts":"3","#followers":"20","#follows":"1500",
                    "profile pic":0,"name==username":1,"external URL":0,"private":0}
        else:
            data = {"nums/length username":"0.05","fullname words":"2",
                    "nums/length fullname":"0.02","description length":"80",
                    "#posts":"120","#followers":"800","#follows":"350",
                    "profile pic":1,"name==username":0,"external URL":1,"private":0}
        for key, val in data.items():
            w = self.inputs[key]
            if isinstance(w, tk.Entry):
                w.insert(0, val)
            else:
                w.set(int(val))

    def _fill_from_json(self, data):
        d = {k.lower().strip(): v for k, v in data.items()}
        filled, skipped = 0, []

        def set_field(key, value):
            nonlocal filled
            w = self.inputs.get(key)
            if w is None:
                return
            if isinstance(w, tk.IntVar):
                w.set(int(bool(value)))
            else:
                w.delete(0, tk.END)
                w.insert(0, str(value))
            filled += 1

        if "profile_pic" in d:
            set_field("profile pic", 1 if d["profile_pic"] else 0)

        username = d.get("username", d.get("user_name", ""))
        if username:
            u = str(username)
            set_field("nums/length username",
                      round(sum(c.isdigit() for c in u) / max(len(u), 1), 4))

        fullname = d.get("full_name", d.get("fullname", d.get("name", "")))
        if fullname:
            fn = str(fullname)
            set_field("fullname words",       len(fn.split()))
            set_field("nums/length fullname",
                      round(sum(c.isdigit() for c in fn) / max(len(fn), 1), 4))
            if username:
                set_field("name==username", int(str(username).lower() == fn.lower()))

        bio = d.get("biography", d.get("bio", d.get("description", None)))
        if bio is not None:
            set_field("description length", len(str(bio)))

        url = d.get("external_url", d.get("website", d.get("url", None)))
        if url is not None:
            set_field("external URL", 1 if url else 0)

        priv = d.get("is_private", d.get("private", None))
        if priv is not None:
            set_field("private", 1 if priv else 0)

        for jk, fk in [("media_count","#posts"),("posts","#posts"),
                        ("follower_count","#followers"),("followers","#followers"),
                        ("following_count","#follows"),("following","#follows")]:
            if jk in d and d[jk] is not None:
                try:
                    set_field(fk, int(d[jk]))
                except (ValueError, TypeError):
                    skipped.append(jk)

        known = {"profile_pic","username","user_name","full_name","fullname","name",
                 "biography","bio","description","external_url","website","url",
                 "is_private","private","media_count","posts","follower_count",
                 "followers","following_count","following"}
        skipped += [k for k in d if k not in known]
        return filled, skipped

    # ══════════════════════════════════════════════════════════════
    # TAB 2 — MODEL ANALYSIS
    # ══════════════════════════════════════════════════════════════
    def _build_charts_tab(self):
        wrapper = tk.Frame(self.tab_charts, bg=BG)
        wrapper.pack(fill="both", expand=True, padx=20, pady=16)
        tk.Label(wrapper, text="Model Evaluation & Analysis",
                 font=("Segoe UI", 14, "bold"), bg=BG, fg=TEXT).pack(anchor="w", pady=(0, 12))

        if self.loaded_ok:
            mf = tk.Frame(wrapper, bg=BG)
            mf.pack(fill="x", pady=(0, 12))
            metrics = self.meta["metrics"].get(self.model_name, {})
            for lbl, key in [("Accuracy","accuracy"),("Precision","precision"),
                              ("Recall","recall"),("F1-Score","f1"),("ROC-AUC","roc_auc")]:
                card = tk.Frame(mf, bg=CARD, padx=18, pady=10)
                card.pack(side="left", padx=6)
                tk.Label(card, text=f"{metrics.get(key, 0):.1f}%",
                         font=("Segoe UI", 20, "bold"), bg=CARD, fg=ACCENT).pack()
                tk.Label(card, text=lbl, font=FONT_TINY, bg=CARD, fg=MUTED).pack()

        img_row = tk.Frame(wrapper, bg=BG)
        img_row.pack(fill="both", expand=True)
        for title, fname in [("Model Comparison","model_comparison.png"),
                              ("Confusion Matrix","confusion_matrix.png"),
                              ("Feature Importances","feature_importance.png")]:
            path = os.path.join("plots", fname)
            card = tk.Frame(img_row, bg=CARD, padx=8, pady=8)
            card.pack(side="left", fill="both", expand=True, padx=6)
            tk.Label(card, text=title, font=("Segoe UI", 10, "bold"),
                     bg=CARD, fg=TEXT).pack(pady=(4, 0))
            if os.path.exists(path):
                try:
                    img = Image.open(path)
                    img.thumbnail((340, 260))
                    photo = ImageTk.PhotoImage(img)
                    lbl = tk.Label(card, image=photo, bg=CARD)
                    lbl.image = photo
                    lbl.pack()
                except Exception:
                    tk.Label(card, text="[Error loading image]",
                             bg=CARD, fg=MUTED, font=FONT_TINY).pack()
            else:
                tk.Label(card, text="Run train_model.py\nto generate charts",
                         bg=CARD, fg=MUTED, font=FONT_BODY, justify="center").pack(expand=True)

    # ══════════════════════════════════════════════════════════════
    # TAB 3 — HISTORY
    # ══════════════════════════════════════════════════════════════
    def _build_history_tab(self):
        wrapper = tk.Frame(self.tab_history, bg=BG)
        wrapper.pack(fill="both", expand=True, padx=20, pady=16)

        hdr = tk.Frame(wrapper, bg=BG)
        hdr.pack(fill="x", pady=(0, 10))
        tk.Label(hdr, text="Prediction History",
                 font=("Segoe UI", 14, "bold"), bg=BG, fg=TEXT).pack(side="left")
        self._btn(hdr, "🗑  Clear Log", self._clear_log, ACCENT2).pack(side="right")

        cols = ("Time","Followers","Following","Posts","Result","Confidence")
        style = ttk.Style()
        style.configure("Treeview", background=CARD, fieldbackground=CARD,
                         foreground=TEXT, rowheight=28, font=FONT_TINY)
        style.configure("Treeview.Heading", background=ACCENT2, foreground=TEXT,
                         font=("Segoe UI", 10, "bold"))
        style.map("Treeview", background=[("selected", ACCENT2)])

        self.tree = ttk.Treeview(wrapper, columns=cols, show="headings", height=18)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=150, anchor="center")
        sb = ttk.Scrollbar(wrapper, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self._refresh_history()

    def _refresh_history(self):
        if not hasattr(self, "tree"):
            return
        for row in self.tree.get_children():
            self.tree.delete(row)
        if not os.path.exists(LOG_PATH):
            return
        with open(LOG_PATH) as f:
            rows = list(csv.DictReader(f))
        for r in reversed(rows[-100:]):
            tag = "fake" if r.get("result") == "FAKE" else "real"
            self.tree.insert("", "end", values=(
                r.get("timestamp",""), r.get("#followers",""),
                r.get("#follows",""),  r.get("#posts",""),
                r.get("result",""),    r.get("confidence",""),
            ), tags=(tag,))
        self.tree.tag_configure("fake", foreground=ACCENT)
        self.tree.tag_configure("real", foreground=SUCCESS)

    def _log(self, raw, pred, prob):
        exists = os.path.exists(LOG_PATH)
        with open(LOG_PATH, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "timestamp","#followers","#follows","#posts","result","confidence"])
            if not exists:
                w.writeheader()
            w.writerow({
                "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "#followers": raw.get("#followers",""),
                "#follows":   raw.get("#follows",""),
                "#posts":     raw.get("#posts",""),
                "result":     "FAKE" if pred else "REAL",
                "confidence": f"{prob:.1f}%",
            })

    def _clear_log(self):
        if os.path.exists(LOG_PATH):
            os.remove(LOG_PATH)
        self._refresh_history()

    # ══════════════════════════════════════════════════════════════
    # TAB 4 — ABOUT
    # ══════════════════════════════════════════════════════════════
    def _build_about_tab(self):
        wrapper = tk.Frame(self.tab_about, bg=BG)
        wrapper.pack(fill="both", expand=True, padx=40, pady=30)
        tk.Label(wrapper, text="AI-Based Social Media Fake Profile & Bot Detection",
                 font=("Segoe UI", 16, "bold"), bg=BG, fg=TEXT).pack(pady=(0, 6))
        tk.Label(wrapper, text="Department of Information Technology  ·  B.Tech (IT)",
                 font=FONT_SUB, bg=BG, fg=MUTED).pack()
        tk.Label(wrapper, text="Submitted to: Mr. Karan Singh",
                 font=FONT_SUB, bg=BG, fg=MUTED).pack(pady=(2, 20))

        for title, body in [
            ("📌 Objective",
             "Develop an intelligent ML-based system to detect fake and bot Instagram accounts "
             "by analysing structured profile metadata without requiring content scraping."),
            ("🤖 Model Used",
             "Random Forest Classifier — an ensemble of decision trees trained on labelled "
             "profile data. Chosen for its high accuracy, robustness, and interpretability."),
            ("📊 Key Features Analysed",
             "Profile picture · Numeric ratio in username · Bio length · Number of posts · "
             "Follower / following count · Follower-to-following ratio · Bot pattern indicators"),
            ("👥 Team Members",
             "Aryan Ghlot (2401330130069)\nAbhinav Thakur (2401330130007)\nArpita Singh (2401330130064)"),
        ]:
            card = tk.Frame(wrapper, bg=CARD, padx=20, pady=14)
            card.pack(fill="x", pady=6)
            tk.Label(card, text=title, font=("Segoe UI", 12, "bold"),
                     bg=CARD, fg=ACCENT).pack(anchor="w")
            tk.Label(card, text=body, font=FONT_BODY, bg=CARD, fg=TEXT,
                     wraplength=880, justify="left").pack(anchor="w", pady=(4, 0))

    # ── Helpers ───────────────────────────────────────────────────
    def _btn(self, parent, text, cmd, color):
        return tk.Button(parent, text=text, command=cmd, bg=color, fg=TEXT,
                          font=FONT_BODY, relief="flat", padx=12, pady=5,
                          cursor="hand2", activebackground=BG, activeforeground=TEXT)

    def _build_statusbar(self):
        bar = tk.Frame(self, bg=ACCENT2, height=24)
        bar.pack(fill="x", side="bottom")
        self.status_var = tk.StringVar(value="Ready  ·  Fake Profile Detection System  ·  IT Dept")
        tk.Label(bar, textvariable=self.status_var, font=FONT_TINY,
                 bg=ACCENT2, fg=TEXT).pack(side="left", padx=12)


# ════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = FakeProfileApp()
    app.mainloop()
