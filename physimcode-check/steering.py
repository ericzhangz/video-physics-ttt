"""Local manual steering for fit clips. The scripted clock uses the same Session.command."""
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk

from PIL import Image, ImageTk

from edits import DOMAINS
from flight import Stop


def window(sid, session, run, knobs, root=None):
    root = tk.Tk() if root is None else root
    root.title("流内物理编码   ·   PhySimCode "+sid)
    root.configure(bg="#101821", padx=20, pady=16)
    root.resizable(False, False)
    def line(text, row, column=0, span=2, color="#dce7f0"):
        label = tk.Label(root, bg="#101821", fg=color, font=("Microsoft YaHei UI", 11),
                         anchor="w", text=text)
        label.grid(row=row, column=column, columnspan=span, sticky="we", pady=4)
        return label
    state = line("正在加载冻结模型与工作草稿…", 0, color="#7ce1cd")
    line("源片", 1, 0, 1)
    other = line("工作草稿", 1, 1, 1)
    canvases = [tk.Canvas(root, width=360, height=180, highlightthickness=0, bg="#243442")
                for _ in range(2)]
    for i,c in enumerate(canvases):
        c.grid(row=2, column=i, padx=4)
    code = line("改口会撤回尚未提交的代码。已执行副本保留。", 3)
    event = line("", 4, color="#91abc2")
    buttons = tk.Frame(root, bg="#101821")
    buttons.grid(row=5, column=0, columnspan=2, sticky="we", pady=(10, 0))
    goals = {"joint":"综合", "motion":"只对齐运动", "scene":"只对齐外观", "stop":"停止"}
    for key, name in goals.items():
        tk.Button(buttons, text=name, padx=14, pady=5, bd=0, bg="#375164" if key!="stop" else "#873c42",
                  fg="white", font=("Microsoft YaHei UI", 11),
                  command=lambda g=key:session.command(g)).pack(side="left", padx=4)

    goals["trial"] = "手动试探"
    slider = tk.Scale(root, orient="horizontal", resolution=.001, length=340,
                      fg="white", bg="#101821", highlightthickness=0, bd=0)
    launch = tk.Button(root, text="运行物理副本", padx=12, pady=4, bg="#79d7c4", bd=0,
                       command=lambda:session.command("trial", slider.get()))

    def update():
        with session.cv:
            frame, intent, images = session.n, session.goal, session.preview
            pending, count = session.pending, len(session.log["writes"])
            commands = [e for e in session.log["events"] if "command" in e]
            executed = session.extra is not None or any("observed" in e for e in session.log["events"])
        if images is not None:
            if not slider.winfo_manager():
                field = knobs[session.work.base.kind]
                lo, hi = DOMAINS[field]
                slider.configure(from_=lo, to=hi, label={"L":"摆长 L", "e":"恢复系数 e", "k":"刚度 k"}[field])
                slider.set(session.work.base.values.get(field, lo))
                slider.grid(row=6, column=0, pady=6)
                launch.grid(row=6, column=1, sticky="w")
            state.config(text=f"第 {frame} / 60 帧      目标   {goals[intent]}      权重写入   {count} 次")
            other.config(text="已执行的试探副本" if executed else "工作草稿")
            for canvas, x in zip(canvases, images, strict=True):
                canvas.image = ImageTk.PhotoImage(Image.fromarray(x).resize((360,180)))
                canvas.delete("all")
                canvas.create_image(0, 0, anchor="nw", image=canvas.image)
            code.config(text="正在生成    "+(pending or "…"))
            if commands:
                e = commands[-1]
                event.config(text=f"第 {e['frame']} 帧    {goals[e['command']]}    撤回   {e['revoked'] or '无待提交代码'}")
        if not result.done():
            root.after(40, update)
            return
        for btn in (*buttons.winfo_children(), launch, slider):
            btn.configure(state="disabled")
        try:
            code.config(text="已提交    "+result.result()["program"])
        except Stop:
            code.config(text="已停止，未提交新程序。")
        except Exception as exc:
            code.config(text=f"运行失败    {exc}")
            raise

    def close():
        session.command("stop")
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", close)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(run)
        root.after(40, update)
        root.mainloop()
        if result.exception() and not isinstance(result.exception(), Stop):
            result.result()
