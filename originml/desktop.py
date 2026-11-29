"""Local desktop interface. Launch with python -m originml.desktop."""
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
from .transformer import TransformerLM
from .tokenizer import CharacterTokenizer, BPETokenizer, ByteTokenizer
from .memory import MemoryStore
from .conversation import Conversation

def load_bundle(folder):
    folder = Path(folder)
    model = TransformerLM.load(folder/"model.checkpoint.json")
    path = folder/"tokenizer.json"
    kind = json.loads(path.read_text(encoding="utf-8"))["type"]
    tokenizer = {"character": lambda: CharacterTokenizer.load(path),
                 "bpe": lambda: BPETokenizer.load(path),
                 "byte": ByteTokenizer}[kind]()
    if model.vocab_size != tokenizer.vocab_size:
        raise ValueError("Vocabulary mismatch")
    return model, tokenizer

def main():
    import tkinter as tk
    from tkinter import ttk, filedialog, simpledialog, messagebox
    root = tk.Tk()
    root.title("OriginML — Intelligence from first principles")
    root.geometry("900x650")
    store = MemoryStore(Path.home()/".originml"/"memory.sqlite3")
    events = queue.Queue()
    state = {"bundle": None, "busy": False}
    session = tk.StringVar(value="default")
    status = tk.StringVar(value="Load a trained model to begin")
    temperature = tk.StringVar(value="0.8")
    limit = tk.StringVar(value="30")
    bar = ttk.Frame(root, padding=8)
    bar.pack(fill="x")
    transcript = tk.Text(root, wrap="word", state="disabled")
    transcript.pack(fill="both", expand=True, padx=8)
    def log(text):
        transcript.configure(state="normal")
        transcript.insert("end",text+"\n")
        transcript.see("end")
        transcript.configure(state="disabled")
    def history():
        transcript.configure(state="normal")
        transcript.delete("1.0","end")
        transcript.configure(state="disabled")
        for row in store.history(session.get(),100):
            log(row["role"].capitalize()+": "+row["content"])
    def run(job,done):
        if state["busy"]:
            return
        state["busy"] = True
        status.set("Working…")
        def worker():
            try:
                events.put((done,job(),None))
            except Exception as exc:
                events.put((done,None,str(exc)))
        threading.Thread(target=worker,daemon=True).start()
    def poll():
        try:
            while True:
                done,result,error = events.get_nowait()
                state["busy"] = False
                status.set("Ready")
                if error:
                    messagebox.showerror("OriginML",error)
                else:
                    done(result)
        except queue.Empty:
            pass
        root.after(100,poll)
    def load():
        folder = filedialog.askdirectory()
        if folder:
            def done(bundle):
                state["bundle"] = bundle
                status.set("Loaded "+folder)
            run(lambda:load_bundle(folder),done)
    def send():
        if state["busy"] or not state["bundle"]:
            return
        prompt = entry.get().strip()
        if not prompt:
            return
        try:
            temp,n = float(temperature.get()),int(limit.get())
            if not 0<=temp<=5 or not 1<=n<=1000:
                raise ValueError("Temperature 0–5; tokens 1–1000")
        except ValueError as exc:
            messagebox.showerror("Settings",str(exc))
            return
        model,tokenizer = state["bundle"]
        sid = session.get()
        entry.delete(0,"end")
        log("User: "+prompt)
        def job():
            with MemoryStore(Path.home()/".originml"/"memory.sqlite3") as db:
                return Conversation(model,tokenizer,db,sid).reply(prompt,max_new_tokens=n,temperature=temp)
        run(job,lambda answer:history())
    def train():
        if state["busy"]:
            return
        files = filedialog.askopenfilenames(filetypes=[("Text","*.txt")])
        if not files:
            return
        folder = filedialog.askdirectory(title="Model output directory")
        if not folder:
            return
        epochs = simpledialog.askinteger("Training","Epochs",initialvalue=3,minvalue=1)
        if epochs is None:
            return
        def job():
            result = subprocess.run([sys.executable,"-m","originml","train",*files,"--output",folder,"--epochs",str(epochs)],capture_output=True,text=True)
            if result.returncode:
                raise RuntimeError(result.stderr or result.stdout)
            return result.stdout
        run(job,log)
    def memories():
        win = tk.Toplevel(root)
        win.title("Persistent memory")
        listing = tk.Listbox(win,width=75,height=15)
        listing.pack(fill="both",expand=True)
        rows = []
        def refresh():
            rows[:] = store.memories()
            listing.delete(0,"end")
            for row in rows:
                listing.insert("end",row["content"])
        def change(action):
            selected = listing.curselection()
            if action=="add":
                value = simpledialog.askstring("Memory","Remember:",parent=win)
                if value and value.strip():
                    store.remember(value)
            elif selected:
                row = rows[selected[0]]
                if action=="edit":
                    value = simpledialog.askstring("Memory","Edit:",initialvalue=row["content"],parent=win)
                    if value and value.strip():
                        store.edit(row["id"],value)
                elif messagebox.askyesno("Memory","Delete selected memory?",parent=win):
                    store.forget(row["id"])
            refresh()
        for action in ("add","edit","delete"):
            ttk.Button(win,text=action.title(),command=lambda a=action:change(a)).pack(side="left")
        refresh()
    def identity():
        value = simpledialog.askstring("Identity","AI identity",initialvalue=store.get_setting("identity"))
        if value is not None:
            store.set_setting("identity",value)
    def switch():
        if state["busy"]:
            return
        value = simpledialog.askstring("Session","Session name",initialvalue=session.get())
        if value and value.strip():
            session.set(value.strip())
            history()
    def clear():
        if not state["busy"] and messagebox.askyesno("History","Clear this session?"):
            store.clear_history(session.get())
            history()
    for name,action in (("Load model",load),("Train",train),("Memory",memories),("Identity",identity),("Session",switch),("Clear history",clear)):
        ttk.Button(bar,text=name,command=action).pack(side="left")
    controls = ttk.Frame(root,padding=8)
    controls.pack(fill="x")
    for name,var in (("Temperature",temperature),("New tokens",limit)):
        ttk.Label(controls,text=name).pack(side="left")
        ttk.Entry(controls,textvariable=var,width=6).pack(side="left",padx=5)
    ttk.Label(controls,textvariable=session).pack(side="right")
    entry = ttk.Entry(root)
    entry.pack(fill="x",padx=8,pady=4)
    entry.bind("<Return>",lambda event:send())
    ttk.Button(root,text="Send",command=send).pack()
    ttk.Label(root,textvariable=status).pack(pady=5)
    def close():
        if state["busy"]:
            messagebox.showinfo("OriginML","Wait for the current operation to finish.")
            return
        store.close()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW",close)
    history()
    poll()
    root.mainloop()

if __name__ == "__main__":
    main()
