"""中期演示窗口。运行 python app.py 后可直接修改题干。"""
import tkinter as tk
from tkinter import ttk
import joblib
from classifier import OUT, predict


def window(root):
    root.title("第20组 · 题目知识点分类")
    root.geometry("680x530")
    panel = ttk.Frame(root, padding=18)
    panel.pack(fill="both", expand=True)
    ttk.Label(panel, text="初中数学题目知识点推荐", font=("Microsoft YaHei", 17, "bold")).pack(anchor="w")
    ttk.Label(panel, text="输入一道题目，可同时推荐多个知识点。").pack(anchor="w", pady=5)
    entry = tk.Text(panel, height=3, font=("Microsoft YaHei", 12), wrap="word")
    entry.pack(fill="x")
    entry.insert("1.0", "求抛物线 y=x²-5x+6 与横轴的交点，并解对应的方程。")
    status = tk.StringVar()
    model = joblib.load(OUT / "model.joblib")
    def classify():
        for item in table.get_children():
            table.delete(item)
        try:
            scores = predict(model, entry.get("1.0", "end"))
        except ValueError as err:
            status.set(str(err))
            return
        chosen = []
        for name, score in scores:
            selected = score >= model["threshold"]
            if selected:
                chosen.append(name)
            table.insert("", "end", values=(name, f"{score:.3f}", "推荐" if selected else ""))
        status.set("候选标签  " + ("、".join(chosen) or "全部低于阈值，请人工判断"))
    ttk.Button(panel, text="识别知识点", command=classify).pack(anchor="w", pady=8)
    ttk.Label(panel, textvariable=status, font=("Microsoft YaHei", 11, "bold")).pack(anchor="w", pady=4)
    table = ttk.Treeview(panel, columns=("name", "score", "result"), show="headings", height=6)
    for col, label in zip(table["columns"], ("知识点", "模型分数", "推荐结果")):
        table.heading(col, text=label)
        table.column(col, width=140)
    table.pack(fill="x", pady=7)
    ttk.Label(panel, text=f'验证集选定阈值 {model["threshold"]:.2f}   ·   中期样题模型').pack(anchor="w")
    classify()


if __name__ == "__main__":
    root = tk.Tk()
    window(root)
    root.mainloop()

