"""运行 python -m src.app 打开离线演示。"""

import tkinter as tk
from tkinter import ttk

from predict import load, predict


def main():
    root = tk.Tk()
    root.title("题目知识点标注")
    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)
    subject = tk.StringVar(value="英语")
    ttk.Label(frame, text="学科").pack(anchor="w")
    ttk.Combobox(
        frame, textvariable=subject, values=list(load()["models"]), state="readonly"
    ).pack(anchor="w")
    ttk.Label(frame, text="年级").pack(anchor="w")
    grade = ttk.Entry(frame)
    grade.pack(anchor="w")
    ttk.Label(frame, text="题干").pack(anchor="w")
    question = tk.Text(frame, height=5, width=65, wrap="word")
    question.pack(fill="x")
    ttk.Label(frame, text="选项（每行一个）").pack(anchor="w")
    options = tk.Text(frame, height=4)
    options.pack(fill="x")
    output = tk.StringVar()

    def submit():
        item = {
            "subject": subject.get(),
            "grade": grade.get(),
            "question": question.get("1.0", "end").strip(),
            "options": options.get("1.0", "end").strip().splitlines(),
        }
        labels = predict(item)
        output.set(
            "\n".join(f"{i}  {load()['names'][i]}" for i in labels) or "请输入题干"
        )

    ttk.Button(frame, text="预测知识点", command=submit).pack(anchor="w", pady=8)
    ttk.Label(frame, textvariable=output, wraplength=550).pack(anchor="w")
    root.mainloop()


if __name__ == "__main__":
    main()
