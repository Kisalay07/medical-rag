import os

from flask import Flask, render_template, request

# Local dev convenience: load .env if present (Render ignores it).
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from rag_engine import answer_question

app = Flask(__name__)

@app.get("/")
def home():
    return render_template("chat.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/get")
def chat():
    user_msg = request.form.get("msg", "").strip()
    if not user_msg:
        return "Please type a question."

    try:
        return answer_question(user_msg)
    except Exception as e:
         print("LLM ERROR:", e)
         raise


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=True)
