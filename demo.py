import gradio as gr
import json
from groq import Groq
import instructor

# ==============================
# CONFIG
# ==============================
API_KEY = None
MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

# ==============================
from prompt import SYSTEMPROMPT, USERPROMPT

# ==============================
# MODEL CLIENT
# ==============================
client = Groq(api_key=API_KEY)
client = instructor.patch(client)


# ==============================
# ESSAY GRADING FUNCTION
# ==============================
def grade_single_essay(essay_text: str):
    """
    Nhận một bài essay, gọi model, và trả về nhận xét + điểm.
    """
    if not essay_text.strip():
        return "Please enter an essay.", None

    user_prompt = USERPROMPT.format(essay=essay_text)

    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": SYSTEMPROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model=MODEL,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        data = json.loads(content)
        label = data.get("labels", [{}])[0]

        # Format output
        result_text = (
            f"**Task Fit:** {', '.join(label.get('task_fit', []))}\n\n"
            f"**Evidence & Organization:** {', '.join(label.get('evidence_organization', []))}\n\n"
            f"**Language & Mechanics:** {', '.join(label.get('language_mechanics', []))}\n\n"
            f"**Evidence Snippets:** {', '.join(label.get('evidence_snippets', []))}\n\n"
            f"### 🧾 Holistic Score: **{label.get('holistic_score', 'N/A')} / 6**"
        )

        return result_text, int(label.get("holistic_score", 0))

    except Exception as e:
        return f"❌ Error: {e}", None


# ==============================
# GRADIO UI
# ==============================
with gr.Blocks(title="Essay Scoring Demo") as demo:
    gr.Markdown("# 📝 Essay Scoring Demo (Groq LLM)")
    gr.Markdown(
        "Nhập một bài viết (essay) vào ô dưới đây và nhấn **Chấm điểm**.\n\n"
        "Hệ thống sẽ hiển thị nhận xét chi tiết và điểm tổng thể (1–6)."
    )

    essay_input = gr.Textbox(
        label="Essay Input",
        placeholder="Nhập bài viết vào đây...",
        lines=12,
    )

    score_output = gr.Number(label="Predicted Score (1–6)", interactive=False)
    feedback_output = gr.Markdown(label="Feedback")

    btn = gr.Button("✨ Chấm điểm ngay")

    btn.click(fn=grade_single_essay, inputs=[essay_input], outputs=[feedback_output, score_output])

    gr.Markdown(
        "##### ⚙️ Model: meta-llama/llama-4-scout-17b-16e-instruct  \n"
        "Bạn có thể thay model trong code để test với Mixtral hoặc LLaMA-3."
    )

# Run app
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
