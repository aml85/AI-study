"""
نسخة خفيفة مناسبة لـ Streamlit Community Cloud (بدون API):
- التلخيص: Qwen2.5-0.5B-Instruct (نموذج صغير يعمل على CPU وبرام قليل)
- الملخص: جمل قصيرة كاملة (غير مقطوعة)
- تصدير PDF: reportlab مع دعم العربية
"""

import glob
import io
import os
import re

import arabic_reshaper
import streamlit as st
import torch
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from transformers import AutoModelForCausalLM, AutoTokenizer

QWEN_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # ~1GB بدقة bfloat16
CHUNK_CHARS = 3000
MAX_CHUNKS = 4  # نحدد عدد الأجزاء لأن CPU بطيء

PALETTE = ["#2563EB", "#059669", "#D97706", "#DC2626", "#7C3AED", "#0891B2"]

# ---------------------------------------------------------------- الخطوط والعربي

FONT_NAME = "AppFont"


def find_font_path():
    candidates = []
    if os.getenv("FONT_PATH"):
        candidates.append(os.getenv("FONT_PATH"))
    here = os.path.dirname(os.path.abspath(__file__))
    candidates += sorted(glob.glob(os.path.join(here, "fonts", "*.ttf")))
    candidates += [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _shape(text: str, rtl: bool) -> str:
    if not rtl:
        return text
    return get_display(arabic_reshaper.reshape(text))


# ---------------------------------------------------------------- Qwen


@st.cache_resource(show_spinner="جاري تحميل نموذج Qwen (أول مرة فقط)...")
def load_qwen():
    tok = AutoTokenizer.from_pretrained(QWEN_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_NAME, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    model.eval()
    return tok, model


def generate(tok, model, messages, max_new_tokens: int = 300) -> str:
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
        )
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def chat(tok, model, system: str, user: str, max_new_tokens: int = 300) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return generate(tok, model, messages, max_new_tokens)


def extract_text(file) -> str:
    reader = PdfReader(file)
    return "\n".join((p.extract_text() or "") for p in reader.pages).strip()


def split_chunks(text: str):
    chunks, cur = [], ""
    for para in re.split(r"\n", text):
        if len(cur) + len(para) > CHUNK_CHARS and cur:
            chunks.append(cur)
            cur = ""
        cur += para + "\n"
    if cur.strip():
        chunks.append(cur)
    return chunks[:MAX_CHUNKS]


_END = r"[.!؟?…]"


def clean_sentences(text: str, max_sentences: int = 6):
    """يرجّع جمل كاملة فقط: يشيل الرموز، ويحذف آخر جملة لو النموذج انقطع في نصها."""
    text = re.sub(r"(?m)^\s*([-•*]|\d+[.)])\s*", "", text)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    # كل سطر (غير الأخير) جملة مستقلة حتى لو النموذج نسي النقطة
    lines = [l if re.search(_END + "$", l) or i == len(lines) - 1 else l + "."
             for i, l in enumerate(lines)]
    text = re.sub(r"\s+", " ", " ".join(lines)).strip()
    parts = [p.strip() for p in re.split(rf"(?<={_END})\s+", text) if p.strip()]
    if parts and not re.search(_END + "$", parts[-1]):
        if len(parts) > 1:
            parts.pop()  # آخر جملة مقطوعة
        else:
            parts[-1] += "."
    return parts[:max_sentences]


def parse_structured(raw: str):
    title = re.search(r"TITLE:\s*(.+)", raw)
    summ = re.search(r"SUMMARY:\s*(.*)", raw, re.S)

    sentences = clean_sentences(summ.group(1) if summ else raw)
    return {
        "title": title.group(1).strip() if title else "Summary",
        "sentences": sentences,
        "summary": "\n".join(sentences),
    }


def summarize(tok, model, text: str, language: str, progress):
    chunks = split_chunks(text)
    lang_rule = f"Write in {language}."

    material = chunks[0]
    if len(chunks) > 1:
        partials = []
        for i, ch in enumerate(chunks):
            progress(f"Summary the part {i + 1} from {len(chunks)}...")
            part = chat(
                tok, model,
                "You are a careful educational summarizer.",
                f"Summarize this text in 3 short, complete sentences. {lang_rule}\n\n{ch}",
                max_new_tokens=220,
            )
            partials.append(" ".join(clean_sentences(part)))
        material = "\n\n".join(partials)

    progress("Writing the final summary...")
    raw = chat(
        tok, model,
        "You are an expert educational content designer.",
        (
            f"Using the material below, produce a study summary. {lang_rule}\n"
            "Use EXACTLY this format, keeping the English markers:\n"
            "TITLE: <short title, max 6 words>\n"
            "SUMMARY:\n"
            "<sentence 1>\n<sentence 2>\n<sentence 3>\n<sentence 4>\n<sentence 5>\n\n"
            "Rules: write 5 short sentences (max 15 words each), one per line. "
            "Every sentence must be complete and end with a period. "
            "Never stop in the middle of a sentence.\n\n"
            f"Material:\n{material}"
        ),
        max_new_tokens=400,
    )
    return parse_structured(raw)


# ---------------------------------------------------------------- الشات (أسئلة على الملف)

CHAT_SYSTEM = (
    "You are a friendly study assistant. Answer the student's question using ONLY "
    "the context provided. If the answer is not in the context, say you could not "
    "find it in the file. Keep answers short and clear."
)
CHAT_CONTEXT_CHARS = 2500  # حجم السياق المرسل للنموذج
CHAT_HISTORY_TURNS = 3  # عدد آخر الأسئلة التي يتذكرها


def _small_chunks(text: str, size: int = 700):
    chunks, cur = [], ""
    for line in text.splitlines():
        if len(cur) + len(line) > size and cur:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    return chunks


def pick_context(question: str, text: str, summary: str) -> str:
    """نختار أقرب أجزاء من الملف للسؤال (بحث بسيط بالكلمات المشتركة)."""
    q_words = set(re.findall(r"\w{3,}", question.lower()))
    scored = [
        (len(q_words & set(re.findall(r"\w{3,}", ch.lower()))), ch)
        for ch in _small_chunks(text)
    ]
    scored.sort(key=lambda s: s[0], reverse=True)
    picked, used = [], len(summary)
    for score, ch in scored:
        if score == 0:
            break
        if used + len(ch) <= CHAT_CONTEXT_CHARS:
            picked.append(ch)
            used += len(ch)
    return summary + "\n\n" + "\n---\n".join(picked)


def answer_question(tok, model, question, doc_text, result, history, language):
    context = pick_context(question, doc_text, result["summary"])
    system = f"{CHAT_SYSTEM} Reply in {language}.\n\nContext:\n{context}"
    messages = [{"role": "system", "content": system}]
    messages += history[-2 * CHAT_HISTORY_TURNS:]
    messages.append({"role": "user", "content": question})
    return generate(tok, model, messages, max_new_tokens=250)


# ---------------------------------------------------------------- الرسوم التوضيحية (Pillow)
# كل الصور بتحسب ارتفاعها من طول النص، فالجملة بتظهر كاملة دايمًا.


def load_font(size: int):
    path = find_font_path()
    if not path:
        raise RuntimeError("لا يوجد خط متاح. ضعي ملف .ttf في مجلد fonts.")
    # BASIC حتى لا يعيد Pillow ترتيب العربي مرة ثانية بعد معالجتنا له
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def wrap_pil(text, font, max_w, rtl):
    """يلف النص على أي عدد أسطر لازم (بدون قص). الكلمة الأطول من العرض بتتقسم."""
    def width(t):
        return font.getlength(_shape(t, rtl))

    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if width(trial) <= max_w:
            cur = trial
            continue
        if cur:
            lines.append(cur)
            cur = ""
        while width(word) > max_w and len(word) > 1:  # كلمة أعرض من الصورة
            k = len(word)
            while k > 1 and width(word[:k]) > max_w:
                k -= 1
            lines.append(word[:k])
            word = word[k:]
        cur = word
    if cur:
        lines.append(cur)
    return lines


def to_png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_card(index: int, text: str, rtl: bool, color: str) -> bytes:
    W = 1000
    font, lh = load_font(44), 64
    x0, x1 = (60, W - 210) if rtl else (210, W - 60)
    lines = wrap_pil(text, font, x1 - x0, rtl)
    H = max(260, len(lines) * lh + 120)  # الصورة تكبر مع طول الجملة

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((10, 10, W - 10, H - 10), radius=28, fill=color)

    cx = W - 110 if rtl else 110
    d.ellipse((cx - 55, H // 2 - 55, cx + 55, H // 2 + 55), fill="white")
    d.text((cx, H // 2), str(index), font=load_font(56), fill=color, anchor="mm")

    y = (H - len(lines) * lh) // 2
    for line in lines:
        shaped = _shape(line, rtl)
        if rtl:
            d.text((x1, y), shaped, font=font, fill="white", anchor="ra")
        else:
            d.text((x0, y), shaped, font=font, fill="white", anchor="la")
        y += lh
    return to_png(img)


def make_mind_map(title: str, sentences, rtl: bool) -> bytes:
    W = 1400
    node_w, gap, pad = 420, 40, 60
    node_font, node_lh = load_font(28), 38
    title_font, title_lh = load_font(36), 46

    # حساب أسطر كل عقدة وارتفاعها
    left, right = sentences[0::2], sentences[1::2]
    columns = []
    for items, x in ((left, 40 + node_w // 2), (right, W - 40 - node_w // 2)):
        col = []
        for t in items:
            lines = wrap_pil(t, node_font, node_w - 40, rtl)
            col.append((t, lines, len(lines) * node_lh + 40))
        columns.append((col, x))

    t_lines = wrap_pil(title, title_font, 320, rtl)
    eh = len(t_lines) * title_lh + 90

    def col_height(col):
        return sum(h for _, _, h in col) + gap * max(len(col) - 1, 0)

    H = max(500, max(col_height(c) for c, _ in columns), eh) + 2 * pad
    img = Image.new("RGB", (W, H), "#F7F9FC")
    d = ImageDraw.Draw(img)
    cx, cy = W // 2, H // 2

    # مواضع العقد (كل عمود متوسّط رأسيًا)
    placed = []
    for col, x in columns:
        y = cy - col_height(col) // 2
        for t, lines, h in col:
            placed.append((lines, x, y + h // 2, h))
            y += h + gap

    for i, (_, x, y, _) in enumerate(placed):  # الخطوط أولًا
        d.line((cx, cy, x, y), fill=PALETTE[i % len(PALETTE)], width=4)

    d.ellipse((cx - 200, cy - eh // 2, cx + 200, cy + eh // 2), fill="#1F2937")
    ty = cy - (len(t_lines) - 1) * title_lh // 2
    for line in t_lines:
        d.text((cx, ty), _shape(line, rtl), font=title_font, fill="white", anchor="mm")
        ty += title_lh

    for i, (lines, x, y, h) in enumerate(placed):
        color = PALETTE[i % len(PALETTE)]
        d.rounded_rectangle(
            (x - node_w // 2, y - h // 2, x + node_w // 2, y + h // 2),
            radius=18, fill="white", outline=color, width=4,
        )
        ty = y - (len(lines) - 1) * node_lh // 2
        for line in lines:
            d.text((x, ty), _shape(line, rtl), font=node_font, fill="#1F2937", anchor="mm")
            ty += node_lh
    return to_png(img)


def make_images(result: dict, language: str):
    rtl = language == "Arabic"
    sentences = result["sentences"]
    images, captions = [], []
    if sentences:
        images.append(make_mind_map(result["title"], sentences, rtl))
        captions.append("خريطة ذهنية" if rtl else "Mind map")
    for i, sent in enumerate(sentences):
        images.append(make_card(i + 1, sent, rtl, PALETTE[i % len(PALETTE)]))
        captions.append(f"بطاقة {i + 1}" if rtl else f"Card {i + 1}")
    return images, captions


# ---------------------------------------------------------------- تصدير PDF


def _wrap(text: str, size: int, max_w: float, rtl: bool):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if stringWidth(_shape(trial, rtl), FONT_NAME, size) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def build_pdf(result: dict, images: list, language: str, captions=None) -> bytes:
    font_path = find_font_path()
    if not font_path:
        raise RuntimeError("لا يوجد خط يدعم العربية. ضعي ملف .ttf في مجلد fonts.")
    if FONT_NAME not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT_NAME, font_path))

    rtl = language == "Arabic"
    W, H = A4
    margin = 50
    content_w = W - 2 * margin
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setTitle(result.get("title", "Summary"))
    state = {"y": H - margin}

    def ensure(space):
        if state["y"] - space < margin:
            c.showPage()
            state["y"] = H - margin

    def draw_line(text, size, indent=0, color="#111827"):
        c.setFillColor(HexColor(color))
        c.setFont(FONT_NAME, size)
        shaped = _shape(text, rtl)
        if rtl:
            c.drawRightString(W - margin - indent, state["y"], shaped)
        else:
            c.drawString(margin + indent, state["y"], shaped)

    def draw_paragraph(text, size=12, indent=0, bullet=False, gap=6,
                       color="#111827", keep_next=0, rule=False, before=0):
        """كل استدعاء يبدأ في سطر جديد. keep_next يمنع بقاء العنوان وحده آخر الصفحة."""
        leading = size * 1.7
        lines = _wrap(text, size, content_w - indent, rtl)
        ensure(before + leading * len(lines) + keep_next)
        state["y"] -= before
        for i, line in enumerate(lines):
            ensure(leading)
            state["y"] -= leading
            if bullet and i == 0:
                c.setFillColor(HexColor(color))
                c.setFont(FONT_NAME, size)
                if rtl:
                    c.drawRightString(W - margin, state["y"], "•")
                else:
                    c.drawString(margin, state["y"], "•")
            draw_line(line, size, indent, color)
        if rule:
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(1)
            c.line(margin, state["y"] - 5, W - margin, state["y"] - 5)
            state["y"] -= 9
        state["y"] -= gap

    # 1) عنوان الملف
    draw_paragraph(result.get("title", "Summary"), size=22, color=PALETTE[0], gap=14)

    # 2) عنوان "الملخص" في سطر منفصل
    draw_paragraph("الملخص" if rtl else "Summary", size=18, color=PALETTE[0],
                   rule=True, keep_next=50, gap=8)

    # 3) جمل الملخص: كل جملة في سطر/فقرة لوحدها
    for sentence in result["sentences"]:
        draw_paragraph(sentence, size=13, indent=16, bullet=True,
                       color="#111827", gap=8)

    # 4) الرسوم التوضيحية: عنوان في سطر، واسم كل صورة في سطر فوقها
    if images:
        def img_size(data):
            iw, ih = ImageReader(io.BytesIO(data)).getSize()
            w = min(content_w, 480)
            h = w * ih / iw
            max_h = H - 2 * margin - 60  # الصورة لازم تدخل في صفحة واحدة
            if h > max_h:
                w, h = w * max_h / h, max_h
            return w, h

        draw_paragraph("الرسوم التوضيحية" if rtl else "Illustrations", size=18,
                       color=PALETTE[0], rule=True, before=10,
                       keep_next=img_size(images[0])[1] + 50, gap=8)
        caps = list(captions or [])
        for idx, data in enumerate(images):
            w, h = img_size(data)
            cap = caps[idx] if idx < len(caps) else None
            if cap:
                draw_paragraph(cap, size=13, color=PALETTE[idx % len(PALETTE)],
                               keep_next=h + 16, gap=2)
            else:
                ensure(h + 16)
            state["y"] -= h
            c.drawImage(ImageReader(io.BytesIO(data)), (W - w) / 2, state["y"],
                        width=w, height=h)
            state["y"] -= 18

    c.save()
    return buf.getvalue()


# ---------------------------------------------------------------- الواجهة


def blue_header(text: str):
    st.markdown(
        f"""
        <style>
        .blue-header {{
            background: {PALETTE[0]};
            color: white;
            padding: 18px 24px;
            border-radius: 14px;
            text-align: center;
            font-size: 1.8rem;
            font-weight: 700;
            margin-bottom: 1.2rem;
        }}
        </style>
        <div class="blue-header">{text}</div>
        """,
        unsafe_allow_html=True,
    )


def reset_session():
    """يمسح كل بيانات الجلسة (الملخص والصور والشات) ويفرّغ مربع رفع الملف."""
    key = st.session_state.get("uploader_key", 0) + 1
    st.session_state.clear()
    st.session_state["uploader_key"] = key  # تغيير المفتاح = رفع ملف جديد من الصفر


def clear_chat():
    """يمسح سجل المحادثة فقط ويبقي الملخص."""
    st.session_state["chat_history"] = []


def main():
    st.set_page_config(page_title="AI STUDY ASSISTANT ", page_icon="📚")
    blue_header("📚 AI STUDY ASSISTANT")

    if not find_font_path():
        st.warning("لم أجد خطًا يدعم العربية. ضع ملف .ttf في مجلد fonts بجانب app.py.")

    with st.sidebar:
        st.header("الإعدادات")
        language = st.selectbox("summary language", ["Arabic", "English"])
        st.caption("CPU works on the moel، Processing needs from 1 to 3 minutes.")

        st.divider()
        st.subheader("الجلسة")
        if "result" in st.session_state:
            st.button("🧹 مسح المحادثة فقط", on_click=clear_chat, use_container_width=True)
        st.button(
            "🗑️ مسح الجلسة والبدء من جديد",
            on_click=reset_session,
            use_container_width=True,
        )

    uploaded = st.file_uploader(
        "Upload PDF File",
        type=["pdf"],
        key=f"uploader_{st.session_state.get('uploader_key', 0)}",
    )

    if uploaded and st.button("Start summary", type="primary"):
        text = extract_text(uploaded)
        if len(text) < 50:
            st.error("لم أستطع استخراج نص من الملف (ربما هو صور ممسوحة ضوئيًا).")
            st.stop()

        tok, model = load_qwen()
        status = st.empty()
        try:
            result = summarize(tok, model, text, language, status.info)
            status.info("رسم الصور التوضيحية...")
            images, captions = make_images(result, language)
        except Exception as e:
            st.error(f"حدث خطأ: {e}")
            st.stop()
        status.empty()

        st.session_state.update(
            result=result, images=images, captions=captions, language=language,
            doc_text=text, chat_history=[],
        )

    if "result" in st.session_state:
        result = st.session_state["result"]
        images = st.session_state["images"]
        captions = st.session_state["captions"]
        lang = st.session_state["language"]

        st.header(result["title"])
        st.subheader("الملخص" if lang == "Arabic" else "Summary")
        for sentence in result["sentences"]:
            st.markdown(f"- {sentence}")

        if images:
            st.subheader("الرسوم التوضيحية" if lang == "Arabic" else "Illustrations")
            st.image(images[0], caption=captions[0], use_container_width=True)
            cols = st.columns(2)
            for i, (img, cap) in enumerate(zip(images[1:], captions[1:])):
                with cols[i % 2]:
                    st.image(img, caption=cap, use_container_width=True)

        st.divider()
        try:
            st.download_button(
                "⬇️ Download PDF file",
                data=build_pdf(result, images, lang, captions),
                file_name="summary.pdf",
                mime="application/pdf",
            )
        except Exception as e:
            st.error(f"تعذر إنشاء ملف PDF: {e}")

        # ---- شات الأسئلة على الملف
        rtl = lang == "Arabic"
        if rtl:
            st.markdown(
                "<style>.stChatMessage{direction:rtl;text-align:right}</style>",
                unsafe_allow_html=True,
            )
        st.divider()
        st.subheader("💬 اسأل عن الملف" if rtl else "💬 Ask about the file")
        history = st.session_state.setdefault("chat_history", [])
        for m in history:
            with st.chat_message(m["role"]):
                st.write(m["content"])

        question = st.chat_input("اكتب سؤالك هنا..." if rtl else "Type your question...")
        if question:
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("جاري التفكير..." if rtl else "Thinking..."):
                    tok, model = load_qwen()
                    answer = answer_question(
                        tok, model, question, st.session_state["doc_text"],
                        result, history, lang,
                    )
                st.write(answer)
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
