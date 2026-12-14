"""
نسخة خفيفة مناسبة لـ Streamlit Community Cloud (بدون API):
- التلخيص: Qwen2.5-0.5B-Instruct (نموذج صغير يعمل على CPU وبرام قليل)
- الصور: بتتولد بالكود نفسه (خريطة ذهنية + بطاقات معلومات) بدون نموذج صور
- تصدير PDF: reportlab مع دعم العربية

ملاحظة: نماذج توليد الصور (Stable Diffusion وغيرها) أكبر من أن تعمل على
الرام المتاح في Streamlit Cloud، لذلك الصور هنا إنفوجرافيك مرسوم بـ Pillow.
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
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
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


def parse_structured(raw: str):
    title = re.search(r"TITLE:\s*(.+)", raw)
    summ = re.search(r"SUMMARY:\s*(.*?)(?=\n\s*POINTS:|\Z)", raw, re.S)
    pts = re.search(r"POINTS:\s*(.*)", raw, re.S)

    points = []
    if pts:
        for line in pts.group(1).splitlines():
            line = re.sub(r"^(\s*[-•*]|\s*\d+[.)])\s*", "", line).strip()
            if line:
                points.append(line)

    summary = summ.group(1).strip() if summ else raw.strip()
    if not points:  # احتياطي لو النموذج الصغير تجاهل الصيغة
        sentences = re.split(r"(?<=[.!؟?])\s+", summary)
        points = [s.strip() for s in sentences if len(s.strip()) > 15][:5]

    return {
        "title": title.group(1).strip() if title else "Summary",
        "summary": summary,
        "key_points": points[:6],
    }


def summarize(tok, model, text: str, language: str, progress):
    chunks = split_chunks(text)
    lang_rule = f"Write in {language}."

    material = chunks[0]
    if len(chunks) > 1:
        partials = []
        for i, ch in enumerate(chunks):
            progress(f"Summary the part {i + 1} from {len(chunks)}...")
            partials.append(
                chat(
                    tok, model,
                    "You are a careful educational summarizer.",
                    f"Summarize this text in 3 sentences. {lang_rule}\n\n{ch}",
                    max_new_tokens=180,
                )
            )
        material = "\n\n".join(partials)

    progress("Writing the final summary...")
    raw = chat(
        tok, model,
        "You are an expert educational content designer.",
        (
            f"Using the material below, produce a study summary. {lang_rule}\n"
            "Use EXACTLY this format, keeping the English markers:\n"
            "TITLE: <short title, max 6 words>\n"
            "SUMMARY: <one clear paragraph>\n"
            "POINTS:\n- <key point, max 12 words>\n- <key point>\n- <key point>\n- <key point>\n\n"
            f"Material:\n{material}"
        ),
        max_new_tokens=450,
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


# ---------------------------------------------------------------- الصور (Pillow)


def load_font(size: int):
    path = find_font_path()
    if not path:
        raise RuntimeError("لا يوجد خط متاح. ضعي ملف .ttf في مجلد fonts.")
    # BASIC حتى لا يعيد Pillow ترتيب العربي مرة ثانية بعد معالجتنا له
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def wrap_pil(text, font, max_w, rtl):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if font.getlength(_shape(trial, rtl)) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def short_label(text: str, max_words: int = 5) -> str:
    """يحوّل النقطة لعنوان قصير: يقطع عند أول نقطتين/فاصلة، ثم يحدد عدد الكلمات."""
    t = text.strip().strip(".،؛;:!؟?")
    for sep in (":", " - ", " – ", "—", "،", ",", "."):
        if sep in t:
            head = t.split(sep)[0].strip()
            if len(head.split()) >= 2:
                t = head
                break
    return " ".join(t.split()[:max_words])


_DANGLING = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "and", "or", "with",
    "by", "from", "as", "is", "are", "that", "which",
    "في", "من", "على", "إلى", "الى", "عن", "و", "أو", "مع", "التي", "الذي", "هو", "هي",
}


def fit_label(text, font, max_w, max_lines, rtl, max_words=5):
    """يرجّع أسطر العنوان بحيث يظهر كاملًا داخل الصورة (يقلل الكلمات لو لزم)."""
    words = short_label(text, max_words).split()
    while words:
        # لا ننهي العنوان بحرف جر أو رابط (مثل: "to" أو "في")
        while len(words) > 1 and words[-1].lower() in _DANGLING:
            words.pop()
        lines = wrap_pil(" ".join(words), font, max_w, rtl)
        fits = all(font.getlength(_shape(l, rtl)) <= max_w for l in lines)
        if len(lines) <= max_lines and fits:
            return lines
        words.pop()
    return [text.split()[0]] if text.split() else [""]


def to_png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_card(index: int, text: str, rtl: bool, color: str) -> bytes:
    W, H = 900, 420
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((10, 10, W - 10, H - 10), radius=28, fill=color)

    cx = W - 110 if rtl else 110
    d.ellipse((cx - 55, H // 2 - 55, cx + 55, H // 2 + 55), fill="white")
    d.text((cx, H // 2), str(index), font=load_font(56), fill=color, anchor="mm")

    font = load_font(46)
    x0, x1 = (50, W - 200) if rtl else (200, W - 50)
    lines = fit_label(text, font, x1 - x0, 3, rtl, max_words=6)
    lh = 66
    y = H // 2 - (len(lines) * lh) // 2
    for line in lines:
        shaped = _shape(line, rtl)
        if rtl:
            d.text((x1, y), shaped, font=font, fill="white", anchor="ra")
        else:
            d.text((x0, y), shaped, font=font, fill="white", anchor="la")
        y += lh
    return to_png(img)


def make_mind_map(title: str, points, rtl: bool) -> bytes:
    W, H = 1100, 760
    img = Image.new("RGB", (W, H), "#F7F9FC")
    d = ImageDraw.Draw(img)
    node_font, title_font = load_font(26), load_font(34)
    cx, cy = W // 2, H // 2
    node_w = 330

    left, right = points[0::2], points[1::2]
    nodes = []
    for items, x in ((left, 190), (right, W - 190)):
        for j, t in enumerate(items):
            nodes.append((t, x, int((j + 1) * H / (len(items) + 1))))

    # الخطوط أولًا
    for i, (_, x, y) in enumerate(nodes):
        d.line((cx, cy, x, y), fill=PALETTE[i % len(PALETTE)], width=4)

    # المركز
    t_lines = fit_label(title, title_font, 290, 3, rtl, max_words=6)
    eh = 70 + len(t_lines) * 44
    d.ellipse((cx - 200, cy - eh // 2, cx + 200, cy + eh // 2), fill="#1F2937")
    y = cy - (len(t_lines) - 1) * 22
    for line in t_lines:
        d.text((cx, y), _shape(line, rtl), font=title_font, fill="white", anchor="mm")
        y += 44

    # العقد
    for i, (t, x, y) in enumerate(nodes):
        color = PALETTE[i % len(PALETTE)]
        lines = fit_label(t, node_font, node_w - 30, 2, rtl, max_words=5)
        nh = len(lines) * 34 + 26
        d.rounded_rectangle(
            (x - node_w // 2, y - nh // 2, x + node_w // 2, y + nh // 2),
            radius=18, fill="white", outline=color, width=4,
        )
        ty = y - (len(lines) - 1) * 17
        for line in lines:
            d.text((x, ty), _shape(line, rtl), font=node_font, fill="#1F2937", anchor="mm")
            ty += 34
    return to_png(img)


def make_images(result: dict, language: str, n_cards: int):
    rtl = language == "Arabic"
    points = result["key_points"]
    images, captions = [], []
    if points:
        images.append(make_mind_map(result["title"], points, rtl))
        captions.append("خريطة ذهنية" if rtl else "Mind map")
    for i, p in enumerate(points[:n_cards]):
        images.append(make_card(i + 1, p, rtl, PALETTE[i % len(PALETTE)]))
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
        shaped = _shape(text, rtl)
        c.setFillColor(HexColor(color))
        c.setFont(FONT_NAME, size)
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

    # العنوان الرئيسي
    draw_paragraph(result.get("title", "Summary"), size=22, color=PALETTE[0], rule=True, gap=12)

    # الملخص
    draw_paragraph("الملخص" if rtl else "Summary", size=16, color=PALETTE[0],
                   rule=True, before=6, keep_next=40, gap=6)
    draw_paragraph(result["summary"], size=12, gap=10)

    # النقاط الرئيسية: العنوان في سطر، والشرح في سطر تحته
    if result["key_points"]:
        draw_paragraph("النقاط الرئيسية" if rtl else "Key Points", size=16, color=PALETTE[0],
                       rule=True, before=10, keep_next=50, gap=6)
        for i, point in enumerate(result["key_points"]):
            color = PALETTE[i % len(PALETTE)]
            head, _, desc = point.partition(":")
            if desc.strip() and 1 <= len(head.split()) <= 8 and not head.strip().isdigit():
                draw_paragraph(head.strip(), size=13, indent=16, bullet=True,
                               color=color, keep_next=30, gap=1)
                draw_paragraph(desc.strip(), size=12, indent=16, gap=8)
            else:
                draw_paragraph(point, size=12, indent=16, bullet=True, color=color, gap=8)

    # الرسوم التوضيحية: اسم كل صورة في سطر لوحده فوقها
    if images:
        _r0 = ImageReader(io.BytesIO(images[0]))
        _w0 = min(content_w, 440)
        _h0 = _w0 * _r0.getSize()[1] / _r0.getSize()[0]
        # العنوان لا يبقى وحده: لو الصورة الأولى مش هتيجي معاه، ينزل للصفحة الجديدة
        draw_paragraph("الرسوم التوضيحية" if rtl else "Illustrations", size=16,
                       color=PALETTE[0], rule=True, before=10, keep_next=_h0 + 50, gap=8)
        caps = list(captions or [])
        for idx, data in enumerate(images):
            reader = ImageReader(io.BytesIO(data))
            iw, ih = reader.getSize()
            w = min(content_w, 440)
            h = w * ih / iw
            cap = caps[idx] if idx < len(caps) else None
            if cap:
                draw_paragraph(cap, size=13, color=PALETTE[idx % len(PALETTE)],
                               keep_next=h + 16, gap=2)
            else:
                ensure(h + 16)
            state["y"] -= h
            c.drawImage(reader, (W - w) / 2, state["y"], width=w, height=h)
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
        n_cards = st.slider("Number of cards", 1, 6, 3)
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
            images, captions = make_images(result, language, n_cards)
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
        st.subheader("الملخص")
        st.write(result["summary"])
        if result["key_points"]:
            st.subheader("النقاط الرئيسية")
            for point in result["key_points"]:
                st.markdown(f"- {point}")

        if images:
            st.subheader("الرسوم التوضيحية")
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
