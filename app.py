# -*- coding: utf-8 -*-
"""Arabic medical information demo: Qwen2.5-1.5B-Instruct + LoRA adapter, merged GGUF Q4_K_M on CPU."""
import os

import streamlit as st
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

REPO = "marwan-shamel1/arabic-medical-qwen2.5-1.5b-gguf"
FILE = "med-q4km.gguf"

SYSTEM = (
    "أنت مساعد طبي بالعربية. المستخدم يوصف أعراضه، وأحيانًا بالمصري، وأنت ترد بعربية واضحة ومبسطة.\n"
    "قواعد ثابتة:\n"
    "1) اذكر الأمراض أو الحالات المحتملة، وابدأ بالأكثر شيوعًا.\n"
    "2) اشرح المعلومات العامة عن كل حالة: معناها، وأسبابها الشائعة، ومتى يجب زيارة الطبيب.\n"
    "3) ممنوع منعًا تامًا ذكر جرعات أو مقادير أو أرقام تحاليل أو تعليمات تناول دواء. يجوز فقط ذكر الفئة الدوائية الشائعة.\n"
    "4) لا تصف دواءً ولا تكتب وصفة.\n"
    "5) اختم كل رد بجملة: هذه معلومات عامة وليست تشخيصًا، ولا تغني عن زيارة الطبيب.\n"
    "6) لو الأعراض خطيرة (ألم صدر، ضيق نفس، فقدان وعي، نزيف شديد) اطلب منه التوجه للطوارئ فورًا."
)

st.set_page_config(page_title="مساعد طبي بالعربية", page_icon="🩺", layout="centered")

st.markdown(
    """
    <style>
    .stApp { direction: rtl; text-align: right; }
    .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3 { direction: rtl; text-align: right; }
    textarea { direction: rtl; text-align: right; font-size: 17px !important; line-height: 1.9 !important; }
    div[data-testid="stTextArea"] textarea { min-height: 110px; }
    .answer { direction: rtl; text-align: right; font-size: 17px; line-height: 2.0; white-space: pre-wrap;
              background: #f7f9f8; border: 1px solid #e2e8e4; border-radius: 10px; padding: 16px 18px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("## 🩺 مساعد طبي بالعربية")
st.caption("اكتب الأعراض أو السؤال (مصري أو فصحى)، ويطلع لك رد بالحالات المحتملة والمعلومات العامة عنها. "
           "لا يوصف دواء ولا يعطي جرعات.")


@st.cache_resource(show_spinner=False)
def load_model():
    path = hf_hub_download(repo_id=REPO, filename=FILE)
    return Llama(model_path=path, n_ctx=1024, n_threads=2, n_batch=128, verbose=False)


def generate(llm, question):
    out = llm.create_chat_completion(
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": question}],
        max_tokens=150,
        temperature=0.7,
        top_p=0.9,
        repeat_penalty=1.1,
    )
    return out["choices"][0]["message"]["content"].strip()


with st.spinner("جاري تحميل الموديل... أول تحميل ياخد شوية وقت"):
    llm = load_model()

question = st.text_area("الأعراض أو السؤال", placeholder="مثال: عندي صداع من يومين ودوخة لما أقف")
go = st.button("اسأل", type="primary", use_container_width=True)

if go and question.strip():
    with st.spinner("بفكر..."):
        text = generate(llm, question.strip())
    st.markdown(f'<div class="answer">{text}</div>', unsafe_allow_html=True)
elif go:
    st.info("اكتب الأعراض أو السؤال الأول.")

st.markdown("---")
st.caption("هذه معلومات عامة وليست تشخيصًا، ولا تغني عن زيارة الطبيب. "
           "الموديل صغير (1.5B) ومدرَّب على بيانات عامة. مشروع تعليمي، ولم يراجعه طبيب.")
