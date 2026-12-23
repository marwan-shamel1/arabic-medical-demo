# -*- coding: utf-8 -*-
"""Arabic medical information demo: Qwen2.5-1.5B-Instruct + QLoRA adapter, 4-bit CPU inference."""
import gc

import torch
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "marwan-shamel1/arabic-medical-qwen2.5-1.5b-lora"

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
    tok = AutoTokenizer.from_pretrained(BASE)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()

    # The adapter repo's tokenizer does not always carry the special tokens, so pin them
    # explicitly from the base config and never hand generate() a None id.
    eos_id = tok.eos_token_id
    if eos_id is None:
        eos_id = getattr(model.config, "eos_token_id", None)
    if tok.pad_token_id is None and eos_id is not None:
        tok.pad_token_id = eos_id
    gen_cfg = model.generation_config
    if eos_id is not None:
        gen_cfg.eos_token_id = eos_id
    if tok.pad_token_id is not None:
        gen_cfg.pad_token_id = tok.pad_token_id
    gc.collect()
    return tok, model


def generate(tok, model, question):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    input_ids = enc["input_ids"] if hasattr(enc, "keys") else enc
    kwargs = dict(
        attention_mask=torch.ones_like(input_ids),
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
    )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is not None:
        kwargs["pad_token_id"] = pad_id
    with torch.no_grad():
        out = model.generate(input_ids, **kwargs)
    return tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True).strip()


with st.spinner("جاري تحميل الموديل... أول تحميل ياخد شوية وقت"):
    tok, model = load_model()

question = st.text_area("الأعراض أو السؤال", placeholder="مثال: عندي صداع من يومين ودوخة لما أقف")
go = st.button("اسأل", type="primary", use_container_width=True)

if go and question.strip():
    with st.spinner("بفكر... الرد بياخد من دقيقة لدقيقتين على المعالج"):
        text = generate(tok, model, question.strip())
    st.markdown(f'<div class="answer">{text}</div>', unsafe_allow_html=True)
elif go:
    st.info("اكتب الأعراض أو السؤال الأول.")

st.markdown("---")
st.caption("هذه معلومات عامة وليست تشخيصًا، ولا تغني عن زيارة الطبيب. "
           "الموديل صغير (1.5B) ومدرَّب على بيانات عامة، وأداؤه على المعالج فقط أبطأ من المعتاد. "
           "مشروع تعليمي، ولم يراجعه طبيب.")
