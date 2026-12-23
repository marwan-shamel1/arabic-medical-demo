# مساعد طبي بالعربية - demo

Arabic medical information demo: `Qwen/Qwen2.5-1.5B-Instruct` with the LoRA adapter
[marwan-shamel1/arabic-medical-qwen2.5-1.5b-lora](https://huggingface.co/marwan-shamel1/arabic-medical-qwen2.5-1.5b-lora), running 4-bit quantized on CPU.

Type symptoms in Arabic (Egyptian colloquial works) and get the likely conditions and general information in clear Arabic, with no doses or prescriptions, ending with the disclaimer line.

- One text box and one answer area, Arabic right-to-left.
- System prompt is the one the adapter was trained with; generation is `max_new_tokens=200`, `temperature=0.7`.
- The model is loaded 4-bit (bitsandbytes nf4) and cached with `st.cache_resource`, because the free tier has no GPU and little RAM. A reply takes a minute or two.
- Known weaknesses: it sometimes invents details the user did not give, and its differentials are not always right. Training data quality, not a medical product, and nothing here has been reviewed by a clinician.

هذه معلومات عامة وليست تشخيصًا، ولا تغني عن زيارة الطبيب.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```
