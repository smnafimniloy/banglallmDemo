# banglallmDemo
A demo website to check the early version of BanglaLLM

Live demo: https://huggingface.co/spaces/smnafimniloy/banglallm-demo

## Model
- Weights: https://huggingface.co/smnafimniloy/banglallm-500m
- LLaMA architecture trained from scratch: 24 layers, hidden size 1024, 16 attention heads (8 KV heads), 8,192 context
- 500,417,536 parameters
- SentencePiece Unigram tokenizer, 60,000 vocabulary

## Run locally
```bash
pip install streamlit torch transformers sentencepiece safetensors huggingface_hub
streamlit run banglallm_streamlit.py -- --models-root ./BanglaLLM
```
If no model is found in `./BanglaLLM`, the app downloads `smnafimniloy/banglallm-500m` from Hugging Face. Set the `HF_REPO` environment variable (or secret) to use a different repo.
