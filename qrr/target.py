"""Which target model this run studies (no torch import; safe in every venv).

QRR_TARGET = "<hf id>@<revision>" selects the target; default is the original study model, Qwen3.5-9B.
Phase 10 (configs/hypotheses_v6.yaml phase10_spec) sets it to Llama-3.1-8B-Instruct on its own sandbox and HF dataset.
"""
import os

QWEN35 = "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
LLAMA31 = "meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659"
TARGET = os.environ.get("QRR_TARGET", QWEN35)
TARGET_ID, TARGET_REV = TARGET.split("@")
IS_QWEN35 = TARGET_ID.startswith("Qwen/Qwen3.5")
