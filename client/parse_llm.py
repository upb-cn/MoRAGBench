from classes.llm import SupportedLLMDType, SupportedLLM, LLM
import json
import os
from huggingface_hub import snapshot_download, hf_hub_download
from huggingface_hub.utils import HfHubHTTPError
import shutil

# LLM Tuple of (hf_model_path, not_supported_dtype)
LLM_CONFIGS = {
    SupportedLLM.QWEN25_0_5B: ("onnx-community/Qwen2.5-0.5B", None),
    SupportedLLM.QWEN25_1_5B: ("onnx-community/Qwen2.5-1.5B", None),
    SupportedLLM.LLAMA32_1B: ("onnx-community/Llama-3.2-1B-Instruct-ONNX", None),
    SupportedLLM.SMOLLM2_1_7B: ("HuggingFaceTB/SmolLM2-1.7B-Instruct", None),
    SupportedLLM.QWEN3_0_6B: ("onnx-community/Qwen3-0.6B-ONNX", None),
    SupportedLLM.QWEN3_1_7B: ("onnx-community/Qwen3-1.7B-ONNX", None),
}

# Qwen3: (model file, sidecar files) per dtype. Sidecars keep their original
# names because the .onnx graph refers to them by name.
QWEN3_FILES_BY_DTYPE = {
    SupportedLLM.QWEN3_0_6B: {
        SupportedLLMDType.FLOAT32: ("model.onnx", ["model.onnx_data"]),
        SupportedLLMDType.INT8: ("model_int8.onnx", []),
        SupportedLLMDType.UINT8: ("model_uint8.onnx", []),
        SupportedLLMDType.BNB4: ("model_bnb4.onnx", []),
        SupportedLLMDType.Q4: ("model_q4.onnx", []),
    },
    SupportedLLM.QWEN3_1_7B: {
        SupportedLLMDType.FLOAT32: ("model.onnx", ["model.onnx_data"]),
        SupportedLLMDType.INT8: ("model_int8.onnx", []),
        SupportedLLMDType.UINT8: ("model_uint8.onnx", []),
        SupportedLLMDType.BNB4: ("model_bnb4.onnx", []),
        SupportedLLMDType.Q4: ("model_q4.onnx", []),
    },
}

# float16 and q4f16 exports use a float16 KV cache, but OnnxModel builds
# float32 tensors (same limitation as Llama q4f16), so they are rejected early.
QWEN3_UNSUPPORTED_DTYPES = {SupportedLLMDType.FLOAT16, SupportedLLMDType.Q4F16}


def make_qwen3_tokenizer_compatible(dir_path: str, token: str | None):
    """The native qwen_tokenizer library fails on Qwen3's tokenizer.json
    ("Failed to init tokenizer"). Qwen3 shares Qwen2.5's BPE vocab and adds a few
    tokens (<think>, </think>, tool tokens), so we write Qwen2.5's tokenizer.json
    (known to load) with Qwen3's added_tokens. Refuses if the vocab differs."""
    q3_path = os.path.join(dir_path, "tokenizer.json")
    q25_path = hf_hub_download("onnx-community/Qwen2.5-0.5B", "tokenizer.json", token=token)

    with open(q3_path, encoding="utf-8") as f:
        q3 = json.load(f)
    with open(q25_path, encoding="utf-8") as f:
        q25 = json.load(f)

    q25_added = {t["id"]: t["content"] for t in q25["added_tokens"]}
    q3_added = {t["id"]: t["content"] for t in q3["added_tokens"]}
    if (
        q3["model"]["vocab"] != q25["model"]["vocab"]
        or q3.get("pre_tokenizer") != q25.get("pre_tokenizer")
        or any(q3_added.get(i) != c for i, c in q25_added.items())
    ):
        raise RuntimeError("Qwen3 tokenizer differs from Qwen2.5; cannot build a compatible tokenizer.json")

    fixed = dict(q25)
    fixed["added_tokens"] = q3["added_tokens"]
    with open(q3_path, "w", encoding="utf-8") as f:
        json.dump(fixed, f, ensure_ascii=False)


def parse_llm(llm: LLM, token: str | None, llm_dir: str):
    name = llm.model_name
    dtype = llm.dtype

    # Prepare config
    llm_hf_path = LLM_CONFIGS[name][0]
    non_supported_dtype = LLM_CONFIGS[name][1]

    # Check dtype support
    if non_supported_dtype is not None and dtype == non_supported_dtype:
        raise ValueError(f"Dtype {dtype.value} is not supported for LLM {name.value}")

    dir_path = f"{llm_dir}/{name.value}_{dtype.value}"
    os.makedirs(dir_path, exist_ok=True)

    if name == SupportedLLM.QWEN25_0_5B or name == SupportedLLM.QWEN25_1_5B:
        # Figure out model file name based on dtype
        MODEL_NAME_BY_DTYPE = {
            SupportedLLMDType.FLOAT32: "model.onnx",
            SupportedLLMDType.FLOAT16: "model_fp16.onnx",
            SupportedLLMDType.INT8: "model_int8.onnx",
            SupportedLLMDType.UINT8: "model_uint8.onnx",
            SupportedLLMDType.BNB4: "model_bnb4.onnx",
            SupportedLLMDType.Q4: "model_q4.onnx",
            SupportedLLMDType.Q4F16: "model_q4f16.onnx",
        }
        model_name = MODEL_NAME_BY_DTYPE.get(dtype)

        # Load LLM
        try:
            snapshot_download(
                repo_id=llm_hf_path,
                local_dir=dir_path,
                token=token,
                allow_patterns=[
                    "tokenizer.json",
                    f"onnx/{model_name}",
                ],
            )

            # Now move onnx/model_name to to dir_path/model.onnx
            shutil.move(
                os.path.join(dir_path, "onnx", model_name),
                os.path.join(dir_path, "model.onnx"),
            )

            # Remove empty onnx directory
            os.removedirs(os.path.join(dir_path, "onnx"))

        except HfHubHTTPError as e:
            # Authentication / authorization errors
            if e.response is not None and e.response.status_code in (401, 403):
                raise RuntimeError("Invalid or missing Hugging Face token") from e
            else:
                raise RuntimeError("Error downloading LLM model") from e

    # Llama 3.2
    elif name == SupportedLLM.LLAMA32_1B:
        MODEL_NAME_BY_DTYPE = {
            SupportedLLMDType.FLOAT32: ("model.onnx", ["model.onnx_data", "model.onnx_data_1", "model.onnx_data_2"]),
            SupportedLLMDType.FLOAT16: ("model_fp16.onnx", ["model_fp16.onnx_data", "model_fp16.onnx_data_1"]),
            SupportedLLMDType.INT8: ("model_int8.onnx", []),
            SupportedLLMDType.UINT8: ("model_uint8.onnx", []),
            SupportedLLMDType.BNB4: ("model_bnb4.onnx", []),
            SupportedLLMDType.Q4: ("model_q4.onnx", ["model_q4.onnx_data"]),
            SupportedLLMDType.Q4F16: ("model_q4f16.onnx", ["model_q4f16.onnx_data"]),
        }

        if dtype not in MODEL_NAME_BY_DTYPE:
            raise ValueError(f"Dtype {dtype.value} is not supported for {name.value}")

        model_name, sidecar_names = MODEL_NAME_BY_DTYPE[dtype]

        # Build list of model files to download from new repo (better maintained, all dtypes)
        model_patterns = [f"onnx/{model_name}"]
        for sidecar in sidecar_names:
            model_patterns.append(f"onnx/{sidecar}")

        try:
            # Download model weights from new repo
            snapshot_download(
                repo_id=llm_hf_path,
                local_dir=dir_path,
                token=token,
                allow_patterns=model_patterns,
            )

            # Download tokenizer from GENAI-ONNX repo — required because the
            # native qwen_tokenizer library fails to initialize with the new
            # repo's tokenizer.json format (confirmed: "Failed to init tokenizer")
            genai_folder = "cpu_and_mobile/cpu-int4-rtn-block-32-acc-level-4"
            snapshot_download(
                repo_id="onnx-community/Llama-3.2-1B-Instruct-GENAI-ONNX",
                local_dir=dir_path,
                token=token,
                allow_patterns=[f"{genai_folder}/tokenizer.json"],
            )

            # Move model file to dir_path root as model.onnx
            shutil.move(
                os.path.join(dir_path, "onnx", model_name),
                os.path.join(dir_path, "model.onnx"),
            )

            # Move sidecar files keeping their original names
            for sidecar in sidecar_names:
                shutil.move(
                    os.path.join(dir_path, "onnx", sidecar),
                    os.path.join(dir_path, sidecar),
                )

            # Move tokenizer from GENAI-ONNX nested folder to root
            shutil.move(
                os.path.join(dir_path, genai_folder, "tokenizer.json"),
                os.path.join(dir_path, "tokenizer.json"),
            )

            # Clean up empty folders
            shutil.rmtree(os.path.join(dir_path, "cpu_and_mobile"), ignore_errors=True)
            os.removedirs(os.path.join(dir_path, "onnx"))

        except HfHubHTTPError as e:
            if e.response is not None and e.response.status_code in (401, 403):
                raise RuntimeError("Invalid or missing Hugging Face token") from e
            else:
                raise RuntimeError("Error downloading LLM model") from e
    # SmolLM2 1.7B
    elif name == SupportedLLM.SMOLLM2_1_7B:
        MODEL_NAME_BY_DTYPE = {
            SupportedLLMDType.FLOAT32: ("model.onnx", ["model.onnx_data"]),
            SupportedLLMDType.FLOAT16: ("model_fp16.onnx", ["model_fp16.onnx_data"]),
            SupportedLLMDType.INT8: ("model_int8.onnx", []),
            SupportedLLMDType.UINT8: ("model_uint8.onnx", []),
            SupportedLLMDType.BNB4: ("model_bnb4.onnx", []),
            SupportedLLMDType.Q4: ("model_q4.onnx", []),
            SupportedLLMDType.Q4F16: ("model_q4f16.onnx", []),
        }

        if dtype not in MODEL_NAME_BY_DTYPE:
            raise ValueError(f"Dtype {dtype.value} is not supported for {name.value}")

        model_name, sidecar_names = MODEL_NAME_BY_DTYPE[dtype]

        patterns = ["tokenizer.json", f"onnx/{model_name}"]
        for sidecar in sidecar_names:
            patterns.append(f"onnx/{sidecar}")

        try:
            snapshot_download(
                repo_id=llm_hf_path,
                local_dir=dir_path,
                token=token,
                allow_patterns=patterns,
            )

            shutil.move(
                os.path.join(dir_path, "onnx", model_name),
                os.path.join(dir_path, "model.onnx"),
            )

            for sidecar in sidecar_names:
                shutil.move(
                    os.path.join(dir_path, "onnx", sidecar),
                    os.path.join(dir_path, sidecar),
                )

            os.removedirs(os.path.join(dir_path, "onnx"))

        except HfHubHTTPError as e:
            if e.response is not None and e.response.status_code in (401, 403):
                raise RuntimeError("Invalid or missing Hugging Face token") from e
            else:
                raise RuntimeError("Error downloading LLM model") from e
    # Qwen3 (0.6B / 1.7B)
    elif name in (SupportedLLM.QWEN3_0_6B, SupportedLLM.QWEN3_1_7B):
        if dtype in QWEN3_UNSUPPORTED_DTYPES:
            raise ValueError(
                f"Dtype {dtype.value} is not supported for {name.value}: it needs a float16 KV cache, "
                f"which the ONNX engine does not support yet"
            )

        model_name, sidecar_names = QWEN3_FILES_BY_DTYPE[name][dtype]

        patterns = ["tokenizer.json", f"onnx/{model_name}"]
        for sidecar in sidecar_names:
            patterns.append(f"onnx/{sidecar}")

        try:
            snapshot_download(
                repo_id=llm_hf_path,
                local_dir=dir_path,
                token=token,
                allow_patterns=patterns,
            )

            shutil.move(
                os.path.join(dir_path, "onnx", model_name),
                os.path.join(dir_path, "model.onnx"),
            )

            for sidecar in sidecar_names:
                shutil.move(
                    os.path.join(dir_path, "onnx", sidecar),
                    os.path.join(dir_path, sidecar),
                )

            os.removedirs(os.path.join(dir_path, "onnx"))

            make_qwen3_tokenizer_compatible(dir_path, token)

        except HfHubHTTPError as e:
            if e.response is not None and e.response.status_code in (401, 403):
                raise RuntimeError("Invalid or missing Hugging Face token") from e
            else:
                raise RuntimeError("Error downloading LLM model") from e
    print(f"\nINFO: LLM has been downloaded and saved at: {dir_path}")
