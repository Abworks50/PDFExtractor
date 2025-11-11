import json
import os
import glob
import re
import torch
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from langchain_core.output_parsers import JsonOutputParser
from transformers import BitsAndBytesConfig


# --- 1. Define Directories ---
INTERMEDIATE_TEXT_DIR = "intermediate_text"
STRUCTURED_OUTPUT_DIR = "structured_outputs"

os.makedirs(STRUCTURED_OUTPUT_DIR, exist_ok=True)


# --- 2. Load LLM with 4-bit quantization (GPU efficient) ---
print("Loading model (microsoft/Phi-3-mini-128k-instruct)...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

llm = HuggingFacePipeline.from_model_id(
    model_id="microsoft/Phi-3-mini-128k-instruct",
    task="text-generation",
    model_kwargs={
        "quantization_config": quant_config,
        "device_map": "cuda" if torch.cuda.is_available() else "cpu",
    },
    pipeline_kwargs={
        "max_new_tokens": 1024,
        "do_sample": True,
        "temperature": 0.1,
    },
)

print(f"Model loaded successfully on device: {next(llm.pipeline.model.parameters()).device}")


# --- 3. Define Prompt and Parser ---
parser = JsonOutputParser()

prompt = PromptTemplate(
    template="""
You are a professional data extractor with 40 years of experience. Your task is to extract all structured data from the following PDF text.
The text may contain both tabular and non-tabular data.
You MUST respond with a single JSON object containing "tables" and "non_tabular_summary".

1. Tables:
- Identify all tables. Capture the headers and all rows.
- Return them under the "tables" key as a list of objects.
- Example format:
  "tables": [
    {{
      "table_id": "table_1",
      "columns": [[column names of the table]],
      "rows": [[values for each row seperated by comma]]
    }}
  ]

2. Non-tabular data:
"non_tabular_summary": Extract all the non-tabular data from the document and generate a concise summary of it and store it.

PDF text to analyze:
{content}

Guidelines:
- Include both "tables" and "non_tabular_summary", even if they are empty.
- Your entire response must be ONLY the JSON object, starting with {{ and ending with }}.
- Do not add any preamble, explanations, or markdown tags.

{format_instruction}
""",
    input_variables=["content"],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)


# --- 4. Main Processing Loop ---
intermediate_files = glob.glob(os.path.join(INTERMEDIATE_TEXT_DIR, "*.json"))
print(f"\nFound {len(intermediate_files)} intermediate JSON files to process.\n")

if not intermediate_files:
    print(f"Error: No JSON files found in '{INTERMEDIATE_TEXT_DIR}'.")
    print("Please run the Phase 1/2 (PyMuPDF) extraction first.")
    exit()


def extract_json_output(content: str):
    """Invoke model, parse JSON, retry if malformed."""
    raw_output = llm.invoke(prompt.format(content=content))

    # Try normal parsing
    try:
        return parser.parse(raw_output)
    except Exception:
        # Fallback regex-based extraction
        json_texts = re.findall(r"\{[\s\S]*\}", raw_output)
        if json_texts:
            try:
                return json.loads(json_texts[-1])  # last valid JSON block
            except json.JSONDecodeError:
                pass
        # Retry once with shorter input (in case of context overflow)
        short_content = content[:8000]
        raw_retry = llm.invoke(prompt.format(content=short_content))
        json_texts = re.findall(r"\{[\s\S]*\}", raw_retry)
        if json_texts:
            try:
                return json.loads(json_texts[-1])
            except json.JSONDecodeError:
                raise ValueError("Retry also produced invalid JSON.")
        raise ValueError("No valid JSON found in model output.")


# --- 5. Process Each File ---
for json_path in intermediate_files:
    pdf_filename = os.path.basename(json_path)
    output_path = os.path.join(STRUCTURED_OUTPUT_DIR, pdf_filename)

    if os.path.exists(output_path):
        print(f"[*] Skipping {pdf_filename} (already processed)")
        continue

    print(f"[+] Processing {pdf_filename}...")
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            pdf_data = json.load(f)

        content_list = [page.get("text", "") for page in pdf_data.get("pages", [])]
        content = "\n\n--- Page Break ---\n\n".join(content_list)

        if not content.strip():
            print(f"[-] No text content in {pdf_filename}, saving empty structure.")
            result = {"tables": [], "non_tabular_summary": ""}
        else:
            result = extract_json_output(content)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)

        print(f"[+] Saved structured output for {pdf_filename}\n")

        # Free GPU memory after each file
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"[!] FAILED to process {pdf_filename}: {e}")
        with open(output_path + ".error", "w", encoding="utf-8") as f:
            json.dump({"error": str(e)}, f, indent=4)


print("\n--- All Processing Complete ---")
print(f"Structured JSON files saved to: {STRUCTURED_OUTPUT_DIR}")
print("You can now run the Phase 5 aggregation script.")
