"""
ExamPilot — Standardized Prompt Templates & JSON Output Normalizer

Provides uniform instructions for all benchmarked models to ensure fair,
unbiased evaluations, configurable token budgeting, strict JSON Schema
structured outputs, and robust JSON extraction with explicit confidence handling
and strict privacy enforcement (never exposing private reasoning_content or hidden chain-of-thought).
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.config import get_settings


def _clean_privacy_content(text: str) -> str:
    """Remove any <think>...</think> tags or private chain-of-thought leaked by reasoning models."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"<thought>[\s\S]*?</thought>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def get_max_tokens_for_type(question_type: str | None) -> int:
    """
    Return the configurable token budget for the specified question type.
    Reads dynamically from application settings with defaults:
    MCQ=350, NUMERICAL=300, SQL=450, THEORY=500, CODING=800, DEBUGGING=800, OUTPUT_PREDICTION=500.
    """
    settings = get_settings()
    if not question_type:
        return settings.TOKEN_BUDGET_DEFAULT
    q_type_upper = question_type.upper()
    if q_type_upper == "MCQ":
        return settings.TOKEN_BUDGET_MCQ
    elif q_type_upper == "NUMERICAL":
        return settings.TOKEN_BUDGET_NUMERICAL
    elif q_type_upper == "SQL":
        return settings.TOKEN_BUDGET_SQL
    elif q_type_upper == "THEORY":
        return settings.TOKEN_BUDGET_THEORY
    elif q_type_upper in ["CODING", "DEBUGGING"]:
        return settings.TOKEN_BUDGET_CODING
    elif q_type_upper == "OUTPUT_PREDICTION":
        return settings.TOKEN_BUDGET_DEFAULT
    return settings.TOKEN_BUDGET_DEFAULT



def build_json_schema_for_type(question_type: str | None) -> dict[str, Any]:
    """
    Construct an OpenAI-compatible JSON Schema response_format payload.

    Ensures strict grammar constraint:
    - strict: True
    - additionalProperties: False
    - required: ["confidence", "answer", "reasoning"]
    """
    q_type_name = (question_type or "general").lower()
    if q_type_name == "coding":
        properties = {
            "confidence": {
                "type": "number",
                "description": "Model self-reported confidence score between 0.0 and 1.0",
            },
            "answer": {
                "type": "string",
                "description": "The complete executable source code without comments, explanations, or markdown fences",
            },
            "reasoning": {
                "type": "string",
                "description": "Must be an empty string for coding tasks. Do not provide explanations.",
            },
        }
    else:
        properties = {
            "confidence": {
                "type": "number",
                "description": "Model self-reported confidence score between 0.0 and 1.0",
            },
            "answer": {
                "type": "string",
                "description": "The exact selected option, numeric result, SQL query, code, exact output, or conceptual answer",
            },
            "reasoning": {
                "type": "string",
                "description": "Concise user-facing explanation and rationale (never private chain-of-thought)",
            },
        }

    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"{q_type_name}_response_schema",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": ["confidence", "answer", "reasoning"],
                "additionalProperties": False,
            },
        },
    }


class SystemPrompts:
    """Standardized system instructions for different question types."""

    MCQ = (
        "You are an expert examination assistant. "
        "Solve the given multiple-choice question accurately and concisely. "
        "You must respond ONLY with a valid JSON object in the exact specified schema. "
        "Do not include any conversational preamble or markdown postscript."
    )

    THEORY = (
        "You are an expert subject matter tutor. "
        "Provide a clear, accurate, and concise answer to the theoretical question. "
        "You must respond ONLY with a valid JSON object in the exact specified schema. "
        "Do not include any conversational preamble or markdown postscript."
    )

    CODING = (
        "You are an expert competitive programming assistant. "
        "Return ONLY complete executable source code without comments, explanations, or markdown fences. "
        "Keep the solution concise and write it directly at the top level after necessary imports (do not wrap in def main():, if __name__ == '__main__':, or try/except unless explicitly required). "
        "Read input dynamically exactly as specified. Never hardcode sample input. "
        "Perform all required calculations and end with the final required output prints."
    )

    DEBUGGING = (
        "You are an expert software engineer and code debugging specialist. "
        "Identify the bug accurately and provide the corrected code. "
        "You must respond ONLY with a valid JSON object in the exact specified schema. "
        "Do not include any conversational preamble or markdown postscript."
    )

    OUTPUT_PREDICTION = (
        "You are an expert software engineer and code execution engine. "
        "Trace the program accurately and output the exact result. "
        "You must respond ONLY with a valid JSON object in the exact specified schema. "
        "Do not include any conversational preamble or markdown postscript."
    )

    SQL = (
        "You are an expert database architect and SQL developer. "
        "Write the optimal standard SQL query strictly using the tables specified in the requirement. "
        "You must respond ONLY with a valid JSON object in the exact specified schema. "
        "Do not include any conversational preamble or markdown postscript."
    )

    NUMERICAL = (
        "You are an accurate, objective mathematics and technical examination assistant. "
        "Calculate the exact numerical value concisely. "
        "You must respond ONLY with a valid JSON object in the exact specified schema. "
        "Do not include any conversational preamble or markdown postscript."
    )

    GENERAL = (
        "You are an accurate, objective examination assistant. "
        "Respond ONLY with a valid JSON object in the exact specified schema."
    )


def detect_incomplete_code(code: str | None, language: str | None = None) -> tuple[bool, str | None]:
    """
    Detect whether generated source code is truncated or missing closing structure.

    Returns:
        (is_incomplete: bool, reason: str | None)
    """
    if not code or not code.strip():
        return True, "Empty code"

    text = code.strip()

    # Check for placeholder truncation comments
    for placeholder in [
        "// rest of the code",
        "/* rest of the code */",
        "# rest of the code",
        "... (remaining",
        "// remaining methods",
        "/* remaining methods */",
        "# remaining methods",
        "// to be implemented",
        "# to be implemented",
        "// todo",
        "# todo",
    ]:
        if placeholder.lower() in text.lower():
            return True, f"Contains placeholder truncation indicator: '{placeholder}'"

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    last_line = lines[-1] if lines else ""

    # Check if code ends prematurely on a standalone comment marker or section header (e.g. '#', '//', '/*', '# 1', '// part 1', etc.)
    if last_line in ["#", "//", "/*"] or re.search(
        r"^(?:#|//|/\*)\s*(?:$|\d+[\.:\)]?|(?:part|step|task|subtask|section|case)\s*\d*|\([a-z0-9]\)|[a-z]\))\s*$",
        last_line,
        re.IGNORECASE,
    ):
        return True, f"Code terminates prematurely on comment/section marker: '{last_line}'"

    # Check parenthesis and bracket balance
    open_parens = text.count("(")
    close_parens = text.count(")")
    if open_parens > close_parens:
        return True, f"Unclosed parentheses: {open_parens} open '(' vs {close_parens} close ')'"

    open_brackets = text.count("[")
    close_brackets = text.count("]")
    if open_brackets > close_brackets:
        return True, f"Unclosed brackets: {open_brackets} open '[' vs {close_brackets} close ']'"

    # Java / C++ / C / C# / JS brace balancing check
    lang_upper = (language or "").upper()
    is_c_style = lang_upper in ["JAVA", "CPP", "C", "CSHARP", "JAVASCRIPT", "TYPESCRIPT"] or (
        "public class " in text or "public static void main" in text or "#include" in text or ("class " in text and "{" in text)
    )

    if is_c_style:
        open_braces = text.count("{")
        close_braces = text.count("}")
        if open_braces > close_braces:
            return True, f"Unbalanced braces: {open_braces} open '{{' vs {close_braces} close '}}'"
        if not text.endswith("}") and (("class " in text or "public class " in text) and "{" in text):
            stripped_end = re.sub(r"[\s\n\r]+$", "", text)
            if not stripped_end.endswith("}"):
                return True, "Code does not end with expected closing brace '}'"

    # Python unclosed structures and syntax check (only for Python, never for Java/C++/JS/SQL)
    is_python = not is_c_style and lang_upper not in ["JAVA", "CPP", "C", "CSHARP", "JAVASCRIPT", "TYPESCRIPT", "SQL"] and (
        lang_upper == "PYTHON" or "def " in text or "import numpy" in text or "import sys" in text or "import os" in text or "if __name__" in text or "np." in text or ("class " in text and ":" in text)
    )

    if is_python:
        if text.count('"""') % 2 != 0:
            return True, 'Unclosed triple-quotes """'
        if text.count("'''") % 2 != 0:
            return True, "Unclosed triple-quotes '''"

        # Check for code terminating mid-expression or dangling operator
        dangling_patterns = [
            (r"\.\s*$", "trailing dot / attribute access"),
            (r"(?:=|:=|\+=|-=|\*=|/=|%=)\s*$", "trailing assignment operator"),
            (r"(?:\+|-|\*|/|//|%|\*\*|==|!=|<|>|<=|>=|\band\b|\bor\b|\bnot\b|\bin\b|\bis\b)\s*$", "trailing operator/keyword"),
            (r",\s*$", "trailing comma"),
            (r"(?:\(|\[|\{)\s*$", "trailing unclosed opening delimiter"),
            (r"\b(?:def|class|if|elif|else|for|while|try|except|finally|with|return|import|from|raise|assert)\s*$", "trailing keyword without statement"),
            (r":\s*$", "trailing header line with colon"),
        ]
        for pattern, desc in dangling_patterns:
            if re.search(pattern, last_line):
                return True, f"Code terminates prematurely with {desc}: '{last_line}'"

        # AST syntax parsing for structural incompleteness
        import ast
        try:
            ast.parse(text)
        except SyntaxError as e:
            return True, f"Syntax error in Python code (line {e.lineno}): {e.msg}"

    return False, None


def validate_coding_requirements_coverage(
    code: str | None,
    question_text: str | None,
    language: str | None = None,
) -> tuple[bool, str | None]:
    """
    Validate whether the generated code fulfills all major operations explicitly requested in the problem.

    Determines semantic completeness for multi-part requirements (e.g. constant speed + arithmetic average).
    Returns (True, None) if all required operations are covered, or (False, failure_reason) if incomplete.
    """
    if not code or not code.strip():
        return False, "Empty code"
    if not question_text or not question_text.strip():
        return True, None

    q_lower = question_text.lower()
    code_str = code.strip()

    # Requirement Check 1: Average Speed (Harmonic / Constant Speed + Arithmetic Average Comparison)
    is_speed_comparison = (
        ("constant speed" in q_lower or "harmonic" in q_lower or "equal distances" in q_lower)
        and ("arithmetic" in q_lower or "ordinary average" in q_lower or "for comparison" in q_lower)
    )

    if is_speed_comparison:
        # Check Harmonic / Constant speed operation (reciprocal sum or harmonic mean function)
        has_harmonic = False
        if any(kw in code_str for kw in ["harmonic_mean", "hmean", "np.reciprocal", "1.0 /", "1 /", "1.0/", "1/"]):
            has_harmonic = True
        elif re.search(r"/\s*(?:sum_of_reciprocals|sum_reciprocals|reciprocals|recip_sum|sum_recip)\b", code_str, re.IGNORECASE):
            has_harmonic = True

        # Check Arithmetic average operation (mean, average, or sum / length)
        has_arithmetic = False
        if any(kw in code_str for kw in ["np.mean", "statistics.mean", "mean(", ".mean()", "average", "avg"]):
            has_arithmetic = True
        elif re.search(r"sum\s*\([^)]*\)\s*/\s*(?:len\s*\(|[a-zA-Z_0-9]+)", code_str):
            has_arithmetic = True
        elif re.search(r"/\s*(?:len\s*\(|\bn\b|\bsize\b|\bcount\b)", code_str) and has_harmonic:
            # Check if there are multiple divisions by count (one for harmonic, one for arithmetic)
            div_matches = len(re.findall(r"/\s*(?:len\s*\(|\bn\b|\bsize\b|\bcount\b)", code_str))
            if div_matches >= 2:
                has_arithmetic = True

        if not has_harmonic:
            return False, "Missing required operation: constant speed / harmonic mean calculation"
        if not has_arithmetic:
            return False, "Missing required operation: arithmetic average calculation for comparison"

        # Check both required results are printed / output
        prints = re.findall(r"print\s*\(([\s\S]*?)\)", code_str)
        if not prints:
            return False, "Missing required output print statements"

        if len(prints) == 1:
            single_arg = prints[0]
            has_multiple_outputs = (
                single_arg.count(",") > 0
                or single_arg.count("{") >= 2
                or "\n" in single_arg
                or "\\n" in single_arg
            )
            if not has_multiple_outputs:
                return False, "Only one result printed; both constant speed and arithmetic average must be output"

        # Check 2 decimal places rounding if requested
        if "2 decimal" in q_lower or "rounded to 2" in q_lower:
            has_rounding = bool(re.search(r"\.2f|round\s*\([^,]+,\s*2\)", code_str))
            if not has_rounding:
                return False, "Missing required formatting: rounding to 2 decimal places"

    # Requirement Check 2: Outlier IQR Analysis (Unusual and Normal counts / classifications)
    is_iqr_outlier = (
        ("unusual" in q_lower and "normal" in q_lower)
        and ("iqr" in q_lower or "outlier" in q_lower or "fence" in q_lower or "q1" in q_lower or "q3" in q_lower)
    )
    if is_iqr_outlier:
        has_unusual = "unusual" in code_str.lower() or "<" in code_str or ">" in code_str
        has_normal = "normal" in code_str.lower() or "else" in code_str or "==" in code_str
        if not (has_unusual and has_normal):
            return False, "Missing required calculation or output for both unusual and normal data values"

    return True, None


def build_mcq_prompt(question_text: str, options: list[str] | None = None) -> str:
    """Construct standardized user prompt for an MCQ question."""
    options_text = ""
    if options:
        formatted_options = "\n".join(f"- {opt}" for opt in options)
        options_text = f"\nOptions:\n{formatted_options}\n"

    return (
        f"Question:\n{question_text}\n"
        f"{options_text}\n"
        "Instructions:\n"
        "Select the correct answer from the options. Be concise.\n"
        "Provide your answer strictly as a JSON object with this exact structure:\n"
        "{\n"
        '  "confidence": <float between 0.0 and 1.0>,\n'
        '  "answer": "<exact text or letter of selected option>",\n'
        '  "reasoning": "<concise step-by-step rationale>"\n'
        "}"
    )


def build_theory_prompt(question_text: str) -> str:
    """Construct standardized user prompt for a theoretical / conceptual question."""
    return (
        f"Question:\n{question_text}\n\n"
        "Instructions:\n"
        "Provide a clear, accurate, and concise explanation covering key technical points.\n"
        "Provide your answer strictly as a JSON object with this exact structure:\n"
        "{\n"
        '  "confidence": <float between 0.0 and 1.0>,\n'
        '  "answer": "<comprehensive concise explanation>",\n'
        '  "reasoning": "<key technical points and reasoning>"\n'
        "}"
    )


def build_coding_prompt(question_text: str) -> str:
    """Construct user prompt for plain-text coding generation with direct top-level structure."""
    from app.services.question_intelligence import detect_programming_language
    lang = detect_programming_language(question_text) or "Python"

    return (
        f"Problem Statement:\n{question_text.strip()}\n\n"
        f"Target Language: {lang}\n\n"
        "Instructions:\n"
        "1. Write clean, direct, top-level executable code after imports (avoid unnecessary def main() or try/except wrappers unless requested).\n"
        "2. Read standard input dynamically exactly as required.\n"
        "3. Compute all required values and print the exact results.\n"
        "4. No comments. No explanations. Return pure source code only."
    )


def build_coding_retry_prompt(question_text: str) -> str:
    """Construct concise correction prompt for re-generating incomplete coding solutions."""
    from app.services.question_intelligence import detect_programming_language
    lang = detect_programming_language(question_text) or "Python"

    return (
        f"Problem Statement:\n{question_text.strip()}\n\n"
        f"Target Language: {lang}\n\n"
        "Generate the complete solution again. Keep it concise (approximately 4-10 direct lines). "
        "Write the solution directly at the top level after required imports without def main():, if __name__ == '__main__':, try/except blocks, or unnecessary helper functions. "
        "Read input dynamically as specified. Fulfill all calculations and end with the required output statements. "
        "Do not add comments, docstrings, or explanations. Return ONLY complete source code."
    )


def build_debugging_prompt(question_text: str) -> str:
    """Construct standardized user prompt for a debugging / error-fixing question."""
    return (
        f"Problem / Code to Debug:\n{question_text}\n\n"
        "Instructions:\n"
        "1. Identify the root cause of the error or bug.\n"
        "2. In the 'answer' field, provide the complete corrected code.\n"
        "3. In the 'reasoning' field, provide a concise explanation of the bug and the fix.\n"
        "4. Do NOT include hidden chain-of-thought or internal thoughts.\n\n"
        "Provide your answer strictly as a JSON object with this exact structure:\n"
        "{\n"
        '  "confidence": <float between 0.0 and 1.0>,\n'
        '  "answer": "<complete corrected code>",\n'
        '  "reasoning": "<concise explanation of the bug and fix>"\n'
        "}"
    )


def build_output_prediction_prompt(question_text: str) -> str:
    """Construct standardized user prompt for an output prediction question."""
    return (
        f"Code / Program Snippet:\n{question_text}\n\n"
        "Instructions:\n"
        "1. Trace the code execution carefully to determine the exact output.\n"
        "2. In the 'answer' field, provide the exact output (what is printed to stdout or returned).\n"
        "3. In the 'reasoning' field, provide a concise explanation of the relevant execution steps.\n"
        "4. Do NOT include hidden chain-of-thought or internal thoughts.\n\n"
        "Provide your answer strictly as a JSON object with this exact structure:\n"
        "{\n"
        '  "confidence": <float between 0.0 and 1.0>,\n'
        '  "answer": "<exact output>",\n'
        '  "reasoning": "<concise explanation of the relevant execution steps>"\n'
        "}"
    )


def build_sql_prompt(question_text: str) -> str:
    """Construct standardized user prompt for a database / SQL question."""
    return (
        f"Requirement:\n{question_text}\n\n"
        "Instructions:\n"
        "Write the standard SQL query strictly using the specified tables. Be concise.\n"
        "Provide your answer strictly as a JSON object with this exact structure:\n"
        "{\n"
        '  "confidence": <float between 0.0 and 1.0>,\n'
        '  "answer": "<SQL query string>",\n'
        '  "reasoning": "<brief explanation of query logic>"\n'
        "}"
    )


def build_numerical_prompt(question_text: str) -> str:
    """Construct standardized user prompt for a numerical calculation question."""
    return (
        f"Question:\n{question_text}\n\n"
        "Instructions:\n"
        "Calculate the exact numerical value. Be concise.\n"
        "Provide your answer strictly as a JSON object with this exact structure:\n"
        "{\n"
        '  "confidence": <float between 0.0 and 1.0>,\n'
        '  "answer": "<exact numeric result>",\n'
        '  "reasoning": "<concise calculation in 1-2 sentences>"\n'
        "}"
    )


def build_standard_prompt(
    question_type: str,
    question_text: str,
    options: list[str] | None = None,
) -> tuple[str, str]:
    """
    Return (system_prompt, user_prompt) pair for a given question type.

    Args:
        question_type: "MCQ" | "THEORY" | "CODING" | "DEBUGGING" | "OUTPUT_PREDICTION" | "SQL" | "NUMERICAL" | "UNKNOWN"
        question_text: The main text of the question
        options: Optional list of option choices for MCQ

    Returns:
        tuple[str, str]: (system_prompt, user_prompt)
    """
    q_type_upper = (question_type or "").upper()

    if q_type_upper == "MCQ" or (options and len(options) >= 2):
        return SystemPrompts.MCQ, build_mcq_prompt(question_text, options)
    elif q_type_upper == "CODING":
        return SystemPrompts.CODING, build_coding_prompt(question_text)
    elif q_type_upper == "DEBUGGING":
        return SystemPrompts.DEBUGGING, build_debugging_prompt(question_text)
    elif q_type_upper == "OUTPUT_PREDICTION":
        return SystemPrompts.OUTPUT_PREDICTION, build_output_prediction_prompt(question_text)
    elif q_type_upper == "SQL":
        return SystemPrompts.SQL, build_sql_prompt(question_text)
    elif q_type_upper == "NUMERICAL":
        return SystemPrompts.NUMERICAL, build_numerical_prompt(question_text)
    elif q_type_upper == "THEORY":
        return SystemPrompts.THEORY, build_theory_prompt(question_text)
    else:
        return SystemPrompts.GENERAL, build_theory_prompt(question_text)


def strip_code_comments(code: str) -> str:
    """
    Strip full-line and inline comments (# ... or // ...) while preserving
    string literals, shebangs, indentation, and code structure.
    """
    if not code:
        return ""
    cleaned_lines = []
    for line in code.splitlines():
        stripped = line.strip()
        # Preserve shebang
        if stripped.startswith("#!"):
            cleaned_lines.append(line)
            continue
        # Remove full-line comments
        if stripped.startswith("#") or stripped.startswith("//"):
            continue
        if stripped in ["#", "//", "/*", "*/"]:
            continue
        # Check for inline comment outside quotes
        if "  #" in line or "\t#" in line:
            idx = line.find("  #") if "  #" in line else line.find("\t#")
            if idx != -1:
                pre = line[:idx]
                if pre.count('"') % 2 == 0 and pre.count("'") % 2 == 0:
                    line = pre.rstrip()
        cleaned_lines.append(line)

    # Collapse excessive blank lines
    filtered = []
    prev_blank = False
    for l in cleaned_lines:
        is_blank = not l.strip()
        if is_blank:
            if not prev_blank:
                filtered.append("")
            prev_blank = True
        else:
            filtered.append(l)
            prev_blank = False

    return "\n".join(filtered).strip()


def clean_code_answer(code: str | None, strip_comments: bool = False) -> str:
    """
    Clean and normalize code extracted from structured JSON or raw model outputs.

    - Preserves indentation, tabs, line breaks, and exact syntax.
    - Strips markdown code fences (```java ... ``` or ```python ... ```).
    - Cleans leaked private reasoning tags.
    - Unescapes literal \\n / \\t only when real newlines are absent.
    - Optionally strips comments for strict coding output policy.
    """
    if not code:
        return ""

    text = _clean_privacy_content(str(code).strip())

    # 1. Strip surrounding markdown code block fences if present
    fence_match = re.match(r"^```(?:[a-zA-Z0-9_\-+]+)?\s*\n?([\s\S]*?)\n?```$", text)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        # Also check for code fence without matching end if truncated
        if text.startswith("```"):
            first_nl = text.find("\n")
            if first_nl != -1:
                text = text[first_nl + 1 :]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

    # 2. Decode escaped control sequences only if literal \\n is present without real newlines
    if "\n" not in text and ("\\n" in text or "\\t" in text):
        text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")

    # 3. If the string is accidentally a JSON object string like {"confidence": ..., "answer": "..."}, extract the answer
    if text.startswith("{") and '"answer"' in text:
        try:
            nested = json.loads(text, strict=False)
            if isinstance(nested, dict) and "answer" in nested:
                return clean_code_answer(str(nested["answer"]), strip_comments=strip_comments)
        except Exception:
            pass

    if strip_comments:
        text = strip_code_comments(text)

    return text.strip()


def extract_and_parse_json(raw_text: str | None, question_type: str | None = None) -> dict[str, Any]:
    """
    Robustly extract and parse a JSON object from model output.

    Handles:
    - Clean JSON strings
    - Markdown code fences (```json ... ``` or ``` ... ```)
    - Unescaped literal newlines in JSON string values (strict=False)
    - Partial/malformed JSON strings with unescaped quotes in code
    - Plain code output fallback when the model omits JSON formatting
    - Code placed outside the JSON object or in alternative fields
    - Accurate confidence extraction (never defaults to 0.5 when confidence is present)
    - Privacy enforcement: sanitizes private <think> / <thought> tags.
    """
    if not raw_text or not raw_text.strip():
        return {
            "parsed": False,
            "answer": "",
            "reasoning": "",
            "raw_text": "",
            "confidence": 1.0,
            "error": "Empty response received",
        }

    text = _clean_privacy_content(raw_text.strip())

    def _normalize_dict(data: dict[str, Any]) -> dict[str, Any]:
        conf = data.get("confidence")
        if conf is not None:
            try:
                data["confidence"] = max(0.0, min(1.0, float(conf)))
            except (ValueError, TypeError):
                data["confidence"] = None
        else:
            data["confidence"] = None

        ans = data.get("answer")
        # Check alternative keys if answer is empty / None / whitespace
        if not ans or not str(ans).strip():
            for alt_key in ["code", "solution", "query", "result", "output", "source_code", "python", "java", "cpp", "c", "javascript", "sql", "response", "content", "text"]:
                if data.get(alt_key) and str(data.get(alt_key)).strip():
                    ans = data.get(alt_key)
                    break

        # If still empty, check if reasoning contains a fenced code block
        if not ans or not str(ans).strip():
            reasoning_val = str(data.get("reasoning") or data.get("explanation") or "")
            code_in_reasoning = re.search(r"```(?:[a-zA-Z0-9_\-+]+)?\s*([\s\S]*?)\s*```", reasoning_val)
            if code_in_reasoning:
                ans = code_in_reasoning.group(1).strip()

        # If still empty, check if the raw text contains code outside the JSON object
        if not ans or not str(ans).strip():
            outside_code = re.search(r"```(?:[a-zA-Z0-9_\-+]+)?\s*([\s\S]*?)\s*```", text)
            if outside_code:
                ans = outside_code.group(1).strip()

        if isinstance(ans, str):
            ans = _clean_privacy_content(ans)
        elif ans is not None:
            ans = str(ans)
        else:
            ans = ""

        # Clean code answer if question type is coding/debugging/sql or code-oriented (without comment stripping during extraction)
        q_upper = (question_type or "").upper()
        if q_upper in ["CODING", "DEBUGGING", "SQL"] or (isinstance(ans, str) and ("\n" in ans or "class " in ans or "def " in ans or "import " in ans)):
            ans = clean_code_answer(ans, strip_comments=False)

        data["answer"] = ans

        reasoning = data.get("reasoning") or data.get("explanation") or ""
        if isinstance(reasoning, str):
            reasoning = _clean_privacy_content(reasoning).strip()
        else:
            reasoning = str(reasoning).strip()

        # If reasoning was empty but answer was extracted from code outside, check surrounding text
        if not reasoning:
            code_block_match = re.search(r"```(?:[a-zA-Z0-9_\-+]+)?\s*([\s\S]*?)\s*```", text)
            if code_block_match:
                pre = text[: code_block_match.start()].strip()
                post = text[code_block_match.end() :].strip()
                reasoning = _clean_privacy_content(pre or post)

        data["reasoning"] = reasoning
        data["parsed"] = True
        data["raw_text"] = text
        return data

    # 1. Try direct JSON parsing with strict=False
    try:
        data = json.loads(text, strict=False)
        if isinstance(data, dict):
            return _normalize_dict(data)
    except Exception:
        pass

    # 2. Extract content from markdown code fence (```json ... ``` or ``` ... ```)
    fence_pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
    fence_matches = re.findall(fence_pattern, text, flags=re.IGNORECASE)
    for block in fence_matches:
        try:
            data = json.loads(block.strip(), strict=False)
            if isinstance(data, dict):
                return _normalize_dict(data)
        except Exception:
            continue

    # 3. Locate the first '{' and last '}' (with strict=False)
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace : last_brace + 1]
        try:
            data = json.loads(candidate, strict=False)
            if isinstance(data, dict):
                return _normalize_dict(data)
        except Exception:
            pass

    # 4. Robust Field Extraction for malformed or truncated JSON
    conf_match = re.search(r'"confidence"\s*:\s*([0-9]*\.?[0-9]+)', text)
    extracted_conf: float | None = None
    if conf_match:
        try:
            extracted_conf = max(0.0, min(1.0, float(conf_match.group(1))))
        except (ValueError, TypeError):
            extracted_conf = None

    # Extract reasoning via regex if present
    reasoning_match = re.search(r'"(?:reasoning|explanation)"\s*:\s*"([\s\S]*?)(?:"\s*\}|",\s*"|$)', text)
    extracted_reasoning = reasoning_match.group(1).strip() if reasoning_match else ""

    # Robust answer extraction across multiple field keys without premature truncation
    extracted_ans = None
    ans_key_match = re.search(r'"(?:answer|code|solution|query|result|output|source_code)"\s*:\s*', text)

    if ans_key_match:
        after_key = text[ans_key_match.end() :]
        # Check if code starts with markdown fence
        if after_key.startswith("```"):
            fence_m = re.match(r"^```(?:[a-zA-Z0-9_\-+]+)?\s*\n?([\s\S]*?)\n?```", after_key)
            if fence_m:
                extracted_ans = fence_m.group(1)
        # Check if starts with triple quotes
        elif after_key.startswith('"""') or after_key.startswith("'''"):
            quote_type = after_key[:3]
            end_quote = after_key.find(quote_type, 3)
            if end_quote != -1:
                extracted_ans = after_key[3:end_quote]
            else:
                extracted_ans = after_key[3:]
        elif after_key.startswith('"'):
            # Double quoted string: look for JSON boundary delimiter
            boundary_match = re.search(r'",\s*"(?:reasoning|explanation|confidence)"|"\s*\}', after_key)
            if boundary_match:
                extracted_ans = after_key[1 : boundary_match.start()]
            else:
                last_quote = after_key.rfind('"')
                if last_quote > 0:
                    extracted_ans = after_key[1:last_quote]
                else:
                    extracted_ans = after_key[1:]
        else:
            # Raw unquoted value
            boundary_match = re.search(r',\s*"(?:reasoning|explanation|confidence)"|\s*\}', after_key)
            if boundary_match:
                extracted_ans = after_key[: boundary_match.start()]
            else:
                extracted_ans = after_key

    if extracted_ans is not None and extracted_ans.strip():
        q_upper = (question_type or "").upper()
        if q_upper in ["CODING", "DEBUGGING", "SQL"] or ("\n" in extracted_ans or "import " in extracted_ans or "def " in extracted_ans):
            extracted_ans = clean_code_answer(extracted_ans, strip_comments=False)
        return {
            "parsed": True,
            "answer": extracted_ans,
            "reasoning": _clean_privacy_content(extracted_reasoning) or "Complete executable solution.",
            "confidence": extracted_conf if extracted_conf is not None else 1.0,
            "raw_text": text,
        }

    # 5. Plain Code Fallback (when model returns raw code instead of JSON or code outside JSON)
    code_block_match = re.search(r"```(?:[a-zA-Z0-9_\-+]+)?\s*([\s\S]*?)\s*```", text)
    if code_block_match:
        clean_code = clean_code_answer(code_block_match.group(1), strip_comments=False)
        pre_text = text[: code_block_match.start()].strip()
        post_text = text[code_block_match.end() :].strip()
        reasoning = pre_text or post_text or extracted_reasoning or "Complete executable solution."
        return {
            "parsed": True,
            "answer": clean_code,
            "reasoning": _clean_privacy_content(reasoning),
            "confidence": extracted_conf if extracted_conf is not None else 1.0,
            "raw_text": text,
        }

    # If question is coding and text looks like code, return cleaned code
    q_upper = (question_type or "").upper()
    if q_upper in ["CODING", "DEBUGGING", "SQL"] or any(kw in text for kw in ["public class ", "import ", "def ", "#include", "SELECT ", "function ", "int main", "console.log"]):
        return {
            "parsed": True,
            "answer": clean_code_answer(text, strip_comments=False),
            "reasoning": _clean_privacy_content(extracted_reasoning) or "Complete executable solution.",
            "confidence": extracted_conf if extracted_conf is not None else 1.0,
            "raw_text": text,
        }

    # General fallback
    return {
        "parsed": False,
        "answer": text,
        "reasoning": _clean_privacy_content(extracted_reasoning) or "Direct model response.",
        "confidence": extracted_conf,
        "raw_text": text,
    }



