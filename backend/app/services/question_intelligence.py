"""
ExamPilot — Question Intelligence Engine

Provides deterministic rule-based classification of questions (type, topic,
difficulty, expected answer type) with optional LLM fallback for ambiguous cases.
Supports MCQ, CODING, DEBUGGING, OUTPUT_PREDICTION, SQL, NUMERICAL, and THEORY.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from app.services.llm_service import LMStudioProvider, get_llm_provider
from app.services.prompt_templates import extract_and_parse_json

logger = logging.getLogger(__name__)

SUPPORTED_QUESTION_TYPES = [
    "MCQ",
    "CODING",
    "DEBUGGING",
    "OUTPUT_PREDICTION",
    "SQL",
    "NUMERICAL",
    "THEORY",
]


class QuestionClassificationResult(BaseModel):
    """Structured result returned by QuestionClassifier."""

    type: str = Field(..., description="MCQ | CODING | DEBUGGING | OUTPUT_PREDICTION | SQL | NUMERICAL | THEORY | UNKNOWN")
    topic: str = Field(default="General", description="Identified question topic")
    difficulty: str = Field(default="medium", description="easy | medium | hard")
    expected_answer_type: str = Field(
        default="explanation",
        description="single_choice | multiple_choice | explanation | code_snippet | exact_output | sql_query | numeric_value",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Classification confidence")
    classified_by: str = Field(
        default="deterministic_rules",
        description="deterministic_rules | llm_fallback",
    )


def detect_programming_language(question_text: str) -> str | None:
    """
    Infer the target programming language from the question text if explicitly mentioned.
    Returns canonical language name (e.g. 'Python', 'Java', 'C++', 'C', 'JavaScript', 'SQL') or None.
    """
    if not question_text:
        return None
    t = question_text.lower()

    # Java
    if re.search(r"\b(?:java|public\s+static\s+void\s+main|system\.out\.print(?:ln)?|arraylist|hashmap|bufferedreader|scanner\s+in)\b", t):
        return "Java"
    # Python & Py-ecosystem
    if re.search(r"\b(?:python|numpy|pandas|scipy|matplotlib|torch|tensorflow|def\s+[a-z_]\w*|print\(|input\(\))\b", t):
        return "Python"
    # C++
    if re.search(r"\b(?:c\+\+|cpp|std::cout|std::vector|std::cin|#include\s*<iostream>|#include\s*<vector>)\b", t):
        return "C++"
    # C
    if re.search(r"\b(?:c\s+program|#include\s*<stdio\.h>|printf\(|scanf\()\b", t):
        return "C"
    # JavaScript / TypeScript
    if re.search(r"\b(?:javascript|typescript|js|ts|console\.log|document\.getelementbyid|const\s+\w+\s*=\s*\([^)]*\)\s*=>)\b", t):
        return "JavaScript"
    # SQL
    if re.search(r"\b(?:sql|select\s+.*\s+from|insert\s+into|create\s+table|group\s+by)\b", t):
        return "SQL"
    # Go
    if re.search(r"\b(?:golang|go\s+language|func\s+main\(\)|fmt\.println)\b", t):
        return "Go"
    # Rust
    if re.search(r"\b(?:rust|fn\s+main\(\)|println!)\b", t):
        return "Rust"

    return None


class QuestionClassifier:
    """Classifies examination questions into types, topics, and difficulty levels."""

    def __init__(self, provider: LMStudioProvider | None = None) -> None:
        self.provider = provider or get_llm_provider()

    def classify_deterministic(
        self,
        question_text: str,
        options: list[str] | None = None,
    ) -> QuestionClassificationResult | None:
        """
        Attempt fast, zero-inference classification using regex and keyword heuristics.

        Deterministic Precedence:
        1. GENUINE MCQ (explicit options list >= 2, or inline A/B/C/D choices with MCQ trigger phrasing or 3+ non-subtask choices)
        2. DEBUGGING ("find the error", "fix the bug", etc.)
        3. OUTPUT_PREDICTION ("what is the output of...", "predict the output", etc. without MCQ choices)
        4. SQL (database queries, schema definitions)
        5. CODING (program/code writing, competitive programming I/O, algorithm/math simulation)
        6. NUMERICAL (pure math evaluations)
        7. THEORY (explanations, concepts)
        """
        text = (question_text or "").strip()
        if not text and not options:
            return None

        text_lower = text.lower()
        clean_opts = [str(o).strip() for o in (options or []) if o and str(o).strip()]

        # =========================================================================
        # 1. GENUINE MCQ DETECTION
        # =========================================================================
        # (a) Explicit options list provided via API
        if len(clean_opts) >= 2:
            # Check if this is an explicit coding prompt mistakenly passed with non-options
            has_explicit_code_generation = bool(re.search(
                r"\b(?:write\s+(?:a|an)?\s*(?:python|java|c\+\+|cpp|c|javascript|js|typescript|sql|r|go|rust)?\s*(?:code|program|script|function|solution)|provide\s+(?:complete\s+)?(?:executable\s+)?(?:python|java|c\+\+|cpp|c|javascript|js|typescript|sql|go|rust)?\s*(?:code|solution|program|script))\b",
                text_lower,
            ))
            if not has_explicit_code_generation:
                topic = self._detect_topic(text)
                diff = self._detect_difficulty(text)
                return QuestionClassificationResult(
                    type="MCQ",
                    topic=topic,
                    difficulty=diff,
                    expected_answer_type="single_choice",
                    confidence=0.98,
                    classified_by="deterministic_rules",
                )

        # (b) Inline MCQ detection (e.g. A) ... B) ... C) ... D) or (A) ... (B) ...)
        has_mcq_wording = bool(re.search(
            r"\b(?:which\s+of\s+the\s+following|choose\s+the\s+correct\s+(?:option|answer|choice)|select\s+(?:the\s+correct|one\s+of\s+the\s+following|an\s+option)|pick\s+the\s+correct)\b",
            text_lower,
        ))

        opt_a_match = re.search(r"(?:^|\n|\s+)(?:\([Aa]\)|\[[Aa]\]|[Aa][\)\.])\s+([^\n]+)", text)
        opt_b_match = re.search(r"(?:^|\n|\s+)(?:\([Bb]\)|\[[Bb]\]|[Bb][\)\.])\s+([^\n]+)", text)
        opt_c_match = re.search(r"(?:^|\n|\s+)(?:\([Cc]\)|\[[Cc]\]|[Cc][\)\.])\s+([^\n]+)", text)
        opt_d_match = re.search(r"(?:^|\n|\s+)(?:\([Dd]\)|\[[Dd]\]|[Dd][\)\.])\s+([^\n]+)", text)

        opt_a = bool(opt_a_match)
        opt_b = bool(opt_b_match)
        opt_c = bool(opt_c_match)
        opt_d = bool(opt_d_match)

        # Check if the matched lines look like subproblem/subtask action instructions instead of choices
        subtask_verbs = r"^(?:calculate|count|find|compute|determine|write|implement|show|explain|state|derive|prove|describe|round|print|give|evaluate|construct|draw|simulate|plot|use|check|estimate|solve|display|read)\b"
        is_subtask_a = bool(opt_a_match and re.match(subtask_verbs, opt_a_match.group(1).strip().lower()))
        is_subtask_b = bool(opt_b_match and re.match(subtask_verbs, opt_b_match.group(1).strip().lower()))
        is_subtask = is_subtask_a or is_subtask_b

        if not is_subtask:
            if has_mcq_wording and opt_a and opt_b:
                topic = self._detect_topic(text)
                return QuestionClassificationResult(
                    type="MCQ",
                    topic=topic,
                    difficulty=self._detect_difficulty(text),
                    expected_answer_type="single_choice",
                    confidence=0.95,
                    classified_by="deterministic_rules",
                )
            # If 3 or 4 options are present (e.g. A, B, C, D)
            if (opt_a and opt_b and opt_c) or (opt_a and opt_b and opt_d):
                topic = self._detect_topic(text)
                return QuestionClassificationResult(
                    type="MCQ",
                    topic=topic,
                    difficulty=self._detect_difficulty(text),
                    expected_answer_type="single_choice",
                    confidence=0.92,
                    classified_by="deterministic_rules",
                )

        # =========================================================================
        # 2. DEBUGGING ("Find the error", "Fix the bug", etc.)
        # =========================================================================
        debugging_patterns = [
            r"\bfind\s+(?:the\s+)?(?:error|bug|issue|flaw|mistake)\b",
            r"\bfix\s+(?:the\s+)?(?:error|bug|issue|code)\b",
            r"\bdebug\s+(?:this|the|following)?\b",
            r"\bwhat\s+is\s+(?:wrong|the\s+bug|the\s+error)\s+in\b",
            r"\bwhy\s+does\s+this\s+(?:code|program|function|method|loop|query)\s+(?:fail|crash|throw|error)\b",
            r"\bidentify\s+the\s+(?:error|bug|flaw|issue)\b",
            r"\bcorrect\s+the\s+(?:following\s+)?code\b",
            r"\bspot\s+the\s+(?:bug|error)\b",
        ]
        for pattern in debugging_patterns:
            if re.search(pattern, text_lower):
                topic = self._detect_topic(text)
                return QuestionClassificationResult(
                    type="DEBUGGING",
                    topic=topic if topic != "General" else "Debugging & Code Quality",
                    difficulty=self._detect_difficulty(text),
                    expected_answer_type="code_snippet",
                    confidence=0.94,
                    classified_by="deterministic_rules",
                )

        # =========================================================================
        # 3. OUTPUT PREDICTION DETECTION ("What is the output of...", without MCQ options)
        # =========================================================================
        output_patterns = [
            r"\bwhat\s+(?:is|will\s+be)\s+the\s+output\b",
            r"\bpredict\s+the\s+output\b",
            r"\boutput\s+of\s+the\s+following\b",
            r"\bwhat\s+does\s+this\s+(?:print|return|output)\b",
            r"\bwhat\s+is\s+printed\b",
            r"\bgive\s+the\s+output\b",
            r"\btrace\s+the\s+output\b",
            r"\bconsole\s+output\b",
        ]
        for pattern in output_patterns:
            if re.search(pattern, text_lower):
                topic = self._detect_topic(text)
                return QuestionClassificationResult(
                    type="OUTPUT_PREDICTION",
                    topic=topic if topic != "General" else "Program Execution & Tracing",
                    difficulty=self._detect_difficulty(text),
                    expected_answer_type="exact_output",
                    confidence=0.94,
                    classified_by="deterministic_rules",
                )

        # =========================================================================
        # 4. SQL DETECTION
        # =========================================================================
        sql_keywords = [
            r"\bselect\b[\s\S]*?\bfrom\b",
            r"\bcreate\s+table\b",
            r"\binsert\s+into\b",
            r"\balter\s+table\b",
            r"\bgroup\s+by\b",
            r"\border\s+by\b",
            r"\binner\s+join\b",
            r"\bleft\s+join\b",
            r"\bright\s+join\b",
            r"\bcross\s+join\b",
            r"\bwhere\b[\s\S]*?\blike\b",
            r"\bwrite\s+(?:a|an)?\s*sql\b",
            r"\bsql\s+query\b",
            r"\brelational\s+schema\b",
            r"\bforeign\s+key\b",
        ]
        for pattern in sql_keywords:
            if re.search(pattern, text_lower):
                return QuestionClassificationResult(
                    type="SQL",
                    topic="Database & SQL",
                    difficulty=self._detect_difficulty(text),
                    expected_answer_type="sql_query",
                    confidence=0.95,
                    classified_by="deterministic_rules",
                )

        # =========================================================================
        # 5. CODING & SCIENTIFIC PROGRAMMING
        # =========================================================================
        coding_patterns = [
            # Markdown code blocks
            r"```(?:java|python|py|cpp|c\+\+|c|javascript|js|typescript|ts|go|rust|r|sql)?\s*",
            # Direct program / code writing instructions
            r"\bwrite\s+(?:a|an)?\s*(?:python|numpy|pandas|scipy|java|c\+\+|cpp|c|javascript|js|typescript|sql|r|go|rust)?\s*(?:code|program|function|method|script|class|algorithm|simulation|solution)\b",
            r"\bprovide\s+(?:complete\s+)?(?:executable\s+)?(?:python|java|c\+\+|cpp|c|javascript|js|typescript|sql|go|rust)?\s*(?:code|solution|program|script)\b",
            r"\bimplement\s+(?:a|an)?\s*(?:function|method|class|algorithm|solution|simulation|program|code|sde)\b",
            r"\bcomplete\s+the\s+(?:following\s+)?code\b",
            r"\bcreate\s+(?:a|an)?\s*(?:program|script|function|class|method)\b",
            r"\bwrite\s+(?:the\s+)?(?:code|program|function|method)\s+to\b",
            r"\bsolve\s+this\s+sde\b",
            r"\bsimulate\s+(?:a|an)?\s*(?:sde|stochastic|process|random\s+walk|brownian|geometric\s+brownian|monte\s+carlo)\b",
            r"\bstochastic\s+differential\s+equation\b",
            r"\beuler-maruyama\b",
            r"\bwiener\s+process\b",
            r"\busing\s+numpy\b",
            r"\buse\s+numpy\b",
            r"\busing\s+pandas\b",
            r"\buse\s+pandas\b",
            r"\busing\s+scipy\b",
            r"\buse\s+scipy\b",
            r"\busing\s+import\s+numpy\b",
            # Python library imports and keywords
            r"\bimport\s+numpy(?:\s+as\s+np)?\b",
            r"\bimport\s+pandas(?:\s+as\s+pd)?\b",
            r"\bfrom\s+scipy\b",
            r"\bimport\s+scipy\b",
            r"\bimport\s+matplotlib\b",
            r"\bimport\s+torch\b",
            r"\bimport\s+tensorflow\b",
            r"\bnp\.(?:array|zeros|ones|mean|std|linspace|arange|random|dot|exp|sqrt|percentile)\b",
            r"\bpd\.(?:dataframe|series|read_csv)\b",
            r"\bscipy\.(?:integrate|stats|optimize|linalg)\b",
            # Language syntax constructs
            r"\bpublic\s+class\b",
            r"\bpublic\s+static\s+void\s+main\b",
            r"\bsystem\.out\.println\b",
            r"\bsystem\.out\.print\b",
            r"\b#include\s*<[a-z0-9_.]+>",
            r"\bstd::cout\b",
            r"\bstd::vector\b",
            r"\bstd::cin\b",
            r"\bconsole\.log\(",
            r"\bdef\s+[a-zA-Z_]\w*\s*\(",
            r"\bfunction\s+[a-zA-Z_]\w*\s*\(",
            r"\bclass\s+[a-zA-Z_]\w*\s*[:\{]",
            r"\btime\s+complexity\b",
            r"\bspace\s+complexity\b",
            r"\bleetcode\b",
            # Competitive programming I/O & Problem specifications
            r"\binput\s*:\s*",
            r"\boutput\s*:\s*",
            r"\binput\s+(?:one|single|\d+)\s+line\b",
            r"\binput\s+format\b",
            r"\boutput\s+format\b",
            r"\binput\s+(?:contains|consists|is\s+given|is\s+provided)\b",
            r"\boutput\s+(?:should|must|is|the)\b",
            r"\bread\s+(?:the\s+)?(?:input|stdin|standard\s+input|data)\b",
            r"\b(?:from|via)\s+(?:stdin|standard\s+input)\b",
            r"\b(?:to|on)\s+(?:stdout|standard\s+output)\b",
            r"\bprint\s+(?:the\s+)?(?:result|output|answer|value|values|average|speed|sum|array|number)\b",
            r"\b(?:standard\s+input|standard\s+output|stdin|stdout)\b",
            r"\bsample\s+input\b",
            r"\bsample\s+output\b",
            r"\btest\s+cases?\b",
            r"\bconstraints?\s*:\s*",
            r"\b(?:one|single|\d+)\s+line\s+of\s+(?:space-separated\s+)?(?:numbers|integers|floats|speeds|values|elements|daily\s+sales)\b",
            r"\bspace-separated\s+(?:numbers|integers|floats|speeds|values|elements)\b",
            r"\bseparated\s+by\s+spaces\b",
            r"\bdaily\s+sales\b",
            r"\bgiven\s+speeds?\b",
            r"\bspeeds?\s+over\s+equal(?:\s+distance|-distance)?\s+stretches\b",
            r"\bspeeds?\s+over\s+equal\s+distances\b",
            r"\bconstant\s+speed\s+(?:giving|having|producing|with|that\s+gives)\b",
            r"\bsingle\s+constant\s+speed\b",
            r"\btotal\s+trip\s+time\b",
            r"\barithmetic\s+average\s+of\s+the\s+speeds\b",
            r"\bfor\s+comparison\s+(?:find|calculate|compute|give|round)\b",
            r"\bgiven\s+(?:an?\s+)?(?:array|list|string|sequence|integers?|numbers?|elements?|speeds?|values?)\b",
            r"\bround\s+(?:the\s+result\s+|the\s+average\s+|it\s+)?to\s+\d+\s+decimals?\b",
            r"\bformatted\s+to\s+\d+\s+decimal\s+places\b",
        ]
        has_coding_intent = any(re.search(pattern, text_lower) for pattern in coding_patterns)
        if has_coding_intent:
            topic = self._detect_topic(text)
            return QuestionClassificationResult(
                type="CODING",
                topic=topic if topic != "General" else "Programming & Algorithms",
                difficulty=self._detect_difficulty(text),
                expected_answer_type="code_snippet",
                confidence=0.96,
                classified_by="deterministic_rules",
            )

        # =========================================================================
        # 6. PURE NUMERICAL CALCULATION DETECTION (No I/O requirements)
        # =========================================================================
        numerical_patterns = [
            r"\bcalculate\b",
            r"\bcompute\b",
            r"\bfind\s+the\s+value\s+of\b",
            r"\bevaluate\b",
            r"\bwhat\s+is\s+\d+[\+\-\*\/]\d+",
            r"\b\d+\s*[\+\-\*\/×÷]\s*\d+",
        ]
        for pattern in numerical_patterns:
            if re.search(pattern, text_lower):
                return QuestionClassificationResult(
                    type="NUMERICAL",
                    topic=self._detect_topic(text),
                    difficulty=self._detect_difficulty(text),
                    expected_answer_type="numeric_value",
                    confidence=0.88,
                    classified_by="deterministic_rules",
                )

        # =========================================================================
        # 7. THEORY / CONCEPTUAL DETECTION
        # =========================================================================
        theory_patterns = [
            r"\bexplain\b",
            r"\bdescribe\b",
            r"\bdefine\b",
            r"\bwhat\s+is\b",
            r"\bwhat\s+are\b",
            r"\bwhy\s+does\b",
            r"\bhow\s+does\b",
            r"\bdifferentiate\s+between\b",
            r"\bdistinguish\s+between\b",
            r"\bcompare\s+and\s+contrast\b",
            r"\badvantages\s+of\b",
            r"\bdisadvantages\s+of\b",
        ]
        for pattern in theory_patterns:
            if re.search(pattern, text_lower):
                return QuestionClassificationResult(
                    type="THEORY",
                    topic=self._detect_topic(text),
                    difficulty=self._detect_difficulty(text),
                    expected_answer_type="explanation",
                    confidence=0.85,
                    classified_by="deterministic_rules",
                )

        # If text is substantial (> 15 chars), treat as THEORY by default
        if len(text) > 15:
            return QuestionClassificationResult(
                type="THEORY",
                topic=self._detect_topic(text),
                difficulty=self._detect_difficulty(text),
                expected_answer_type="explanation",
                confidence=0.70,
                classified_by="deterministic_rules",
            )

        return None

    def _detect_topic(self, text: str) -> str:
        """Infer question subject topic from text keywords."""
        t = text.lower()
        if any(
            k in t
            for k in [
                "numpy",
                "scipy",
                "pandas",
                "sde",
                "stochastic",
                "euler-maruyama",
                "brownian",
                "wiener",
                "scientific computing",
                "simulation",
            ]
        ):
            return "Scientific Computing & Statistics"
        if any(
            k in t
            for k in [
                "polymorphism",
                "inheritance",
                "encapsulation",
                "abstraction",
                "oop",
                "class",
                "interface",
                "overloading",
                "overriding",
                "constructor",
                "destructor",
            ]
        ):
            return "Object-Oriented Programming"
        if any(k in t for k in ["primitive", "data type", "variable", "byte", "short", "int", "long", "float", "boolean"]):
            return "Data Types & Variables"
        if any(k in t for k in ["arraylist", "hashmap", "hashset", "linkedlist", "treeset", "collection", "queue", "stack", "binary tree", "graph", "heap"]):
            return "Collections & Data Structures"
        if any(k in t for k in ["thread", "async", "await", "concurrency", "synchronous", "deadlock", "mutex"]):
            return "Concurrency & Threading"
        if any(k in t for k in ["acid", "transaction", "foreign key", "primary key", "normalization", "database", "sql"]):
            return "Database Management"
        if any(k in t for k in ["operator", "precedence", "bitwise", "logical"]):
            return "Operators & Expressions"
        if any(k in t for k in ["exception", "try", "catch", "finally", "throw"]):
            return "Exception Handling"
        if any(k in t for k in ["http", "rest", "api", "html", "css", "react", "frontend", "server"]):
            return "Web Technologies"
        return "General Computer Science"

    def _detect_difficulty(self, text: str) -> str:
        """Infer difficulty rating from question keywords and complexity."""
        t = text.lower()
        if any(k in t for k in ["advanced", "deep", "internal memory", "deadlock prevention", "optimize", "race condition", "np-hard", "sde", "stochastic differential equation", "euler-maruyama"]):
            return "hard"
        if any(k in t for k in ["difference between", "how does", "compare", "scenario", "output of", "implement", "debug", "find the error", "simulate"]):
            return "medium"
        return "easy"

    async def classify(
        self,
        question_text: str,
        options: list[str] | None = None,
        use_llm_fallback: bool = True,
    ) -> QuestionClassificationResult:
        """
        Classify a question using deterministic rules first, and LLM only if ambiguous.

        Args:
            question_text: The question string
            options: Optional list of options if available
            use_llm_fallback: Whether to query LM Studio if rules yield UNKNOWN

        Returns:
            QuestionClassificationResult
        """
        rule_result = self.classify_deterministic(question_text, options)
        if rule_result is not None:
            return rule_result

        if not use_llm_fallback:
            return QuestionClassificationResult(
                type="UNKNOWN",
                topic="General",
                difficulty="medium",
                expected_answer_type="explanation",
                confidence=0.0,
                classified_by="deterministic_rules",
            )

        # Fallback to local LLM classification
        system_prompt = (
            "You are an expert exam analyzer. Classify the following question into JSON format. "
            "Output MUST be valid JSON with keys: type (MCQ, CODING, DEBUGGING, OUTPUT_PREDICTION, SQL, NUMERICAL, THEORY), "
            "topic (string), difficulty (easy, medium, hard), "
            "expected_answer_type (single_choice, explanation, code_snippet, exact_output, sql_query, numeric_value)."
        )
        user_prompt = f"Question: {question_text}\nOptions: {options or []}"

        try:
            res = await self.provider.send_prompt(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.1,
                max_tokens=150,
            )
            if res.get("success") and res.get("response"):
                parsed = extract_and_parse_json(res["response"])
                if parsed.get("parsed"):
                    q_type = str(parsed.get("type", "THEORY")).upper()
                    if q_type not in SUPPORTED_QUESTION_TYPES:
                        q_type = "THEORY"
                    return QuestionClassificationResult(
                        type=q_type,
                        topic=str(parsed.get("topic", "General")),
                        difficulty=str(parsed.get("difficulty", "medium")).lower(),
                        expected_answer_type=str(parsed.get("expected_answer_type", "explanation")),
                        confidence=0.85,
                        classified_by="llm_fallback",
                    )
        except Exception as exc:
            logger.warning("LLM fallback question classification failed: %s", exc)

        return QuestionClassificationResult(
            type="THEORY",
            topic="General",
            difficulty="medium",
            expected_answer_type="explanation",
            confidence=0.5,
            classified_by="deterministic_rules",
        )


_classifier_instance: QuestionClassifier | None = None


def get_question_classifier() -> QuestionClassifier:
    """Singleton getter for QuestionClassifier."""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = QuestionClassifier()
    return _classifier_instance

