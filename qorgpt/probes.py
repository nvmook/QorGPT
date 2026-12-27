"""Fixed diagnostic inputs, separate from the training corpus and generation."""
import ast
import re

FRUIT_REQUESTS = (
    "Перечисли три фрукта через запятую",
    "Хочу получить три фрукта. Раздели их запятыми.",
    "Через запятую напиши три фрукта.",
)
CALCULATORS = (
    "привет, как дела? напиши калькулятор на python",
    "Хочу вводить два числа и знак операции. Покажи на Python, как их складывать, вычитать, умножать и делить.",
)
# No expected completion is supplied to the model. Change one input at a time.
OUTPUT_CASES = (
    ('Что появится на экране? Напиши только вывод.\n```python\nprint("Ветер")\n```', "Ветер"),
    ('Что появится на экране? Напиши только вывод.\n```python\nprint("Маяк")\n```', "Маяк"),
    ("Какой вывод у этого кода? Без пояснений.\n```python\nfor n in range(2, 5):\n    print(n)\n```", "2\n3\n4"),
)
RECALL = "Повтори только первое слово."


def prompt_key(text):
    return " ".join(text.casefold().split()).rstrip("?!.,…")


PROBE_KEYS = {prompt_key(q) for q in (*FRUIT_REQUESTS, *CALCULATORS, RECALL, *(q for q, _ in OUTPUT_CASES))}


def reserved_question(text):
    key = prompt_key(text)
    if len(key) > 500:
        return False
    # Hold out the entire fruit-list family, not only its exact wording.
    return key in PROBE_KEYS or ("фрукт" in key and ("запят" in key or "," in key))


def calculator_structure(answer):
    """Static evidence only. Never run model code or claim this proves correctness."""
    blocks = re.findall(r"^```(?:python3?|py)?[ \t]*\n(.*?)^```", answer, re.M | re.S | re.I)
    if "```" in answer and not blocks:
        return False
    try:
        tree = ast.parse("\n".join(blocks) if blocks else answer)
    except (SyntaxError, ValueError, RecursionError):
        return False
    ops = {type(node.op) for node in ast.walk(tree) if isinstance(node, ast.BinOp)}
    return {ast.Add, ast.Sub, ast.Mult, ast.Div} <= ops
