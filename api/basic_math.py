"""Answer simple arithmetic questions directly and consistently."""
from decimal import Decimal, DivisionByZero, InvalidOperation, localcontext
import re

_NUMBER = r'[+-]?\d{1,12}(?:\.\d{1,8})?'
_OPERATORS = {'+': '+', 'plus': '+', '-': '-', 'minus': '-', 'times': '*',
              'multiplied by': '*', '*': '*', 'x': '*', '/': '/', 'divided by': '/'}


def answer_arithmetic(question):
    text = re.sub(r'^(?:what is|what are|calculate|compute|solve)\s+', '', question.strip(), flags=re.I)
    text = text.rstrip(' ?=.').strip().casefold()
    percent = re.fullmatch(rf'({_NUMBER})\s*(?:%|percent)\s+of\s+({_NUMBER})', text)
    expression = re.fullmatch(rf'({_NUMBER})\s*(plus|minus|times|multiplied by|divided by|[+*/x-])\s*({_NUMBER})', text)
    if not percent and not expression:
        return None
    try:
        with localcontext() as context:
            context.prec = 28
            if percent:
                result = Decimal(percent[1]) * Decimal(percent[2]) / 100
            else:
                a, operator, b = Decimal(expression[1]), _OPERATORS[expression[2]], Decimal(expression[3])
                if operator == '+':
                    result = a + b
                elif operator == '-':
                    result = a - b
                elif operator == '*':
                    result = a * b
                else:
                    result = a / b
            return format(result.normalize(), 'f')
    except (DivisionByZero, InvalidOperation):
        return 'Division by zero is undefined.'
