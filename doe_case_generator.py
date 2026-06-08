#!/usr/bin/env python3
"""Generate constrained DOE cases with Latin Hypercube Monte Carlo sampling."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


NUMBER_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
RANGE_PATTERN = re.compile(
    rf"^\s*[\[(]?\s*({NUMBER_PATTERN})\s*(?:,|:|;|\.\.|to|-)\s*"
    rf"({NUMBER_PATTERN})\s*[\]) ]?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Parameter:
    name: str
    unit: str
    lower: float
    upper: float
    alias: str


class ConditionError(ValueError):
    """Raised when a condition expression cannot be evaluated safely."""


def normalize_key(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", value.strip().lower())


def first_present(row: dict[str, str], names: Iterable[str]) -> str | None:
    normalized = {normalize_key(key): value for key, value in row.items() if key}
    for name in names:
        value = normalized.get(normalize_key(name))
        if value is not None and value.strip() != "":
            return value.strip()
    return None


def parse_number(value: str, label: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric value for {label}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Value for {label} must be finite: {value!r}")
    return parsed


def parse_range(value: str) -> tuple[float, float]:
    match = RANGE_PATTERN.match(value)
    if not match:
        raise ValueError(
            f"Invalid range {value!r}. Use formats like '10:20', '10,20', "
            "'10 to 20', or separate min/max columns."
        )
    lower = parse_number(match.group(1), "range lower bound")
    upper = parse_number(match.group(2), "range upper bound")
    if lower >= upper:
        raise ValueError(f"Range lower bound must be less than upper bound: {value!r}")
    return lower, upper


def make_alias(name: str) -> str:
    alias = re.sub(r"\W+", "_", name.strip()).strip("_")
    if not alias:
        alias = "parameter"
    if alias[0].isdigit():
        alias = f"p_{alias}"
    return alias


def read_parameters(path: Path) -> list[Parameter]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Parameter CSV is empty: {path}")

        parameters: list[Parameter] = []
        seen_names: set[str] = set()
        seen_aliases: set[str] = set()

        for line_number, raw_row in enumerate(reader, start=2):
            row = {str(key): str(value or "") for key, value in raw_row.items() if key}
            name = first_present(
                row,
                ("name", "parameter", "parameter_name", "parameter name"),
            )
            unit = first_present(
                row,
                ("unit", "units", "parameter_unit", "parameter unit"),
            )

            if not name:
                raise ValueError(f"Missing parameter name at {path}:{line_number}")
            if name in seen_names:
                raise ValueError(f"Duplicate parameter name {name!r} at {path}:{line_number}")
            seen_names.add(name)

            lower_text = first_present(row, ("min", "minimum", "lower", "low", "range_min"))
            upper_text = first_present(row, ("max", "maximum", "upper", "high", "range_max"))
            range_text = first_present(row, ("range", "parameter_range", "parameter range"))

            if lower_text is not None and upper_text is not None:
                lower = parse_number(lower_text, f"{name} lower bound")
                upper = parse_number(upper_text, f"{name} upper bound")
                if lower >= upper:
                    raise ValueError(
                        f"Lower bound must be less than upper bound for {name!r} "
                        f"at {path}:{line_number}"
                    )
            elif range_text is not None:
                lower, upper = parse_range(range_text)
            else:
                raise ValueError(
                    f"Missing range or min/max bounds for {name!r} at {path}:{line_number}"
                )

            alias = make_alias(name)
            if alias in seen_aliases:
                raise ValueError(
                    f"Parameter alias {alias!r} is ambiguous at {path}:{line_number}. "
                    "Use unique Python-identifier parameter names for constrained runs."
                )
            seen_aliases.add(alias)
            parameters.append(Parameter(name=name, unit=unit or "", lower=lower, upper=upper, alias=alias))

    if not parameters:
        raise ValueError(f"No parameters found in {path}")
    return parameters


def read_conditions(path: Path | None) -> list[str]:
    if path is None:
        return []

    conditions: list[str] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        for row_index, row in enumerate(reader):
            if not row:
                continue
            expression = row[0].strip()
            if not expression or expression.startswith("#"):
                continue
            if row_index == 0 and normalize_key(expression) in {"condition", "conditions", "expression"}:
                continue
            conditions.append(expression)
    return conditions


class SafeConditionEvaluator(ast.NodeVisitor):
    allowed_functions = {"abs": abs, "min": min, "max": max, "round": round}

    def __init__(self, expression: str, context: dict[str, float]) -> None:
        self.expression = expression
        self.context = context

    def fail(self, message: str) -> None:
        raise ConditionError(f"{message} in condition {self.expression!r}")

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, (int, float, bool)):
            return node.value
        self.fail("Only numeric and boolean constants are allowed")

    def visit_Name(self, node: ast.Name) -> float:
        if node.id in self.context:
            return self.context[node.id]
        self.fail(f"Unknown parameter or function {node.id!r}")

    def visit_BoolOp(self, node: ast.BoolOp) -> bool:
        if isinstance(node.op, ast.And):
            return all(bool(self.visit(value)) for value in node.values)
        if isinstance(node.op, ast.Or):
            return any(bool(self.visit(value)) for value in node.values)
        self.fail("Unsupported boolean operator")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.Not):
            return not bool(operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        self.fail("Unsupported unary operator")

    def visit_BinOp(self, node: ast.BinOp) -> float:
        left = self.visit(node.left)
        right = self.visit(node.right)
        operations = {
            ast.Add: lambda: left + right,
            ast.Sub: lambda: left - right,
            ast.Mult: lambda: left * right,
            ast.Div: lambda: left / right,
            ast.Mod: lambda: left % right,
            ast.Pow: lambda: left**right,
        }
        for operator_type, operation in operations.items():
            if isinstance(node.op, operator_type):
                return operation()
        self.fail("Unsupported arithmetic operator")

    def visit_Compare(self, node: ast.Compare) -> bool:
        left = self.visit(node.left)
        for operator, comparator in zip(node.ops, node.comparators):
            right = self.visit(comparator)
            if isinstance(operator, ast.Gt):
                ok = left > right
            elif isinstance(operator, ast.GtE):
                ok = left >= right
            elif isinstance(operator, ast.Lt):
                ok = left < right
            elif isinstance(operator, ast.LtE):
                ok = left <= right
            elif isinstance(operator, ast.Eq):
                ok = left == right
            elif isinstance(operator, ast.NotEq):
                ok = left != right
            else:
                self.fail("Unsupported comparison operator")
            if not ok:
                return False
            left = right
        return True

    def visit_Call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name):
            self.fail("Only simple function calls are allowed")
        if node.func.id not in self.allowed_functions:
            self.fail(f"Function {node.func.id!r} is not allowed")
        if node.keywords:
            self.fail("Keyword arguments are not allowed")
        args = [self.visit(arg) for arg in node.args]
        return self.allowed_functions[node.func.id](*args)

    def generic_visit(self, node: ast.AST) -> Any:
        self.fail(f"Unsupported expression element {node.__class__.__name__}")


def parse_condition(expression: str) -> ast.Expression:
    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ConditionError(f"Invalid condition syntax {expression!r}: {exc.msg}") from exc
    return parsed


def build_condition_context(case: dict[str, float], parameters: list[Parameter]) -> dict[str, float]:
    context: dict[str, float] = {}
    for parameter in parameters:
        value = case[parameter.name]
        if parameter.name.isidentifier():
            context[parameter.name] = value
        context[parameter.alias] = value
    return context


def condition_is_true(
    parsed_expression: ast.Expression,
    expression_text: str,
    case: dict[str, float],
    parameters: list[Parameter],
) -> bool:
    context = build_condition_context(case, parameters)
    result = SafeConditionEvaluator(expression_text, context).visit(parsed_expression)
    if not isinstance(result, bool):
        raise ConditionError(f"Condition {expression_text!r} did not evaluate to true or false")
    return result


def latin_hypercube_batch(
    parameters: list[Parameter],
    sample_count: int,
    rng: random.Random,
) -> list[dict[str, float]]:
    cases = [dict[str, float]() for _ in range(sample_count)]
    for parameter in parameters:
        span = parameter.upper - parameter.lower
        values = [
            parameter.lower + span * ((stratum + rng.random()) / sample_count)
            for stratum in range(sample_count)
        ]
        rng.shuffle(values)
        for case, value in zip(cases, values):
            case[parameter.name] = value
    return cases


def generate_cases(
    parameters: list[Parameter],
    conditions: list[str],
    case_count: int,
    seed: int | None,
    batch_multiplier: int,
    max_attempts: int,
) -> list[dict[str, float]]:
    rng = random.Random(seed)
    parsed_conditions = [(condition, parse_condition(condition)) for condition in conditions]
    accepted: list[dict[str, float]] = []

    for _ in range(max_attempts):
        remaining = case_count - len(accepted)
        if remaining <= 0:
            break
        batch_size = max(remaining * batch_multiplier, min(case_count * batch_multiplier, 100))
        for candidate in latin_hypercube_batch(parameters, batch_size, rng):
            if all(
                condition_is_true(parsed, text, candidate, parameters)
                for text, parsed in parsed_conditions
            ):
                accepted.append(candidate)
                if len(accepted) == case_count:
                    return accepted

    raise RuntimeError(
        f"Generated only {len(accepted)} valid cases out of {case_count}. "
        "The constraints may be too restrictive; increase --max-attempts or "
        "--batch-multiplier if the feasible region is small."
    )


def format_value(value: float, digits: int) -> str:
    return f"{value:.{digits}g}"


def output_header(parameter: Parameter, header_style: str) -> str:
    if header_style == "unit" and parameter.unit:
        return f"{parameter.name} [{parameter.unit}]"
    return parameter.name


def write_cases(
    path: Path,
    parameters: list[Parameter],
    cases: list[dict[str, float]],
    header_style: str,
    digits: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["case_id"] + [output_header(parameter, header_style) for parameter in parameters]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for index, case in enumerate(cases, start=1):
            row = {"case_id": str(index)}
            for parameter in parameters:
                row[output_header(parameter, header_style)] = format_value(case[parameter.name], digits)
            writer.writerow(row)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate constrained DOE cases using Latin Hypercube Monte Carlo sampling."
    )
    parser.add_argument("-p", "--parameters", required=True, type=Path, help="Parameter CSV path.")
    parser.add_argument("-c", "--conditions", type=Path, help="Condition CSV path.")
    parser.add_argument("-n", "--cases", required=True, type=positive_int, help="Number of DOE cases.")
    parser.add_argument("-o", "--output", default=Path("doe_cases.csv"), type=Path, help="Output CSV path.")
    parser.add_argument("--seed", type=int, help="Random seed for reproducible cases.")
    parser.add_argument(
        "--batch-multiplier",
        type=positive_int,
        default=5,
        help="Candidate samples generated per remaining accepted case.",
    )
    parser.add_argument(
        "--max-attempts",
        type=positive_int,
        default=200,
        help="Maximum constrained-sampling batches before failing.",
    )
    parser.add_argument(
        "--header-style",
        choices=("unit", "name"),
        default="unit",
        help="Use parameter names only or append units in output headers.",
    )
    parser.add_argument(
        "--digits",
        type=positive_int,
        default=10,
        help="Significant digits to write for sampled values.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        parameters = read_parameters(args.parameters)
        conditions = read_conditions(args.conditions)
        cases = generate_cases(
            parameters=parameters,
            conditions=conditions,
            case_count=args.cases,
            seed=args.seed,
            batch_multiplier=args.batch_multiplier,
            max_attempts=args.max_attempts,
        )
        write_cases(
            path=args.output,
            parameters=parameters,
            cases=cases,
            header_style=args.header_style,
            digits=args.digits,
        )
    except (OSError, ValueError, ConditionError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    condition_text = f"{len(conditions)} condition(s)" if conditions else "no conditions"
    print(
        f"Generated {len(cases)} DOE case(s) in {args.output} "
        f"from {len(parameters)} parameter(s) with {condition_text}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
