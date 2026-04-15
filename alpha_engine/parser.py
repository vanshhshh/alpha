from __future__ import annotations

import ast
import copy
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

from alpha_engine.utils import (
    ALLOWED_OPERATORS,
    ALLOWED_TIME_OPERATORS,
    ALLOWED_UNARY_OPERATORS,
    ALLOWED_VARIABLES,
    EngineConfig,
    FEATURE_EXPANSIONS,
    MarketData,
)


class AlphaParseError(ValueError):
    """Raised when an alpha expression is invalid."""


@dataclass(slots=True)
class ExpressionNode:
    def to_string(self) -> str:
        raise NotImplementedError

    def children(self) -> list[ExpressionNode]:
        return []

    def set_child(self, index: int, child: ExpressionNode) -> None:
        raise IndexError("Node has no children.")

    def clone(self) -> ExpressionNode:
        return copy.deepcopy(self)

    def walk(self, path: tuple[int, ...] = ()) -> Iterator[tuple[tuple[int, ...], ExpressionNode]]:
        yield path, self
        for index, child in enumerate(self.children()):
            yield from child.walk(path + (index,))

    def depth(self) -> int:
        if not self.children():
            return 1
        return 1 + max(child.depth() for child in self.children())

    def node_count(self) -> int:
        return 1 + sum(child.node_count() for child in self.children())


@dataclass(slots=True)
class VariableNode(ExpressionNode):
    name: str

    def to_string(self) -> str:
        return self.name


@dataclass(slots=True)
class NumberNode(ExpressionNode):
    value: int

    def to_string(self) -> str:
        return str(int(self.value))


@dataclass(slots=True)
class CallNode(ExpressionNode):
    name: str
    args: list[ExpressionNode] = field(default_factory=list)

    def to_string(self) -> str:
        rendered = ", ".join(arg.to_string() for arg in self.args)
        return f"{self.name}({rendered})"

    def children(self) -> list[ExpressionNode]:
        return self.args

    def set_child(self, index: int, child: ExpressionNode) -> None:
        self.args[index] = child


@dataclass(slots=True)
class BinaryNode(ExpressionNode):
    left: ExpressionNode
    op: str
    right: ExpressionNode

    def to_string(self) -> str:
        return f"({self.left.to_string()} {self.op} {self.right.to_string()})"

    def children(self) -> list[ExpressionNode]:
        return [self.left, self.right]

    def set_child(self, index: int, child: ExpressionNode) -> None:
        if index == 0:
            self.left = child
            return
        if index == 1:
            self.right = child
            return
        raise IndexError(index)


@dataclass(slots=True)
class UnaryNode(ExpressionNode):
    op: str
    operand: ExpressionNode

    def to_string(self) -> str:
        return f"({self.op}{self.operand.to_string()})"

    def children(self) -> list[ExpressionNode]:
        return [self.operand]

    def set_child(self, index: int, child: ExpressionNode) -> None:
        if index != 0:
            raise IndexError(index)
        self.operand = child


@dataclass(slots=True)
class CompareNode(ExpressionNode):
    left: ExpressionNode
    op: str
    right: ExpressionNode

    def to_string(self) -> str:
        return f"({self.left.to_string()} {self.op} {self.right.to_string()})"

    def children(self) -> list[ExpressionNode]:
        return [self.left, self.right]

    def set_child(self, index: int, child: ExpressionNode) -> None:
        if index == 0:
            self.left = child
            return
        if index == 1:
            self.right = child
            return
        raise IndexError(index)


@dataclass(slots=True)
class IfElseNode(ExpressionNode):
    condition: ExpressionNode
    when_true: ExpressionNode
    when_false: ExpressionNode

    def to_string(self) -> str:
        return f"(({self.condition.to_string()}) ? {self.when_true.to_string()} : {self.when_false.to_string()})"

    def children(self) -> list[ExpressionNode]:
        return [self.condition, self.when_true, self.when_false]

    def set_child(self, index: int, child: ExpressionNode) -> None:
        if index == 0:
            self.condition = child
            return
        if index == 1:
            self.when_true = child
            return
        if index == 2:
            self.when_false = child
            return
        raise IndexError(index)


def clone_and_replace(root: ExpressionNode, path: tuple[int, ...], replacement: ExpressionNode) -> ExpressionNode:
    if not path:
        return replacement.clone()

    cloned_root = root.clone()
    current = cloned_root
    for child_index in path[:-1]:
        current = current.children()[child_index]
    current.set_child(path[-1], replacement.clone())
    return cloned_root


class AlphaParser:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._expanded_cache: OrderedDict[str, str] = OrderedDict()
        self._parse_cache: OrderedDict[str, ExpressionNode] = OrderedDict()
        self._fragment_cache: OrderedDict[str, ExpressionNode] = OrderedDict()
        self._brain_expression_cache: OrderedDict[str, str] = OrderedDict()
        self._evaluation_cache: OrderedDict[str, object] = OrderedDict()

    def expand_features(self, expression: str) -> str:
        cached = self._get_cache_value(self._expanded_cache, expression)
        if cached is not None:
            return cached
        expanded = expression
        for feature_name, inline_formula in FEATURE_EXPANSIONS.items():
            expanded = re.sub(rf"\b{re.escape(feature_name)}\b", inline_formula, expanded)
        expanded = re.sub(r"\bdelay\s*\(", "ts_delay(", expanded)
        expanded = re.sub(r"\bts_std_dev\s*\(", "stddev(", expanded)
        expanded = self._rewrite_ternaries(expanded)
        self._put_cache_value(self._expanded_cache, expression, expanded)
        return expanded

    def to_brain_expression(self, expression: str) -> str:
        cached = self._get_cache_value(self._brain_expression_cache, expression)
        if cached is not None:
            return cached
        normalized = self.parse(expression).to_string()
        self._put_cache_value(self._brain_expression_cache, expression, normalized)
        return normalized

    def parse_fragment(self, expression: str) -> ExpressionNode:
        cached = self._get_cache_value(self._fragment_cache, expression)
        if cached is not None:
            return cached.clone()
        expanded_expression = self.expand_features(expression)
        try:
            raw_tree = ast.parse(expanded_expression, mode="eval")
        except SyntaxError as exc:
            raise AlphaParseError(f"Invalid expression fragment syntax: {expression}") from exc
        node = self._convert(raw_tree.body)
        if node.depth() > self.config.max_expression_depth:
            raise AlphaParseError("Expression fragment exceeds configured depth.")
        if len(node.to_string()) > self.config.max_expression_length:
            raise AlphaParseError("Expression fragment exceeds configured length.")
        self._put_cache_value(self._fragment_cache, expression, node.clone())
        return node

    def parse(self, expression: str) -> ExpressionNode:
        cached = self._get_cache_value(self._parse_cache, expression)
        if cached is not None:
            return cached.clone()
        expanded_expression = self.expand_features(expression)
        try:
            raw_tree = ast.parse(expanded_expression, mode="eval")
        except SyntaxError as exc:
            raise AlphaParseError(f"Invalid expression syntax: {expression}") from exc

        node = self._convert(raw_tree.body)
        if node.depth() > self.config.max_expression_depth:
            raise AlphaParseError("Expression exceeds configured depth.")
        if len(node.to_string()) > self.config.max_expression_length:
            raise AlphaParseError("Expression exceeds configured length.")
        self._validate_formulaic_structure(node)
        self._put_cache_value(self._parse_cache, expression, node.clone())
        return node

    def compile(self, expression: str):
        node = self.parse(expression)

        def evaluator(market_data: MarketData) -> pd.DataFrame:
            return self.evaluate(node, market_data)

        return evaluator

    def evaluate(self, expression_or_node: str | ExpressionNode, market_data: MarketData) -> pd.DataFrame:
        node = self.parse(expression_or_node) if isinstance(expression_or_node, str) else expression_or_node
        node_cache: dict[str, pd.DataFrame | int] = {}
        result = self._evaluate_node(node, market_data, node_cache)
        if not isinstance(result, pd.DataFrame):
            raise AlphaParseError("Expression did not evaluate to a pandas DataFrame.")
        return result.replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)

    def is_valid(self, expression: str) -> bool:
        try:
            self.parse(expression)
            return True
        except AlphaParseError:
            return False

    def get_cached_evaluation(self, expression: str):
        return self._get_cache_value(self._evaluation_cache, expression)

    def set_cached_evaluation(self, expression: str, evaluation_result) -> None:
        self._put_cache_value(self._evaluation_cache, expression, evaluation_result)

    def _get_cache_value(self, cache: OrderedDict[str, object], key: str):
        if key not in cache:
            return None
        cache.move_to_end(key)
        return cache[key]

    def _put_cache_value(self, cache: OrderedDict[str, object], key: str, value) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self._cache_limit_for(cache):
            cache.popitem(last=False)

    def _cache_limit_for(self, cache: OrderedDict[str, object]) -> int:
        if cache is self._evaluation_cache:
            return max(8, self.config.evaluation_cache_limit)
        return max(32, self.config.parser_cache_size)

    def _rewrite_ternaries(self, expression: str) -> str:
        rewritten = expression
        guard = 0
        while "?" in rewritten and guard < 12:
            question_index = rewritten.find("?")
            colon_index = self._find_matching_colon(rewritten, question_index)
            if colon_index is None:
                raise AlphaParseError("Ternary operator is missing ':'.")
            start_index = self._find_enclosing_open_paren(rewritten, question_index)
            end_index = self._find_matching_close_paren(rewritten, start_index) if start_index is not None else None
            prefix = rewritten[:start_index] if start_index is not None else ""
            suffix = rewritten[end_index + 1 :] if end_index is not None else ""
            condition_start = start_index + 1 if start_index is not None else 0
            false_end = end_index if end_index is not None else len(rewritten)
            condition = rewritten[condition_start:question_index].strip()
            when_true = rewritten[question_index + 1 : colon_index].strip()
            when_false = rewritten[colon_index + 1 : false_end].strip()
            rewritten = prefix + f"if_else({condition}, {when_true}, {when_false})" + suffix
            guard += 1
        return rewritten

    @staticmethod
    def _find_enclosing_open_paren(expression: str, index: int) -> int | None:
        depth = 0
        for position in range(index - 1, -1, -1):
            if expression[position] == ")":
                depth += 1
            elif expression[position] == "(":
                if depth == 0:
                    return position
                depth -= 1
        return None

    @staticmethod
    def _find_matching_close_paren(expression: str, start_index: int | None) -> int | None:
        if start_index is None:
            return None
        depth = 0
        for position in range(start_index, len(expression)):
            if expression[position] == "(":
                depth += 1
            elif expression[position] == ")":
                depth -= 1
                if depth == 0:
                    return position
        raise AlphaParseError("Ternary operator is missing a closing parenthesis.")

    @staticmethod
    def _find_matching_colon(expression: str, question_index: int) -> int | None:
        depth = 0
        for position in range(question_index + 1, len(expression)):
            if expression[position] == "(":
                depth += 1
            elif expression[position] == ")":
                depth -= 1
            elif expression[position] == ":" and depth == 0:
                return position
        return None

    def _convert(self, node: ast.AST) -> ExpressionNode:
        if isinstance(node, ast.Name):
            if node.id not in ALLOWED_VARIABLES:
                raise AlphaParseError(f"Unsupported variable: {node.id}")
            return VariableNode(node.id)

        if isinstance(node, ast.Constant):
            if not isinstance(node.value, int) or int(node.value) <= 0:
                raise AlphaParseError("Only positive integer lookbacks are allowed.")
            return NumberNode(int(node.value))

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return UnaryNode("-", self._convert(node.operand))
            if isinstance(node.op, ast.UAdd):
                return self._convert(node.operand)
            raise AlphaParseError(f"Unsupported unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise AlphaParseError("Only single comparisons are supported.")
            return CompareNode(
                left=self._convert(node.left),
                op=self._map_compare_op(node.ops[0]),
                right=self._convert(node.comparators[0]),
            )

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise AlphaParseError("Unsupported call target.")
            name = node.func.id
            if name == "if_else":
                if len(node.args) != 3:
                    raise AlphaParseError("if_else expects exactly three arguments.")
                return IfElseNode(
                    condition=self._convert(node.args[0]),
                    when_true=self._convert(node.args[1]),
                    when_false=self._convert(node.args[2]),
                )
            if name not in ALLOWED_OPERATORS:
                raise AlphaParseError(f"Unsupported operator: {name}")
            if name in ALLOWED_UNARY_OPERATORS:
                if len(node.args) != 1:
                    raise AlphaParseError(f"{name} expects exactly one argument.")
                return CallNode(name, [self._convert(node.args[0])])
            if name in {"ts_rank", "ts_mean", "ts_min", "ts_max", "delta", "ts_delay", "stddev"}:
                if len(node.args) != 2:
                    raise AlphaParseError(f"{name} expects exactly two arguments.")
                argument = self._convert(node.args[0])
                lookback = self._convert(node.args[1])
                if not isinstance(lookback, NumberNode):
                    raise AlphaParseError("Lookback arguments must be positive integers.")
                return CallNode(name, [argument, lookback])
            if name in {"correlation", "covariance"}:
                if len(node.args) != 3:
                    raise AlphaParseError(f"{name} expects exactly three arguments.")
                left = self._convert(node.args[0])
                right = self._convert(node.args[1])
                lookback = self._convert(node.args[2])
                if not isinstance(lookback, NumberNode):
                    raise AlphaParseError("Lookback arguments must be positive integers.")
                return CallNode(name, [left, right, lookback])

        if isinstance(node, ast.BinOp):
            return BinaryNode(
                left=self._convert(node.left),
                op=self._map_bin_op(node.op),
                right=self._convert(node.right),
            )

        raise AlphaParseError(f"Unsupported syntax node: {type(node).__name__}")

    @staticmethod
    def _map_bin_op(op: ast.operator) -> str:
        if isinstance(op, ast.Add):
            return "+"
        if isinstance(op, ast.Sub):
            return "-"
        if isinstance(op, ast.Mult):
            return "*"
        if isinstance(op, ast.Div):
            return "/"
        raise AlphaParseError(f"Unsupported binary operator: {type(op).__name__}")

    @staticmethod
    def _map_compare_op(op: ast.cmpop) -> str:
        if isinstance(op, ast.Gt):
            return ">"
        if isinstance(op, ast.GtE):
            return ">="
        if isinstance(op, ast.Lt):
            return "<"
        if isinstance(op, ast.LtE):
            return "<="
        raise AlphaParseError(f"Unsupported comparison operator: {type(op).__name__}")

    def _evaluate_node(
        self,
        node: ExpressionNode,
        market_data: MarketData,
        node_cache: dict[str, pd.DataFrame | int],
    ) -> pd.DataFrame | int:
        cache_key = node.to_string()
        cached = node_cache.get(cache_key)
        if cached is not None:
            return cached

        if isinstance(node, VariableNode):
            resolved = market_data.resolve_feature(node.name)
            node_cache[cache_key] = resolved
            return resolved

        if isinstance(node, NumberNode):
            node_cache[cache_key] = node.value
            return node.value

        if isinstance(node, UnaryNode):
            operand = self._as_frame(self._evaluate_node(node.operand, market_data, node_cache))
            if node.op == "-":
                result = -operand
                node_cache[cache_key] = result
                return result
            raise AlphaParseError(f"Unsupported unary operator at evaluation time: {node.op}")

        if isinstance(node, CompareNode):
            left = self._as_frame(self._evaluate_node(node.left, market_data, node_cache))
            right = self._as_frame(self._evaluate_node(node.right, market_data, node_cache))
            if node.op == ">":
                result = left.gt(right)
                node_cache[cache_key] = result
                return result
            if node.op == ">=":
                result = left.ge(right)
                node_cache[cache_key] = result
                return result
            if node.op == "<":
                result = left.lt(right)
                node_cache[cache_key] = result
                return result
            if node.op == "<=":
                result = left.le(right)
                node_cache[cache_key] = result
                return result
            raise AlphaParseError(f"Unsupported comparison operator at evaluation time: {node.op}")

        if isinstance(node, IfElseNode):
            condition = self._as_boolean_frame(self._evaluate_node(node.condition, market_data, node_cache))
            when_true = self._as_frame(self._evaluate_node(node.when_true, market_data, node_cache))
            when_false = self._as_frame(self._evaluate_node(node.when_false, market_data, node_cache))
            result = when_true.where(condition, when_false)
            node_cache[cache_key] = result
            return result

        if isinstance(node, CallNode):
            if node.name == "rank":
                result = self._rank(self._as_frame(self._evaluate_node(node.args[0], market_data, node_cache)))
                node_cache[cache_key] = result
                return result
            if node.name == "sign":
                argument = self._as_frame(self._evaluate_node(node.args[0], market_data, node_cache))
                result = np.sign(argument).astype(np.float32, copy=False)
                node_cache[cache_key] = result
                return result

            if node.name in {"correlation", "covariance"}:
                left = self._as_frame(self._evaluate_node(node.args[0], market_data, node_cache))
                right = self._as_frame(self._evaluate_node(node.args[1], market_data, node_cache))
                lookback = int(self._evaluate_node(node.args[2], market_data, node_cache))
                result = (
                    self._rolling_correlation(left, right, lookback)
                    if node.name == "correlation"
                    else self._rolling_covariance(left, right, lookback)
                )
                node_cache[cache_key] = result
                return result

            argument = self._as_frame(self._evaluate_node(node.args[0], market_data, node_cache))
            lookback = int(self._evaluate_node(node.args[1], market_data, node_cache))
            if node.name == "ts_rank":
                rolling = argument.rolling(lookback, min_periods=lookback)
                if hasattr(rolling, "rank"):
                    # Equivalent to percentile rank of the current element in each rolling window.
                    result = rolling.rank(pct=True, method="average")
                else:
                    result = rolling.apply(self._last_rank_percentile, raw=True)
                node_cache[cache_key] = result
                return result
            if node.name == "ts_mean":
                result = argument.rolling(lookback, min_periods=lookback).mean()
                node_cache[cache_key] = result
                return result
            if node.name == "ts_min":
                result = argument.rolling(lookback, min_periods=lookback).min()
                node_cache[cache_key] = result
                return result
            if node.name == "ts_max":
                result = argument.rolling(lookback, min_periods=lookback).max()
                node_cache[cache_key] = result
                return result
            if node.name == "delta":
                result = argument - argument.shift(lookback)
                node_cache[cache_key] = result
                return result
            if node.name == "ts_delay":
                result = argument.shift(lookback)
                node_cache[cache_key] = result
                return result
            if node.name == "stddev":
                result = argument.rolling(lookback, min_periods=lookback).std(ddof=0)
                node_cache[cache_key] = result
                return result
            raise AlphaParseError(f"Unsupported call at evaluation time: {node.name}")

        if isinstance(node, BinaryNode):
            left = self._as_frame(self._evaluate_node(node.left, market_data, node_cache))
            right = self._as_frame(self._evaluate_node(node.right, market_data, node_cache))
            if node.op == "+":
                result = left.add(right, fill_value=np.nan)
                node_cache[cache_key] = result
                return result
            if node.op == "-":
                result = left.sub(right, fill_value=np.nan)
                node_cache[cache_key] = result
                return result
            if node.op == "*":
                result = left.mul(right, fill_value=np.nan)
                node_cache[cache_key] = result
                return result
            if node.op == "/":
                safe_right = right.where(right.abs() > 1e-6)
                result = left.divide(safe_right)
                node_cache[cache_key] = result
                return result
            raise AlphaParseError(f"Unsupported binary operator: {node.op}")

        raise AlphaParseError(f"Unsupported node at evaluation time: {type(node).__name__}")

    @staticmethod
    def _as_frame(value: pd.DataFrame | int) -> pd.DataFrame:
        if not isinstance(value, pd.DataFrame):
            raise AlphaParseError("Non-frame value encountered where a frame was required.")
        return value

    @staticmethod
    def _as_boolean_frame(value) -> pd.DataFrame:
        if not isinstance(value, pd.DataFrame):
            raise AlphaParseError("Conditional expressions must evaluate to a DataFrame.")
        return value.astype(bool, copy=False)

    @staticmethod
    def _rank(frame: pd.DataFrame) -> pd.DataFrame:
        ranked = frame.rank(axis=1, pct=True, method="average")
        return ranked.sub(0.5)

    @staticmethod
    def _last_rank_percentile(window: np.ndarray) -> float:
        if len(window) == 0 or not np.isfinite(window[-1]):
            return np.nan
        values = window[np.isfinite(window)]
        if len(values) == 0:
            return np.nan
        last_value = window[-1]
        return float(np.mean(values <= last_value))

    @staticmethod
    def _rolling_covariance(left: pd.DataFrame, right: pd.DataFrame, lookback: int) -> pd.DataFrame:
        mean_left = left.rolling(lookback, min_periods=lookback).mean()
        mean_right = right.rolling(lookback, min_periods=lookback).mean()
        mean_product = (left * right).rolling(lookback, min_periods=lookback).mean()
        return mean_product - (mean_left * mean_right)

    @classmethod
    def _rolling_correlation(cls, left: pd.DataFrame, right: pd.DataFrame, lookback: int) -> pd.DataFrame:
        covariance = cls._rolling_covariance(left, right, lookback)
        left_std = left.rolling(lookback, min_periods=lookback).std(ddof=0)
        right_std = right.rolling(lookback, min_periods=lookback).std(ddof=0)
        denominator = (left_std * right_std).where(lambda frame: frame.abs() > 1e-6)
        return covariance.divide(denominator)

    def _validate_formulaic_structure(self, node: ExpressionNode) -> None:
        if not self._is_rank_call(node):
            raise AlphaParseError("Formulaic alphas must be wrapped in rank(expression).")
        payload = node.args[0]
        if self._max_rank_nesting(node) > self.config.max_rank_nesting:
            raise AlphaParseError("Rank nesting exceeds allowed formulaic depth.")
        if self._payload_depth(payload) > 3:
            raise AlphaParseError("Expression payload exceeds formulaic depth limit.")
        if self._max_addition_terms(payload) > self.config.max_addition_terms:
            raise AlphaParseError("Expression combines more than two branches.")
        if self._max_division_depth(payload) > 1:
            raise AlphaParseError("Expression uses too many nested divisions.")
        if self._repeated_call_chain(payload, "ts_mean") > 1:
            raise AlphaParseError("Expression repeats ts_mean chains and is rejected.")
        if not self._is_signal_fragment(payload, allow_rank=True):
            raise AlphaParseError("Expression payload is not formulaically valid.")

    def _payload_depth(self, node: ExpressionNode) -> int:
        if isinstance(node, (VariableNode, NumberNode)):
            return 0
        if isinstance(node, UnaryNode):
            return 1 + self._payload_depth(node.operand)
        if isinstance(node, CompareNode):
            return 1 + max(self._payload_depth(node.left), self._payload_depth(node.right))
        if isinstance(node, IfElseNode):
            return 1 + max(
                self._payload_depth(node.condition),
                self._payload_depth(node.when_true),
                self._payload_depth(node.when_false),
            )
        if not node.children():
            return 0
        return 1 + max(self._payload_depth(child) for child in node.children())

    def _max_rank_nesting(self, node: ExpressionNode, current_depth: int = 0) -> int:
        next_depth = current_depth + 1 if self._is_rank_call(node) else current_depth
        child_depths = [self._max_rank_nesting(child, next_depth) for child in node.children()]
        return max([next_depth] + child_depths)

    def _max_addition_terms(self, node: ExpressionNode) -> int:
        local_count = len(self._flatten_additive_terms(node)) if isinstance(node, BinaryNode) and node.op in {"+", "-"} else 1
        child_counts = [self._max_addition_terms(child) for child in node.children()]
        return max([local_count] + child_counts)

    def _flatten_additive_terms(self, node: ExpressionNode) -> list[ExpressionNode]:
        if isinstance(node, BinaryNode) and node.op in {"+", "-"}:
            return self._flatten_additive_terms(node.left) + self._flatten_additive_terms(node.right)
        return [node]

    def _max_division_depth(self, node: ExpressionNode, current_depth: int = 0) -> int:
        next_depth = current_depth + 1 if isinstance(node, BinaryNode) and node.op == "/" else current_depth
        child_depths = [self._max_division_depth(child, next_depth) for child in node.children()]
        return max([next_depth] + child_depths)

    def _repeated_call_chain(self, node: ExpressionNode, call_name: str) -> int:
        current = 1 if isinstance(node, CallNode) and node.name == call_name else 0
        if not node.children():
            return current
        child_chains = [self._repeated_call_chain(child, call_name) for child in node.children()]
        if current:
            return current + max(child_chains, default=0)
        return max(child_chains, default=0)

    def _is_rank_call(self, node: ExpressionNode) -> bool:
        return isinstance(node, CallNode) and node.name == "rank" and len(node.args) == 1

    def _is_signal_fragment(self, node: ExpressionNode, allow_rank: bool = False) -> bool:
        if isinstance(node, VariableNode):
            return True
        if isinstance(node, NumberNode):
            return True
        if isinstance(node, UnaryNode):
            return self._is_signal_fragment(node.operand, allow_rank=allow_rank)
        if isinstance(node, CompareNode):
            return self._is_signal_fragment(node.left, allow_rank=allow_rank) and self._is_signal_fragment(
                node.right,
                allow_rank=allow_rank,
            )
        if isinstance(node, IfElseNode):
            return (
                self._is_signal_fragment(node.condition, allow_rank=allow_rank)
                and self._is_signal_fragment(node.when_true, allow_rank=allow_rank)
                and self._is_signal_fragment(node.when_false, allow_rank=allow_rank)
            )
        if isinstance(node, CallNode):
            if node.name == "rank":
                return allow_rank and self._is_signal_fragment(node.args[0], allow_rank=False)
            if node.name in ALLOWED_UNARY_OPERATORS:
                return self._is_signal_fragment(node.args[0], allow_rank=allow_rank)
            return all(self._is_signal_fragment(argument, allow_rank=allow_rank) for argument in node.args)
        if isinstance(node, BinaryNode):
            if node.op not in {"+", "-", "*", "/"}:
                return False
            return self._is_signal_fragment(node.left, allow_rank=allow_rank) and self._is_signal_fragment(
                node.right,
                allow_rank=allow_rank,
            )
        return False
