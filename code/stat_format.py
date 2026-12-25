"""Shared rounding so the manuscript, tables, and figure labels match."""
from decimal import Decimal, ROUND_HALF_UP


def _q(x, places: str) -> Decimal:
    return Decimal(str(x)).quantize(Decimal(places), rounding=ROUND_HALF_UP)


def r1(x) -> str:
    return f"{_q(x, '0.1'):.1f}"


def r2(x) -> str:
    return f"{_q(x, '0.01'):.2f}"


def r3(x) -> str:
    return f"{_q(x, '0.001'):.3f}"


def signed(x, places=1) -> str:
    s = r1(x) if places == 1 else r2(x)
    if s.startswith("-"):
        return "−" + s[1:]
    return s


def p_value(p, jama: bool) -> str:
    if p < 0.001:
        return "<.001" if jama else "<0.001"
    s = r3(p)
    if jama and s.startswith("0"):
        return s[1:]
    return s


def hr_ci(term, key="hr") -> str:
    return f"{r2(term[key])} ({r2(term['ci_low'])}–{r2(term['ci_high'])})"


def nfmt(n) -> str:
    return f"{int(n):,}"
