"""Read-only evidence tools for one FinanceQA company at a time."""
import math
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from lxml import html

SPACE = re.compile(r"\s+")
WORDS = re.compile(r"[a-z][a-z0-9]{2,}")
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
STOP = set(
    "the and for from with was were are how what why which when did does has have "
    "company companies its their this that to into than over primarily main overall "
    "reported recent year years periods during significantly".split()
)
ALIASES = {
    "sales": ("revenue",),
    "revenues": ("revenue",),
    "profitability": ("income", "margin"),
    "profit": ("income",),
    "buybacks": ("repurchases", "repurchase"),
    "buyback": ("repurchase",),
    "geographic": ("geography", "international"),
    "workforce": ("employees", "headcount"),
    "strategy": ("strategic",),
    "growth": ("increased", "decreased"),
    "litigation": ("legal", "proceedings"),
    "risks": ("risk",),
    "cashflow": ("cash", "flows"),
}
COMMON_TAGS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "net income": ("NetIncomeLoss", "ProfitLoss"),
    "operating income": ("OperatingIncomeLoss",),
    "operating cash flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "total assets": ("Assets",),
    "total liabilities": ("Liabilities",),
}


def tokens(value: str) -> list[str]:
    return list(dict.fromkeys(word for word in WORDS.findall(value.lower()) if word not in STOP))


def clean(value: str) -> str:
    return SPACE.sub(" ", value).strip()


def report_blocks(path: Path) -> Iterator[str]:
    parser = html.HTMLParser(no_network=True, encoding="utf-8")
    root = html.parse(str(path), parser).getroot()
    for node in root.xpath("//script|//style|//noscript|//*[local-name()='ix:header']|"
                           "//*[contains(translate(@style,' ',''),'display:none')]"):
        if node.getparent() is not None:
            node.drop_tree()
    for node in root.iter("div", "p", "li", "table", "h1", "h2", "h3", "h4"):
        if any(parent.tag == "table" for parent in node.iterancestors()):
            continue
        if node.tag == "table":
            for row in node.xpath(".//tr"):
                cells = [clean(cell.text_content()) for cell in row.xpath("./td|./th")]
                content = " | ".join(cell for cell in cells if cell)
                if content:
                    yield content
        else:
            if node.xpath(".//div|.//p|.//li|.//table"):
                continue
            content = clean(node.text_content())
            if content:
                yield content


def chunks(path: Path) -> Iterator[tuple[int, str]]:
    paragraph = []
    length = 0
    start = 1
    report_heading = ""
    for block, text in enumerate(report_blocks(path), 1):
        if re.match(r"^ITEM\s+[0-9]", text, flags=re.I) and len(text) < 160:
            report_heading = text
        for offset in range(0, len(text), 850):
            part = text[offset:offset + 850]
            if paragraph and length + len(part) > 1050:
                yield start, (f"{report_heading}\n" if report_heading else "") + "\n".join(paragraph)
                paragraph = paragraph[-1:] if len(paragraph[-1]) < 230 else []
                start = block - bool(paragraph)
                length = sum(len(line) for line in paragraph)
            paragraph.append(part)
            length += len(part)
    if paragraph:
        yield start, (f"{report_heading}\n" if report_heading else "") + "\n".join(paragraph)


class Evidence:
    def __init__(self, data: Path):
        database = data / "finance.db"
        self.db = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row
        self.reports = sqlite3.connect(":memory:")
        self.reports.row_factory = sqlite3.Row
        self.reports.execute(
            "CREATE VIRTUAL TABLE reports USING fts5(cik UNINDEXED, file UNINDEXED, "
            "block UNINDEXED, body, tokenize='porter unicode61')"
        )
        self.filing_names = {}
        for path in sorted((data / "filings").glob("*/*.htm")):
            cik = path.parent.name
            self.filing_names.setdefault(cik, []).append(path.name)
            self.reports.executemany(
                "INSERT INTO reports VALUES (?, ?, ?, ?)",
                ((cik, path.name, anchor, body) for anchor, body in chunks(path)),
            )
        self.aliases = {}
        for row in self.db.execute("SELECT DISTINCT cik, fact_name FROM financial_facts WHERE form_type IN ('10-K','10-K/A')"):
            self.aliases.setdefault(row["cik"], {})[row["fact_name"]] = set(tokens(CAMEL.sub(" ", row["fact_name"])))

    def company(self, cik: str) -> str:
        row = self.db.execute("SELECT name FROM companies WHERE cik = ?", (cik,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown CIK: {cik}")
        return row["name"]

    def search(self, cik: str, query: str, improved: bool) -> list[dict]:
        terms = tokens(query)[:16]
        if not terms:
            return []
        if improved:
            terms = list(dict.fromkeys([*terms, *(alias for word in terms for alias in ALIASES.get(word, ())) ]))
        expression = " OR ".join(f'"{term}"' for term in terms)
        rows = self.reports.execute(
            "SELECT file, block, body FROM reports WHERE reports MATCH ? AND cik = ? "
            "ORDER BY bm25(reports) LIMIT 14", (expression, cik),
        )
        selected = []
        for row in rows:
            doc = dict(row)
            if improved and any(
                previous["file"] == doc["file"] and abs(previous["block"] - doc["block"]) <= 2
                for previous in selected
            ):
                continue
            selected.append(doc)
            if len(selected) >= 5:
                break
        return selected

    def facts(self, cik: str, query: str, improved: bool) -> dict:
        terms = query if type(query) is list else [query]
        available = self.aliases.get(cik, {})
        choices = list(dict.fromkeys(tag for phrase in terms[:3] for tag in self.find_tags(str(phrase), available, improved)))
        output = {}
        for name in choices[:5]:
            rows = self.db.execute(
                """WITH ranked AS (
                    SELECT id, fact_value AS value, unit, end_date, fiscal_year, frame,
                        filed_date, accession_number, form_type,
                        row_number() OVER (
                            PARTITION BY fact_category, unit, end_date
                            ORDER BY (coalesce(frame,'') <> '') DESC, filed_date DESC, id DESC
                        ) AS rank
                    FROM financial_facts
                    WHERE cik = ? AND fact_name = ? AND fact_category = 'us-gaap'
                      AND form_type IN ('10-K','10-K/A') AND end_date IS NOT NULL
                      AND coalesce(frame,'') NOT GLOB '*Q[1-4]*'
                )
                SELECT * FROM ranked WHERE rank = 1 ORDER BY end_date DESC LIMIT 6""",
                (cik, name),
            ).fetchall()
            if rows:
                output[name] = [{key: row[key] for key in row.keys() if key != "rank"} for row in rows]
        return output

    def find_tags(self, phrase: str, available: dict, improved: bool) -> list[str]:
        if phrase in available:
            return [phrase]
        common = [tag for tag in COMMON_TAGS.get(phrase.lower().strip(), ()) if tag in available]
        words = set(tokens(CAMEL.sub(" ", phrase)))
        if improved:
            words.update(alias for word in list(words) for alias in ALIASES.get(word, ()))
        if not words:
            return []
        ranked = sorted(
            (
                (len(words & tag_words) / math.sqrt(len(tag_words)), -len(tag), tag)
                for tag, tag_words in available.items() if words & tag_words
            ),
            reverse=True,
        )
        return list(dict.fromkeys([*common, *(tag for _, _, tag in ranked[:3])]))[:3]

    def dispatch(self, cik: str, action: dict, improved: bool):
        name = action.get("tool")
        query = action.get("query")
        if name == "report" and isinstance(query, list) and all(isinstance(value, str) for value in query):
            query = " ".join(query[:8])
        if name == "report" and isinstance(query, str):
            return self.search(cik, query, improved)
        if name == "facts" and isinstance(query, (str, list)):
            return self.facts(cik, query, improved)
        if name == "calculate":
            values = [float(value) for value in action.get("values", [])]
            operation = action.get("operation")
            if not values or not all(math.isfinite(value) for value in values):
                raise ValueError("Provide finite operands in values.")
            if operation == "sum":
                return {"result": sum(values)}
            a, b = values
            formulas = {
                "growth_pct": lambda: (a / b - 1) * 100,
                "ratio_pct": lambda: a / b * 100,
                "difference": lambda: a - b,
            }
            return {"result": formulas[operation]()}
        raise ValueError("Use report, facts, or calculate with the documented arguments.")
