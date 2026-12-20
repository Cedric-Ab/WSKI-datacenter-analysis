from html.parser import HTMLParser


class _TableParser(HTMLParser):
    def __init__(self, prefer_data_order=True):
        super().__init__(convert_charrefs=True)
        self.prefer_data_order = prefer_data_order
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            attrs = dict(attrs)
            self.cell = {"text": [], "data_order": attrs.get("data-order")}

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"].append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(self._cell_value(self.cell))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.cell is not None:
                self.row.append(self._cell_value(self.cell))
                self.cell = None
            self.rows.append(self.row)
            self.row = None

    def _cell_value(self, cell):
        value = cell["data_order"] if self.prefer_data_order else None
        if value is None:
            value = " ".join("".join(cell["text"]).split())
        return value.strip()


def parse_html_table_rows(raw_html, prefer_data_order=True):
    parser = _TableParser(prefer_data_order)
    parser.feed(raw_html)
    parser.close()
    return parser.rows
