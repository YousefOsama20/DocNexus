import regex

from .EvidenceMapper import EvidenceMapper


class WhitespaceNormalizer:
    """Normalize prose without flattening structured rows."""

    @staticmethod
    def apply(source: EvidenceMapper, table: bool = False, paragraphs: bool = True,
              preserve_tables: bool = True) -> None:
        """Normalize line endings and prose spacing in place.

        Args:
            source: Evidence mapper to update.
            table: Whether the record is structured.
            paragraphs: Whether to preserve repeated newlines.
            preserve_tables: Whether to preserve structured rows and aligned columns.

        Notes:
            For protected table records, normalize line endings only. Otherwise preserve
            indentation and detect repeated column positions across adjacent rows.
        """
        source.edit("line_endings", r"\r\n?", lambda _: "\n")
        if table and preserve_tables:
            return
        source.edit("spaces", r"[\u00a0\u202f]", lambda _: " ")
        structured = set()
        if preserve_tables:
            previous = None
            for line in regex.finditer(r"[^\n]+", source.text):
                if regex.search(r"\S\t+\S|\||\d {2,}| {2,}\d| {3,}\S.* {3,}\S", line[0]):
                    structured.add(line.start())
                columns = {m.end() for m in regex.finditer(r"(?<=\S) {2,}(?=\S)", line[0])}
                if previous and previous[1] + 1 == line.start() and columns & previous[2]:
                    structured.update((previous[0], line.start()))
                previous = (line.start(), line.end(), columns)
        source.edit("whitespace", r"(?<=\S)(?:[ \t]{2,}|\t)",
                    lambda m: m[0] if m.string.rfind("\n", 0, m.start())+1 in structured else " ")
        if not paragraphs:
            source.edit("paragraphs", r"\n{2,}", lambda _: "\n")
