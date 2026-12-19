from bs4 import BeautifulSoup
from langchain_core.documents import Document


def load_html(file_path: str) -> list[Document]:
    """Extract visible text and structural metadata from HTML.

    Args:
        file_path: Path to the HTML file.

    Returns:
        A one-document list containing visible text, title, headings, tables, and links.

    Raises:
        OSError: If the file cannot be opened or read.

    Notes:
        Scripts, styles, and noscript elements are discarded. Link targets are recorded
        without being fetched.
    """
    with open(file_path, "rb") as file:
        soup = BeautifulSoup(file, "lxml")

    for element in soup(["script", "style", "noscript"]):
        element.decompose()

    headings = [
        {"level": heading.name, "text": heading.get_text(" ", strip=True)}
        for heading in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])
    ]
    tables = []
    for table in soup.find_all("table"):
        rows = [
            [cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"], recursive=False)]
            for row in table.find_all("tr")
            if row.find_parent("table") is table
        ]
        tables.append(rows)

    links = [
        {"href": link["href"], "text": link.get_text(" ", strip=True)}
        for link in soup.find_all("a", href=True)
    ]
    title = soup.title.get_text(" ", strip=True) if soup.title else None
    return [
        Document(
            page_content=soup.get_text(separator="\n", strip=True),
            metadata={
                "source": file_path,
                "format": "html",
                "title": title,
                "headings": headings,
                "tables": tables,
                "links": links,
            },
        )
    ]
