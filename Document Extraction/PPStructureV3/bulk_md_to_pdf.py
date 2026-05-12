from pathlib import Path
import markdown
from weasyprint import HTML

input_folder = Path("output")

for md_path in input_folder.glob("*.md"):

    pdf_path = md_path.with_suffix(".pdf")
    md_text = md_path.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text,
        extensions=["extra", "tables", "fenced_code"]
    )
    html_full = f"""
    <html>
    <head>
    <meta charset="utf-8">
    <style>
    body {{
        font-family: serif;
        margin: 2cm;
    }}
    img {{
        max-width: 100%;
    }}
    table {{
        border-collapse: collapse;
    }}
    td, th {{
        border: 1px solid #444;
        padding: 4px;
    }}
    h1, h2, h3 {{
        margin-top: 1.2em;
    }}
    </style>
    </head>
    <body>
    {html_body}
    </body>
    </html>
    """

    HTML(string=html_full, base_url=str(md_path.parent)).write_pdf(str(pdf_path))

    print("PDF created:", pdf_path)
