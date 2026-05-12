from pathlib import Path
from paddleocr import PPStructureV3
import time
input_folder = Path("./input")
output_path = Path("./output")

pipeline = PPStructureV3()
for input_file in input_folder.glob("*.pdf"):
    print(f"Processing: {input_file}")
    output = pipeline.predict(input=str(input_file))
    markdown_list = []
    markdown_images = []
    for res in output:
        md_info = res.markdown
        markdown_list.append(md_info)
        markdown_images.append(md_info.get("markdown_images", {}))
    mkd_file_path = output_path / f"{input_file.stem}.md"
    mkd_file_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_result = pipeline.concatenate_markdown_pages(markdown_list)
    output_path.mkdir(parents=True, exist_ok=True)
    before = set(output_path.glob("*.md"))

    markdown_result.save_to_markdown(save_path=str(output_path))

    after = set(output_path.glob("*.md"))
    new_file = list(after - before)[0]

    new_file.rename(output_path / f"{input_file.stem}.md")

    for item in markdown_images:
        if item:
            for path, image in item.items():
                file_path = output_path / path
                file_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(file_path)

    print(f"Finished: {input_file}")
